#![allow(clippy::disallowed_types)]

#[cfg(feature = "numa")]
mod numa;

#[cfg(not(feature = "numa"))]
#[path = "numa/dummy.rs"]
mod numa;

mod metrics;
mod park_group;
mod task;

use std::cell::{Cell, UnsafeCell};
use std::future::Future;
use std::marker::PhantomData;
use std::mem::DropGuard;
use std::panic::{AssertUnwindSafe, Location};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender};
use crossbeam_deque::{Injector, Steal, Stealer, Worker as WorkQueue};
use crossbeam_utils::CachePadded;
use metrics::TaskMetrics;
pub use metrics::{TaskMetricAggregator, TaskMetricsSnapshot, clock_ns};
use numa::{NumaRegionId, cpu_idx_to_numa_region, num_numa_regions, pin_thread_to_numa_region};
use park_group::ParkGroup;
use parking_lot::Mutex;
use rand::rngs::SmallRng;
use rand::{Rng, RngExt, SeedableRng};
use slotmap::SlotMap;
use task::{Cancellable, DynTask, OnCancel, Runnable};

thread_local! {
    pub static ALLOW_RAYON_THREADS: Cell<bool> = const { Cell::new(true) };
    pub static THREAD_SPAWNED_BY_POLARS_EXECUTOR: Cell<bool> = const { Cell::new(false) };

    /// Used to store which executor thread this is.
    static TLS_THREAD_ID: Cell<usize> = const { Cell::new(usize::MAX) };
    /// In which NUMA region is this executor thread supposed to run.
    static TLS_NUMA_REGION: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// Returns whether this thread is actively used for scheduling tasks.
pub fn is_scheduling_polars_executor_thread() -> bool {
    TLS_THREAD_ID.get() != usize::MAX
}

static GLOBAL_SCHEDULER: OnceLock<Executor> = OnceLock::new();

slotmap::new_key_type! {
    struct TaskKey;
}

/// High priority tasks are scheduled preferentially over low priority tasks.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TaskPriority {
    Low,
    High,
}

/// Metadata associated with a task to help schedule it and clean it up.
struct ScopedTaskMetadata {
    task_key: TaskKey,
    completed_tasks: Weak<Mutex<Vec<TaskKey>>>,
}

struct TaskMetadata {
    spawn_location: &'static Location<'static>,
    priority: TaskPriority,
    freshly_spawned: AtomicBool,
    scoped: Option<ScopedTaskMetadata>,
    metrics: Option<Arc<TaskMetrics>>,
}

impl Drop for TaskMetadata {
    fn drop(&mut self) {
        if let Some(scoped) = &self.scoped {
            if let Some(completed_tasks) = scoped.completed_tasks.upgrade() {
                completed_tasks.lock().push(scoped.task_key);
            }
        }
    }
}

impl OnCancel for TaskMetadata {
    fn on_cancel(&self) {
        if let Some(metrics) = &self.metrics {
            metrics.mark_done();
        }
    }
}

pub struct JoinHandle<T>(Arc<dyn DynTask<T, TaskMetadata>>);
pub struct CancelHandle(Weak<dyn Cancellable>);

impl<T> JoinHandle<T> {
    #[allow(unused)]
    pub fn spawn_location(&self) -> &'static Location<'static> {
        self.0.metadata().spawn_location
    }

    pub fn cancel_handle(&self) -> CancelHandle {
        let coerce: Weak<dyn DynTask<T, TaskMetadata>> = Arc::downgrade(&self.0);
        CancelHandle(coerce)
    }
}

impl<T> Future for JoinHandle<T> {
    type Output = T;

    #[inline]
    fn poll(self: Pin<&mut Self>, ctx: &mut Context<'_>) -> Poll<Self::Output> {
        self.0.poll_join(ctx)
    }
}

impl CancelHandle {
    pub fn cancel(&self) {
        if let Some(t) = self.0.upgrade() {
            t.cancel();
        }
    }
}

pub struct AbortOnDropHandle<T> {
    join_handle: JoinHandle<T>,
    cancel_handle: CancelHandle,
}

impl<T> AbortOnDropHandle<T> {
    pub fn new(join_handle: JoinHandle<T>) -> Self {
        let cancel_handle = join_handle.cancel_handle();
        Self {
            join_handle,
            cancel_handle,
        }
    }
}

impl<T> Future for AbortOnDropHandle<T> {
    type Output = T;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.join_handle).poll(cx)
    }
}

impl<T> Drop for AbortOnDropHandle<T> {
    fn drop(&mut self) {
        self.cancel_handle.cancel();
    }
}

/// A task ready to run.
type ReadyTask = Arc<dyn Runnable<TaskMetadata>>;

/// A per-thread task list.
struct ThreadLocalTaskList {
    // May be used from any thread.
    high_prio_tasks_stealer: Stealer<ReadyTask>,

    // SAFETY: these may only be used on the thread this task list belongs to.
    high_prio_tasks: WorkQueue<ReadyTask>,
    local_slot: UnsafeCell<Option<ReadyTask>>,
}

unsafe impl Sync for ThreadLocalTaskList {}

struct Executor {
    thread_numa_regions: Vec<NumaRegionId>,
    thread_task_lists: Vec<CachePadded<ThreadLocalTaskList>>,
    global_high_prio_task_queue: Injector<ReadyTask>,
    global_low_prio_task_queue: Injector<ReadyTask>,
    thread_name_idx: AtomicUsize,

    // These three are tracked per NUMA region.
    park_groups: Vec<ParkGroup>,
    thread_id_send: Vec<Sender<Arc<AtomicUsize>>>,
    thread_id_recv: Vec<Receiver<Arc<AtomicUsize>>>,
    num_runners_without_identity: Vec<AtomicUsize>,
}

impl Executor {
    fn unpark_one_worker_random_numa_region(&self) {
        if self.park_groups.len() == 1 {
            self.park_groups[0].unpark_one();
        } else {
            let mut rng = rand::rng();
            for index in random_permutation(self.park_groups.len() as u32, &mut rng) {
                if self.park_groups[index as usize].unpark_one() {
                    break;
                }
            }
        }
    }

    fn schedule_task(&self, task: ReadyTask) {
        let thread = TLS_THREAD_ID.get();
        let meta = task.metadata();
        let opt_ttl = self.thread_task_lists.get(thread);

        let mut use_global_queue = opt_ttl.is_none();
        if meta.freshly_spawned.load(Ordering::Relaxed) {
            use_global_queue = true;
            meta.freshly_spawned.store(false, Ordering::Relaxed);
        }

        if use_global_queue {
            // Scheduled from an unknown thread, add to global queue and wake
            // a worker in a random NUMA region.
            if meta.priority == TaskPriority::High {
                self.global_high_prio_task_queue.push(task);
            } else {
                self.global_low_prio_task_queue.push(task);
            }

            self.unpark_one_worker_random_numa_region();
        } else {
            let ttl = opt_ttl.unwrap();
            let numa = self.thread_numa_regions[thread];
            // SAFETY: this slot may only be accessed from the local thread, which we are.
            let slot = unsafe { &mut *ttl.local_slot.get() };

            if meta.priority == TaskPriority::High {
                // Insert new task into thread local slot, taking out the old task.
                let Some(task) = slot.replace(task) else {
                    // We pushed a task into our local slot which was empty. Since
                    // we are already awake, no need to notify anyone.
                    return;
                };

                ttl.high_prio_tasks.push(task);
                if !self.park_groups[numa.0].unpark_one() && self.park_groups.len() > 1 {
                    self.unpark_one_worker_random_numa_region();
                }
            } else {
                // Optimization: while this is a low priority task we have no
                // high priority tasks on this thread so we'll execute this one.
                if ttl.high_prio_tasks.is_empty() && slot.is_none() {
                    *slot = Some(task);
                } else {
                    self.global_low_prio_task_queue.push(task);
                    if !self.park_groups[numa.0].unpark_one() && self.park_groups.len() > 1 {
                        self.unpark_one_worker_random_numa_region();
                    }
                }
            }
        }
    }

    fn try_steal_task<R: Rng>(&self, thread: usize, rng: &mut R) -> Option<ReadyTask> {
        // Try to get a global task.
        loop {
            match self.global_high_prio_task_queue.steal() {
                Steal::Empty => break,
                Steal::Success(task) => return Some(task),
                Steal::Retry => std::hint::spin_loop(),
            }
        }

        loop {
            match self.global_low_prio_task_queue.steal() {
                Steal::Empty => break,
                Steal::Success(task) => return Some(task),
                Steal::Retry => std::hint::spin_loop(),
            }
        }

        // Try to steal tasks.
        let ttl = &self.thread_task_lists[thread];
        let steal_iters = 4;
        for steal_idx in 0..steal_iters {
            // For the first few steal attempts try to limit ourselves to our
            // own NUMA region, then on the last attempt try globally.
            let limit_to_numa_region = steal_idx != steal_iters - 1;

            let mut retry = true;
            while retry {
                retry = false;

                for idx in random_permutation(self.thread_task_lists.len() as u32, rng) {
                    if limit_to_numa_region
                        && self.thread_numa_regions[thread]
                            != self.thread_numa_regions[idx as usize]
                    {
                        continue;
                    }

                    let foreign_ttl = &self.thread_task_lists[idx as usize];
                    match foreign_ttl
                        .high_prio_tasks_stealer
                        .steal_batch_and_pop(&ttl.high_prio_tasks)
                    {
                        Steal::Empty => {},
                        Steal::Success(task) => return Some(task),
                        Steal::Retry => retry = true,
                    }
                }

                std::hint::spin_loop()
            }
        }

        None
    }

    fn runner(&self, initial_thread_id: Option<usize>, numa_region: NumaRegionId) {
        TLS_THREAD_ID.set(initial_thread_id.unwrap_or(usize::MAX));
        TLS_NUMA_REGION.set(numa_region.0);
        ALLOW_RAYON_THREADS.set(false);
        THREAD_SPAWNED_BY_POLARS_EXECUTOR.set(true);

        pin_thread_to_numa_region(numa_region);

        let mut rng = SmallRng::from_rng(&mut rand::rng());
        let mut worker = self.park_groups[numa_region.0].new_worker();

        loop {
            // If we're a runner without an assigned thread id, get one.
            let mut thread_id = TLS_THREAD_ID.get();
            if thread_id == usize::MAX {
                if let Some(tid) = self.acquire_thread_identity(numa_region) {
                    TLS_THREAD_ID.set(tid);
                    thread_id = tid;
                } else {
                    return;
                }
            }

            let ttl = &self.thread_task_lists[thread_id];
            let mut local = true;
            let task = (|| {
                // Try to get a task from LIFO slot.
                if let Some(task) = unsafe { (*ttl.local_slot.get()).take() } {
                    return Some(task);
                }

                // Try to get a local high-priority task.
                if let Some(task) = ttl.high_prio_tasks.pop() {
                    return Some(task);
                }

                // Try to steal a task.
                local = false;
                if let Some(task) = self.try_steal_task(thread_id, &mut rng) {
                    return Some(task);
                }

                // Prepare to park, then try one more steal attempt.
                let park = worker.prepare_park();
                if let Some(task) = self.try_steal_task(thread_id, &mut rng) {
                    return Some(task);
                }

                park.park();
                None
            })();

            if let Some(task) = task {
                // Try to recruit another worker, and if there's no idle workers
                // left in this NUMA region, one from another.
                if worker.recruit_next() == Some(false) && self.park_groups.len() > 1 {
                    self.unpark_one_worker_random_numa_region();
                }

                if let Some(metrics) = task.metadata().metrics.clone() {
                    let start = Instant::now();
                    task.run(Some(&|done| {
                        metrics.record_poll(start, Instant::now(), !local, done)
                    }));
                } else {
                    task.run(None);
                }
            }
        }
    }

    fn spawn_runner_without_identity(&self, numa_region: NumaRegionId) {
        self.num_runners_without_identity[numa_region.0].fetch_add(1, Ordering::AcqRel);
        let t = self.thread_name_idx.fetch_add(1, Ordering::Relaxed);
        std::thread::Builder::new()
            .name(format!("async-executor-{t}"))
            .spawn(move || Self::global().runner(None, numa_region))
            .unwrap();
    }

    fn acquire_thread_identity(&self, numa_region: NumaRegionId) -> Option<usize> {
        loop {
            match self.thread_id_recv[numa_region.0].recv_timeout(Duration::from_secs(10)) {
                Ok(tid_msg) => {
                    let thread_id = tid_msg.swap(usize::MAX, Ordering::AcqRel);
                    if thread_id != usize::MAX {
                        // Important: we check queue again after reducing count.
                        let num_left = self.num_runners_without_identity[numa_region.0]
                            .fetch_sub(1, Ordering::AcqRel)
                            - 1;
                        if num_left == 0 && !self.thread_id_recv[numa_region.0].is_empty() {
                            self.spawn_runner_without_identity(numa_region);
                        }
                        return Some(thread_id);
                    }
                },
                Err(_) => {
                    // Important: we check queue again after reducing count.
                    self.num_runners_without_identity[numa_region.0].fetch_sub(1, Ordering::AcqRel);
                    if self.thread_id_recv[numa_region.0].is_empty() {
                        return None;
                    }
                    self.num_runners_without_identity[numa_region.0].fetch_add(1, Ordering::AcqRel);
                },
            }
        }
    }

    fn ensure_runner_without_identity_exists(&self, numa_region: NumaRegionId) {
        if self.num_runners_without_identity[numa_region.0].fetch_add(0, Ordering::AcqRel) == 0 {
            self.spawn_runner_without_identity(numa_region);
        }
    }

    fn global() -> &'static Executor {
        GLOBAL_SCHEDULER.get_or_init(|| {
            let n_threads = polars_config::config().max_threads();
            let thread_numa_regions: Vec<_> = (0..n_threads).map(cpu_idx_to_numa_region).collect();
            let thread_task_lists = (0..n_threads)
                .map(|t| {
                    let numa_region = thread_numa_regions[t];
                    std::thread::Builder::new()
                        .name(format!("async-executor-{t}"))
                        .spawn(move || Self::global().runner(Some(t), numa_region))
                        .unwrap();

                    let high_prio_tasks = WorkQueue::new_lifo();
                    CachePadded::new(ThreadLocalTaskList {
                        high_prio_tasks_stealer: high_prio_tasks.stealer(),
                        high_prio_tasks,
                        local_slot: UnsafeCell::new(None),
                    })
                })
                .collect();
            let (thread_id_send, thread_id_recv) = (0..num_numa_regions())
                .map(|_| crossbeam_channel::unbounded())
                .unzip();
            let park_groups = (0..num_numa_regions()).map(|_| ParkGroup::new()).collect();
            Self {
                park_groups,
                thread_numa_regions,
                thread_task_lists,
                global_high_prio_task_queue: Injector::new(),
                global_low_prio_task_queue: Injector::new(),
                thread_id_send,
                thread_id_recv,
                thread_name_idx: AtomicUsize::new(n_threads),
                num_runners_without_identity: (0..num_numa_regions())
                    .map(|_| AtomicUsize::new(0))
                    .collect(),
            }
        })
    }
}

pub struct TaskScope<'scope, 'env: 'scope> {
    // Keep track of in-progress tasks so we can forcibly cancel them
    // when the scope ends, to ensure the lifetimes are respected.
    // Tasks add their own key to completed_tasks when done so we can
    // reclaim the memory used by the cancel_handles.
    cancel_handles: Mutex<SlotMap<TaskKey, CancelHandle>>,
    completed_tasks: Arc<Mutex<Vec<TaskKey>>>,
    task_metrics: Cell<Option<&'scope TaskMetricAggregator>>,

    // Copied from std::thread::scope. Necessary to prevent unsoundness.
    scope: PhantomData<&'scope mut &'scope ()>,
    env: PhantomData<&'env mut &'env ()>,
}

impl<'scope> TaskScope<'scope, '_> {
    // Not Drop because that extends lifetimes.
    fn destroy(&self) {
        // Make sure all tasks are cancelled. If cancelling one panics the guard cancels
        // the rest while unwinding, where another panic aborts the process.
        let mut cancel_handles = self.cancel_handles.lock();
        let mut remaining = DropGuard::new(cancel_handles.drain(), |remaining| {
            remaining.for_each(|(_, t)| t.cancel())
        });
        remaining.by_ref().for_each(|(_, t)| t.cancel());
    }

    fn clear_completed_tasks(&self) {
        let mut cancel_handles = self.cancel_handles.lock();
        for t in self.completed_tasks.lock().drain(..) {
            cancel_handles.remove(t);
        }
    }

    /// Sets the aggregator used for the metrics of tasks spawned hereafter.
    pub fn set_task_metrics(&self, task_metrics: Option<&'scope TaskMetricAggregator>) {
        self.task_metrics.set(task_metrics);
    }

    #[track_caller]
    pub fn spawn_task<F: Future + Send + 'scope>(
        &self,
        priority: TaskPriority,
        fut: F,
    ) -> JoinHandle<F::Output>
    where
        <F as Future>::Output: Send + 'static,
    {
        let spawn_location = Location::caller();
        let metrics = self
            .task_metrics
            .get()
            .map(TaskMetricAggregator::new_task_metrics);
        self.clear_completed_tasks();

        let mut runnable = None;
        let mut join_handle = None;
        self.cancel_handles.lock().insert_with_key(|task_key| {
            let dyn_task = unsafe {
                // SAFETY: we make sure to cancel this task before 'scope ends.
                let executor = Executor::global();
                let on_wake = move |task| executor.schedule_task(task);
                task::spawn_with_lifetime(
                    fut,
                    on_wake,
                    TaskMetadata {
                        spawn_location,
                        priority,
                        freshly_spawned: AtomicBool::new(true),
                        scoped: Some(ScopedTaskMetadata {
                            task_key,
                            completed_tasks: Arc::downgrade(&self.completed_tasks),
                        }),
                        metrics,
                    },
                )
            };
            runnable = Some(Arc::clone(&dyn_task));
            let jh = JoinHandle(dyn_task);
            let cancel_handle = jh.cancel_handle();
            join_handle = Some(jh);
            cancel_handle
        });
        runnable.unwrap().schedule();
        join_handle.unwrap()
    }
}

pub fn task_scope<'env, F, T>(task_metrics: Option<&'env TaskMetricAggregator>, f: F) -> T
where
    F: for<'scope> FnOnce(&'scope TaskScope<'scope, 'env>) -> T,
{
    // By having this local variable inaccessible to anyone we guarantee
    // that either abort is called killing the entire process, or that this
    // executor is properly destroyed.
    let scope = TaskScope {
        cancel_handles: Mutex::default(),
        completed_tasks: Arc::new(Mutex::default()),
        task_metrics: Cell::new(task_metrics),
        scope: PhantomData,
        env: PhantomData,
    };

    let result = std::panic::catch_unwind(AssertUnwindSafe(|| f(&scope)));

    // Make sure all tasks are properly destroyed.
    scope.destroy();

    match result {
        Err(e) => std::panic::resume_unwind(e),
        Ok(result) => result,
    }
}

#[track_caller]
pub fn spawn<F: Future + Send + 'static>(
    priority: TaskPriority,
    task_metrics: Option<&TaskMetricAggregator>,
    fut: F,
) -> JoinHandle<F::Output>
where
    <F as Future>::Output: Send + 'static,
{
    let spawn_location = Location::caller();
    let executor = Executor::global();
    let on_wake = move |task| executor.schedule_task(task);
    let metrics = task_metrics.map(TaskMetricAggregator::new_task_metrics);
    let dyn_task = task::spawn(
        fut,
        on_wake,
        TaskMetadata {
            spawn_location,
            priority,
            freshly_spawned: AtomicBool::new(true),
            scoped: None,
            metrics,
        },
    );
    Arc::clone(&dyn_task).schedule();
    JoinHandle(dyn_task)
}

/// Runs the given function on this thread while allowing another thread to take
/// over this thread's task execution duties.
///
/// Simply directly calls f() if this thread is not an async executor thread.
pub fn block_in_place<R, F: FnOnce() -> R>(f: F) -> R {
    let thread_id = TLS_THREAD_ID.replace(usize::MAX);
    if thread_id == usize::MAX {
        return f();
    }
    let numa_region = TLS_NUMA_REGION.get();

    // Send off our thread id to another runner, we just become an ordinary thread.
    let executor = Executor::global();
    let msg = Arc::new(AtomicUsize::new(thread_id));
    executor.thread_id_send[numa_region]
        .send(msg.clone())
        .unwrap();
    executor.ensure_runner_without_identity_exists(NumaRegionId(numa_region)); // Important: *after* sending in channel.

    // Try to steal our thread id back afterwards, even if f panics. If we can't
    // steal our thread id back we become a runner without identity.
    let _restore_identity = DropGuard::new(msg, |msg| {
        let thread_id = msg.swap(usize::MAX, Ordering::AcqRel);
        if thread_id != usize::MAX {
            TLS_THREAD_ID.set(thread_id);
        } else {
            executor.num_runners_without_identity[numa_region].fetch_add(1, Ordering::AcqRel);
        }
    });

    f()
}

fn random_permutation<R: Rng>(len: u32, rng: &mut R) -> impl Iterator<Item = u32> {
    let modulus = len.next_power_of_two();
    let halfwidth = modulus.trailing_zeros() / 2;
    let mask = modulus - 1;
    let displace_zero = rng.random::<u32>();
    let odd1 = rng.random::<u32>() | 1;
    let odd2 = rng.random::<u32>() | 1;
    let uniform_first = ((rng.random::<u32>() as u64 * len as u64) >> 32) as u32;

    (0..modulus)
        .map(move |mut i| {
            // Invertible permutation on [0, modulus).
            i = i.wrapping_add(displace_zero);
            i = i.wrapping_mul(odd1);
            i ^= (i & mask) >> halfwidth;
            i = i.wrapping_mul(odd2);
            i & mask
        })
        .filter(move |i| *i < len)
        .map(move |mut i| {
            i += uniform_first;
            if i >= len {
                i -= len;
            }
            i
        })
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::pin::pin;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::task::{Context, Waker};
    use std::time::{Duration, Instant};

    use parking_lot::Mutex;

    use super::{TaskMetricAggregator, TaskPriority, clock_ns, task_scope};

    struct SetOnDrop<'a>(&'a AtomicBool);

    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    /// Tearing down a scope cancels its tasks one by one; a task still mid-poll on a worker,
    /// joining a sibling cancelled before it, must not panic (#192).
    #[test]
    fn join_sibling_cancelled_by_scope_teardown() {
        let sibling_cancelled = AtomicBool::new(false);
        let outcome = Mutex::new(None);
        let (started_send, started_recv) = std::sync::mpsc::channel();

        task_scope(None, |scope| {
            let guard = SetOnDrop(&sibling_cancelled);
            // Spawned first, so the teardown cancels it first.
            let sibling = scope.spawn_task(TaskPriority::High, async move {
                let _guard = guard;
                std::future::pending::<()>().await
            });

            let sibling_cancelled = &sibling_cancelled;
            let outcome = &outcome;
            scope.spawn_task(TaskPriority::High, async move {
                let mut sibling = pin!(sibling);
                let mut cx = Context::from_waker(Waker::noop());
                assert!(sibling.as_mut().poll(&mut cx).is_pending());
                started_send.send(()).unwrap();

                // Stay mid-poll until the teardown has cancelled the sibling (and released its
                // lock), then join it once more.
                let deadline = Instant::now() + Duration::from_secs(30);
                while !sibling_cancelled.load(Ordering::SeqCst) && Instant::now() < deadline {
                    std::thread::yield_now();
                }
                std::thread::sleep(Duration::from_millis(100));
                let polled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    sibling.as_mut().poll(&mut cx).is_pending()
                }));
                *outcome.lock() = Some(polled.is_ok_and(|pending| pending));
            });

            // Leave the scope only once the joiner is running.
            started_recv.recv().unwrap();
        });

        assert!(sibling_cancelled.load(Ordering::SeqCst));
        assert_eq!(*outcome.lock(), Some(true));
    }

    #[test]
    fn the_poll_span_covers_the_polls_of_all_tasks() {
        const WORK: Duration = Duration::from_millis(30);
        let aggregator = TaskMetricAggregator::default();
        assert!(aggregator.snapshot().poll_span_ns.is_none());

        let before = clock_ns(Instant::now());
        let (done_send, done_recv) = std::sync::mpsc::channel();
        task_scope(Some(&aggregator), |scope| {
            let workers: Vec<_> = (0..2)
                .map(|_| scope.spawn_task(TaskPriority::High, async { std::thread::sleep(WORK) }))
                .collect();
            scope.set_task_metrics(None);
            scope.spawn_task(TaskPriority::High, async move {
                for worker in workers {
                    worker.await;
                }
                done_send.send(()).unwrap();
            });
            done_recv.recv().unwrap();
        });

        // A poll is recorded before its task can be joined.
        let snapshot = aggregator.snapshot();
        let after = clock_ns(Instant::now());

        assert_eq!(snapshot.total_polls, 2);
        let (first, last) = snapshot.poll_span_ns.unwrap();
        assert!(before <= first && first <= last && last <= after);
        assert!(last - first >= WORK.as_nanos() as u64);
        assert!(snapshot.total_poll_time_ns >= 2 * WORK.as_nanos() as u64);
    }
}
