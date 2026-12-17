use std::cell::UnsafeCell;
use std::future::Future;
use std::marker::PhantomData;
use std::mem::{ManuallyDrop, MaybeUninit};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::ptr::NonNull;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

use crate::FfiSafe;
use crate::unwind::FfiUnwind;
use crate::waker::{AtomicFfiWaker, FfiWaker};

/// A future that can be passed across an FFI boundary and awaited on either side.
///
/// `task` points to an object whose first field is a pointer to its `FfiFutureVTable`.
#[must_use = "futures do nothing unless polled"]
#[repr(transparent)]
pub struct FfiFuture<T: FfiSafe> {
    task: *const NonNull<FfiFutureVTable>,
    _output: PhantomData<fn() -> T>,
}

/// Defined by the library that created the future. The functions may be called from any thread,
/// but never at the same time for the same task.
///
/// Only read one field at a time through a raw pointer, never through a reference: another
/// library's vtable can be shorter or longer than this struct.
#[repr(C)]
struct FfiFutureVTable {
    /// The number of functions, so that new ones can be added at the end later.
    len: u64,
    /// Polls the future once. Returns 1 if the future is still pending. Returns 0 if it finished,
    /// after writing its output, or its panic, to `out` as an `FfiUnwind<T>` that the caller now
    /// owns. Returns 2 if it had already finished. `cx` is only borrowed for the call.
    poll: unsafe extern "C" fn(task: *const (), cx: *const FfiContext, out: *mut ()) -> FfiPoll,
    /// Drops the future, and returns a panic from its destructor. Called at most once, and no
    /// function is called after it.
    drop: unsafe extern "C" fn(task: *const ()) -> FfiUnwind<()>,
}

/// The `Context` of a poll. A future ignores extensions in `ext` that it does not recognise, and
/// `poll` returns values other than 0, 1 and 2 only when an extension asks for them.
#[repr(C)]
struct FfiContext {
    waker: *const FfiWaker,
    ext: *const (), // Currently unused.
}

// `new` requires a `Send` future, and the output is only ever returned to the thread that polls.
unsafe impl<T: FfiSafe> Send for FfiFuture<T> {}

unsafe impl<T: FfiSafe> FfiSafe for FfiFuture<T> {}

#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct FfiPoll(u8);

impl FfiPoll {
    const READY: Self = Self(0);
    const PENDING: Self = Self(1);
    const FINISHED: Self = Self(2);
}

impl<T: FfiSafe> Future for FfiFuture<T> {
    type Output = T;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut out = MaybeUninit::<FfiUnwind<T>>::uninit();
        let status = FfiWaker::with_borrowed(cx.waker(), |waker| unsafe {
            let cx = FfiContext {
                waker,
                ext: std::ptr::null(),
            };
            ((*self.vtable()).poll)(self.task.cast(), &cx, out.as_mut_ptr().cast())
        });
        match status {
            FfiPoll::PENDING => Poll::Pending,
            FfiPoll::READY => Poll::Ready(unsafe { out.assume_init() }.unwrap()),
            FfiPoll::FINISHED => panic!("`FfiFuture` polled after completion"),
            _ => unreachable!(),
        }
    }
}

impl<T: FfiSafe> Drop for FfiFuture<T> {
    fn drop(&mut self) {
        unsafe { ((*self.vtable()).drop)(self.task.cast()) }.unwrap()
    }
}

impl<T: FfiSafe> FfiFuture<T> {
    pub fn new<F>(future: F) -> Self
    where
        F: Future<Output = T> + Send + 'static,
    {
        let task = Arc::new(Task {
            vtable: &Task::<F>::VTABLE,
            poller: AtomicFfiWaker::new(),
            state: UnsafeCell::new(State::Running(future)),
        });
        Self {
            task: Arc::into_raw(task).cast(),
            _output: PhantomData,
        }
    }

    fn vtable(&self) -> *const FfiFutureVTable {
        unsafe { (*self.task).as_ptr() }
    }
}

/// The allocation behind an `FfiFuture`. The `FfiFuture` holds one reference, the inner future's
/// wakers the others; until the future finishes, waking them wakes the last poller.
#[repr(C)]
struct Task<F: Future> {
    vtable: &'static FfiFutureVTable,
    poller: AtomicFfiWaker,
    /// Only accessed through the `FfiFuture`, which is used by one thread at a time.
    state: UnsafeCell<State<F>>,
}

enum State<F> {
    Running(F),
    Finished,
}

// Wakers on other threads only access `poller`.
unsafe impl<F: Future + Send> Sync for Task<F> {}

impl<F: Future<Output: FfiSafe> + Send + 'static> Task<F> {
    const VTABLE: FfiFutureVTable = FfiFutureVTable {
        len: 2,
        poll: poll_task::<F>,
        drop: drop_task::<F>,
    };
}

impl<F: Future> Task<F> {
    /// # Safety
    /// Must be called through the `FfiFuture`.
    unsafe fn finish(&self) {
        drop(self.poller.take());
        unsafe { *self.state.get() = State::Finished };
    }
}

impl<F: Future + Send + 'static> Wake for Task<F> {
    fn wake(self: Arc<Self>) {
        self.poller.wake()
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.poller.wake()
    }
}

unsafe extern "C" fn poll_task<F: Future<Output: FfiSafe> + Send + 'static>(
    task: *const (),
    cx: *const FfiContext,
    out: *mut (),
) -> FfiPoll {
    let task_ptr = task.cast::<Task<F>>();
    let task = unsafe { &*task_ptr };
    let State::Running(future) = (unsafe { &mut *task.state.get() }) else {
        return FfiPoll::FINISHED;
    };
    task.poller.register(unsafe { &*(*cx).waker });

    // Borrows the `FfiFuture`'s reference, so polling does not touch the reference count.
    let task_waker = ManuallyDrop::new(Waker::from(unsafe { Arc::from_raw(task_ptr) }));
    let future = unsafe { Pin::new_unchecked(future) };
    let poll = catch_unwind(AssertUnwindSafe(|| {
        future.poll(&mut Context::from_waker(&task_waker))
    }));
    if let Ok(Poll::Pending) = poll {
        return FfiPoll::PENDING;
    }
    let finish = catch_unwind(AssertUnwindSafe(|| unsafe { task.finish() }));
    let output = match (poll, finish) {
        (Err(payload), _) | (Ok(_), Err(payload)) => FfiUnwind::from_panic(payload),
        (Ok(Poll::Ready(output)), Ok(())) => FfiUnwind::ok(output),
        (Ok(Poll::Pending), Ok(())) => unreachable!(),
    };
    unsafe { out.cast::<FfiUnwind<F::Output>>().write(output) };
    FfiPoll::READY
}

unsafe extern "C" fn drop_task<F: Future>(task: *const ()) -> FfiUnwind<()> {
    let task = unsafe { Arc::from_raw(task.cast::<Task<F>>()) };
    FfiUnwind::catch(|| unsafe { task.finish() })
}
