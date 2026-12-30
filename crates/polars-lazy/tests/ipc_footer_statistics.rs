//! IPC footer statistics: the minimum, maximum and null count per record batch, and skipping
//! record batches by them.
#![cfg(all(feature = "ipc", feature = "streaming"))]

use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use polars_arrow::io::ipc::read::read_file_metadata;
use polars_arrow::io::ipc::write::default_ipc_fields;
use polars_core::df;
use polars_core::prelude::*;
use polars_core::series::IsSorted;
use polars_io::SerWriter;
use polars_io::ipc::pl_ipc_metadata::{
    POLARS_IPC_METADATA_KEY, PlIpcBatchStatistics, PlIpcColumnStatistics, PlIpcMetadata, PlIpcValue,
};
use polars_io::ipc::{IpcScanOptions, IpcWriter};
use polars_lazy::prelude::*;
use polars_plan::dsl::{
    CastColumnsPolicy, FileWriteFormat, MissingColumnsPolicy, SinkDestination, SinkTarget,
    UnifiedScanArgs, UnifiedSinkArgs,
};
use polars_utils::pl_path::PlRefPath;

/// Serializes the tests, as some of them set an environment variable that changes every scan.
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Takes `ENV_LOCK`, also after a test that held it failed.
fn lock() -> MutexGuard<'static, ()> {
    ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A directory for the files of a test, deleted when this is dropped.
struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "polars-ipc-statistics-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// 40 rows: `a` is 0 to 39, `b` a string of `a`, `c` is `a` reversed.
fn frame() -> DataFrame {
    let a = Series::new("a".into(), (0..40i64).collect::<Vec<_>>());
    let b = Series::new(
        "b".into(),
        (0..40).map(|i| format!("row {i}")).collect::<Vec<_>>(),
    );
    let c = Series::new("c".into(), (0..40i64).rev().collect::<Vec<_>>());
    DataFrame::new_infer_height(vec![a.into(), b.into(), c.into()]).unwrap()
}

/// Writes `batches` to an IPC file at `path`, one record batch each, with `metadata` as the
/// Polars metadata in the footer.
fn write_batches(batches: &[DataFrame], path: &Path, metadata: Option<&PlIpcMetadata>) {
    let schema = batches[0].schema();
    let arrow_schema = schema.to_arrow(CompatLevel::newest());
    let ipc_fields = default_ipc_fields(arrow_schema.iter_values());
    let mut writer = IpcWriter::new(File::create(path).unwrap())
        .batched(schema, ipc_fields)
        .unwrap();
    for batch in batches {
        writer.write_batch(batch).unwrap();
    }
    if let Some(metadata) = metadata {
        writer.set_custom_metadata(vec![(
            POLARS_IPC_METADATA_KEY.into(),
            serde_json::to_string(metadata).unwrap(),
        )]);
    }
    writer.finish().unwrap();
}

/// Writes `df` to an IPC file at `path` in record batches of 10 rows. The footer holds the row
/// counts, and the minimum, maximum and null count of `statistics_columns` per record batch, as
/// a writer that names these columns writes them.
fn write_ipc(df: &DataFrame, path: &Path, statistics_columns: &[&str]) {
    let batches: Vec<DataFrame> = (0..df.height())
        .step_by(10)
        .map(|offset| df.slice((offset as i64, 10)))
        .collect();
    let mut metadata = PlIpcMetadata::default();
    for batch in &batches {
        let rows = metadata.num_rows().unwrap_or(0) + batch.height() as IdxSize;
        metadata.record_batch_cum_len.push(rows);
    }
    for &name in statistics_columns {
        let mut statistics = PlIpcColumnStatistics::new(name.into());
        for batch in &batches {
            let column = batch.column(name).unwrap();
            statistics.push(Some(PlIpcBatchStatistics::from_column(column).unwrap()));
        }
        metadata.column_statistics.push(statistics);
    }
    write_batches(&batches, path, Some(&metadata));
}

/// Collects `lf` with predicates applied after the reader only.
fn collect_not_pushed(lf: LazyFrame) -> PolarsResult<DataFrame> {
    // SAFETY: The lock that every test holds keeps the others from running meanwhile.
    unsafe { std::env::set_var("POLARS_FORCE_EMPTY_READER_CAPABILITIES", "1") };
    let out = collect(lf);
    unsafe { std::env::remove_var("POLARS_FORCE_EMPTY_READER_CAPABILITIES") };
    out
}

fn scan_ipc(paths: &[&Path], args: UnifiedScanArgs) -> LazyFrame {
    let sources = ScanSources::Paths(
        paths
            .iter()
            .map(|path| PlRefPath::new(path.to_str().unwrap()))
            .collect(),
    );
    let options = IpcScanOptions {
        use_footer_statistics: true,
        ..Default::default()
    };
    LazyFrame::scan_ipc_sources(sources, options, args).unwrap()
}

fn collect(lf: LazyFrame) -> PolarsResult<DataFrame> {
    Ok(lf.collect_with_engine(Engine::Streaming)?.unwrap_single())
}

fn footer_metadata(path: &Path) -> Option<PlIpcMetadata> {
    let metadata = read_file_metadata(&mut File::open(path).unwrap()).unwrap();
    PlIpcMetadata::from_ipc_footer(&metadata)
}

/// Overwrites with zeros the record batches of the IPC file at `path` for which `keep` returns
/// false. `keep` takes the position of a record batch in the file. The footer stays intact, so
/// the file opens, but reading a zeroed record batch fails.
fn zero_record_batches(path: &Path, keep: impl Fn(usize) -> bool) {
    let metadata = read_file_metadata(&mut File::open(path).unwrap()).unwrap();
    let mut file = OpenOptions::new().write(true).open(path).unwrap();
    for (i, block) in metadata.blocks.iter().enumerate() {
        if keep(i) {
            continue;
        }
        let len = block.meta_data_length as usize + block.body_length as usize;
        file.seek(SeekFrom::Start(block.offset as u64)).unwrap();
        file.write_all(&vec![0; len]).unwrap();
    }
}

fn a_between(low: i64, high: i64) -> Expr {
    col("a").gt_eq(lit(low)).and(col("a").lt_eq(lit(high)))
}

#[test]
fn ipc_sink_flags_option_no_footer_statistics() {
    let _lock = lock();
    let dir = TestDir::new();
    let path = dir.path("0.ipc");
    let mut df = frame();
    df.apply("a", |a| {
        let mut a = a.clone();
        a.set_sorted_flag(IsSorted::Ascending);
        a
    })
    .unwrap();
    df.lazy()
        .sink(
            SinkDestination::File {
                target: SinkTarget::Path(PlRefPath::new(path.to_str().unwrap())),
            },
            FileWriteFormat::Ipc(IpcWriterOptions {
                record_batch_size: Some(10),
                record_batch_statistics: true,
                ..Default::default()
            }),
            UnifiedSinkArgs::default(),
        )
        .unwrap()
        .collect_with_engine(Engine::Streaming)
        .unwrap();

    // `record_batch_statistics` writes the sorted flag of `a` and the row counts. It does not
    // write footer statistics.
    let md = footer_metadata(&path).unwrap();
    assert_eq!(md.record_batch_cum_len, [10, 20, 30, 40]);
    assert!(md.column_statistics.is_empty(), "{md:?}");
}

#[test]
fn ipc_filter_skips_record_batches() {
    let _lock = lock();
    let dir = TestDir::new();
    let path = dir.path("0.ipc");
    write_ipc(&frame(), &path, &["a"]);
    zero_record_batches(&path, |i| i == 1);

    let got = collect(scan_ipc(&[&path], Default::default()).filter(a_between(12, 17))).unwrap();
    assert_eq!(got, frame().slice((12i64, 6usize)));

    // Record batches 0, 2 and 3 cannot be read, so the read above skipped them.
    assert!(collect(scan_ipc(&[&path], Default::default())).is_err());
}

#[test]
fn ipc_filter_no_pushdown_same_rows() {
    let _lock = lock();
    let dir = TestDir::new();
    let path = dir.path("0.ipc");
    write_ipc(&frame(), &path, &["a"]);

    let lf = scan_ipc(&[&path], Default::default()).filter(a_between(12, 27));
    let pushed = collect(lf.clone()).unwrap();
    assert_eq!(pushed, frame().slice((12i64, 16usize)));
    assert_eq!(collect_not_pushed(lf).unwrap(), pushed);
}

#[test]
fn ipc_filter_with_slice() {
    let _lock = lock();
    let dir = TestDir::new();
    let path = dir.path("0.ipc");
    write_ipc(&frame(), &path, &["a"]);
    zero_record_batches(&path, |i| i == 1 || i == 2);

    // The scan slices before it filters.
    let got = collect(
        scan_ipc(&[&path], Default::default())
            .slice((15i64, 20usize))
            .filter(a_between(5, 22)),
    )
    .unwrap();
    assert_eq!(got, frame().slice((15i64, 8usize)));

    // The slice after the filter is not pushed into the scan.
    let got = collect(
        scan_ipc(&[&path], Default::default())
            .filter(a_between(12, 27))
            .slice((3i64, 4usize)),
    )
    .unwrap();
    assert_eq!(got, frame().slice((15i64, 4usize)));
}

#[test]
fn ipc_filter_with_row_index() {
    let _lock = lock();
    let dir = TestDir::new();
    let path = dir.path("0.ipc");
    write_ipc(&frame(), &path, &["a"]);
    zero_record_batches(&path, |i| i == 2);

    let want = frame()
        .with_row_index("idx".into(), Some(100))
        .unwrap()
        .slice((21i64, 5usize));

    // Filtered on a column with statistics.
    let got = collect(
        scan_ipc(&[&path], Default::default())
            .with_row_index("idx", Some(100))
            .filter(a_between(21, 25)),
    )
    .unwrap();
    assert_eq!(got, want);

    // Filtered on the row index, whose statistics follow from the row counts.
    let got = collect(
        scan_ipc(&[&path], Default::default())
            .with_row_index("idx", Some(100))
            .filter(col("idx").gt_eq(lit(121)).and(col("idx").lt_eq(lit(125)))),
    )
    .unwrap();
    assert_eq!(got, want);
}

#[test]
fn ipc_filter_column_without_statistics_reads_all() {
    let _lock = lock();
    let dir = TestDir::new();
    let path = dir.path("0.ipc");
    write_ipc(&frame(), &path, &["a"]);

    // `c` has no statistics, so every record batch is read.
    let got =
        collect(scan_ipc(&[&path], Default::default()).filter(col("c").gt_eq(lit(30)))).unwrap();
    assert_eq!(got, frame().slice((0i64, 10usize)));
}

#[test]
fn ipc_filter_no_footer_statistics_reads_all() {
    let _lock = lock();
    let dir = TestDir::new();
    let path = dir.path("0.ipc");
    let batches: Vec<DataFrame> = (0..4)
        .map(|i| frame().slice((i * 10i64, 10usize)))
        .collect();
    write_batches(&batches, &path, None);
    assert!(footer_metadata(&path).is_none());

    let got = collect(scan_ipc(&[&path], Default::default()).filter(a_between(12, 17))).unwrap();
    assert_eq!(got, frame().slice((12i64, 6usize)));

    let got = collect(
        scan_ipc(&[&path], Default::default())
            .with_row_index("idx", None)
            .filter(col("idx").gt_eq(lit(35))),
    )
    .unwrap();
    assert_eq!(
        got,
        frame()
            .with_row_index("idx".into(), None)
            .unwrap()
            .slice((35i64, 5usize))
    );
}

#[test]
fn ipc_filter_cast_column_skips() {
    let _lock = lock();
    let dir = TestDir::new();
    let paths = [dir.path("0.ipc"), dir.path("1.ipc")];
    write_ipc(&frame(), &paths[0], &["a"]);
    // The second file stores `a` as Int32, which the scan casts to the Int64 of the first.
    let mut narrow = frame();
    narrow
        .apply("a", |a| a.cast(&DataType::Int32).unwrap())
        .unwrap();
    write_ipc(&narrow, &paths[1], &["a"]);
    zero_record_batches(&paths[1], |i| i == 1);

    let args = UnifiedScanArgs {
        cast_columns_policy: CastColumnsPolicy {
            integer_upcast: true,
            ..CastColumnsPolicy::ERROR_ON_MISMATCH
        },
        ..Default::default()
    };
    let got = collect(scan_ipc(&[&paths[0], &paths[1]], args).filter(a_between(12, 17))).unwrap();

    let mut want = frame().slice((12i64, 6usize));
    want.vstack_mut(&frame().slice((12i64, 6usize))).unwrap();
    assert_eq!(got, want);
}

#[test]
fn ipc_filter_missing_column_skips() {
    let _lock = lock();
    let dir = TestDir::new();
    let paths = [dir.path("0.ipc"), dir.path("1.ipc")];
    write_ipc(&frame(), &paths[0], &["a"]);
    // The second file has no column `c`, which the scan fills with nulls.
    write_ipc(&frame().drop("c").unwrap(), &paths[1], &["a"]);
    zero_record_batches(&paths[1], |i| i == 1);

    let args = UnifiedScanArgs {
        missing_columns_policy: MissingColumnsPolicy::Insert,
        ..Default::default()
    };
    let got = collect(scan_ipc(&[&paths[0], &paths[1]], args).filter(a_between(12, 17))).unwrap();

    let mut want = frame().slice((12i64, 6usize));
    let mut without_c = frame().slice((12i64, 6usize));
    without_c
        .with_column(Column::full_null("c".into(), 6, &DataType::Int64))
        .unwrap();
    want.vstack_mut(&without_c).unwrap();
    assert_eq!(got, want);
}

/// A footer with statistics `min = max = 1` for one record batch of a Float64 column `a`.
fn float_statistics_metadata() -> PlIpcMetadata {
    let one = Some(PlIpcValue::Int(1));
    let mut a = PlIpcColumnStatistics::new("a".into());
    a.push(Some(PlIpcBatchStatistics {
        min: one,
        max: one,
        null_count: 0,
    }));
    PlIpcMetadata {
        record_batch_cum_len: vec![2],
        column_statistics: vec![a],
    }
}

#[test]
fn ipc_filter_float_statistics_ignored() {
    let _lock = lock();
    let dir = TestDir::new();
    let path = dir.path("0.ipc");

    // The minimum and maximum leave out the NaN, which `a > 5.0` selects.
    let df = df!("a" => [1.0, f64::NAN]).unwrap();
    write_batches(
        std::slice::from_ref(&df),
        &path,
        Some(&float_statistics_metadata()),
    );
    let got =
        collect(scan_ipc(&[&path], Default::default()).filter(col("a").gt(lit(5.0)))).unwrap();
    assert_eq!(got.height(), 1);
    assert!(
        got.column("a")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap()
            .is_nan()
    );

    // The skip predicate already refuses `a > 5.0` on floats. `a < 0.5` it would skip by these
    // statistics, which do not match the rows, so the read shows they are not used.
    let df = df!("a" => [0.0, f64::NAN]).unwrap();
    write_batches(
        std::slice::from_ref(&df),
        &path,
        Some(&float_statistics_metadata()),
    );
    let got =
        collect(scan_ipc(&[&path], Default::default()).filter(col("a").lt(lit(0.5)))).unwrap();
    assert_eq!(got, df!("a" => [0.0]).unwrap());
}

/// Splits `df` into record batches of 10 rows.
fn batches_of_10(df: &DataFrame) -> Vec<DataFrame> {
    (0..df.height())
        .step_by(10)
        .map(|offset| df.slice((offset as i64, 10)))
        .collect()
}

/// Writes `df` with footer statistics of `statistics_columns` to a fresh file `name` in `dir`.
/// Checks that `filter` returns the same rows pushed into the reader as applied after it, with
/// only the record batches for which `reads` returns true readable.
fn check_skips(
    dir: &TestDir,
    name: &str,
    df: &DataFrame,
    statistics_columns: &[&str],
    filter: Expr,
    reads: impl Fn(usize) -> bool,
) {
    let path = dir.path(name);
    write_ipc(df, &path, statistics_columns);
    let lf = || scan_ipc(&[&path], Default::default()).filter(filter.clone());
    let want = collect_not_pushed(lf()).unwrap();
    assert_eq!(
        want,
        df.clone().lazy().filter(filter.clone()).collect().unwrap()
    );

    zero_record_batches(&path, &reads);
    assert_eq!(collect(lf()).unwrap(), want, "{filter:?}");
    // The control: the zeroed record batches cannot be read.
    if (0..df.height().div_ceil(10)).any(|i| !reads(i)) {
        assert!(collect(scan_ipc(&[&path], Default::default())).is_err());
    }
}

#[test]
fn ipc_filter_nulls_reads_needed_batches() {
    let _lock = lock();
    let dir = TestDir::new();
    // `n` is null in record batch 0 and 10 to 39 after it.
    let n: Vec<Option<i64>> = (0..40).map(|i| (i >= 10).then_some(i)).collect();
    let df = df!("a" => (0..40i64).collect::<Vec<_>>(), "n" => n).unwrap();

    check_skips(&dir, "is_null.ipc", &df, &["n"], col("n").is_null(), |i| {
        i == 0
    });
    check_skips(
        &dir,
        "is_not_null.ipc",
        &df,
        &["n"],
        col("n").is_not_null(),
        |i| i != 0,
    );
    // The skip predicate does not use the null count for range comparisons, so it reads the
    // record batch of nulls too. It does for equality.
    let range = col("n").gt_eq(lit(12i64)).and(col("n").lt_eq(lit(17i64)));
    check_skips(&dir, "range.ipc", &df, &["n"], range, |i| i <= 1);
    let equal = col("n").eq(lit(15i64));
    check_skips(&dir, "equal.ipc", &df, &["n"], equal, |i| i == 1);
}

#[test]
fn ipc_filter_boolean_column_skips() {
    let _lock = lock();
    let dir = TestDir::new();
    let flag: Vec<bool> = (0..40).map(|i| i >= 20).collect();
    let df = df!("a" => (0..40i64).collect::<Vec<_>>(), "flag" => flag).unwrap();

    let filter = col("flag").eq(lit(true));
    check_skips(&dir, "0.ipc", &df, &["flag"], filter, |i| i >= 2);
}

#[test]
fn ipc_filter_unknown_statistics_and_or() {
    let _lock = lock();
    let dir = TestDir::new();
    let path = dir.path("0.ipc");
    // Statistics of `a` for every record batch, and of `c` for all but record batch 1.
    let df = frame();
    let batches = batches_of_10(&df);
    let mut metadata = PlIpcMetadata::default();
    let mut a = PlIpcColumnStatistics::new("a".into());
    let mut c = PlIpcColumnStatistics::new("c".into());
    for (i, batch) in batches.iter().enumerate() {
        let rows = metadata.num_rows().unwrap_or(0) + batch.height() as IdxSize;
        metadata.record_batch_cum_len.push(rows);
        let statistics = |name| PlIpcBatchStatistics::from_column(batch.column(name).unwrap());
        a.push(Some(statistics("a").unwrap()));
        c.push((i != 1).then(|| statistics("c").unwrap()));
    }
    metadata.column_statistics = vec![a, c];

    // Rows 0 to 4 match. Record batch 1 can hold matches of `c` as far as the footer knows.
    let low_a = col("a").lt(lit(5i64));
    let high_c = col("c").gt_eq(lit(35i64));
    for (filter, reads) in [
        // Either side may match in record batch 1, so it is read.
        (low_a.clone().or(high_c.clone()), [true, true, false, false]),
        // `a` rules record batch 1 out on its own.
        (low_a.and(high_c), [true, false, false, false]),
    ] {
        write_batches(&batches, &path, Some(&metadata));
        let lf = || scan_ipc(&[&path], Default::default()).filter(filter.clone());
        let want = collect_not_pushed(lf()).unwrap();
        assert_eq!(want, df.slice((0i64, 5usize)), "{filter:?}");

        zero_record_batches(&path, |i| reads[i]);
        assert_eq!(collect(lf()).unwrap(), want, "{filter:?}");
    }

    // With record batch 1 zeroed too, the OR fails: unknown statistics never skip.
    write_batches(&batches, &path, Some(&metadata));
    zero_record_batches(&path, |i| i == 0);
    let filter = col("a").lt(lit(5i64)).or(col("c").gt_eq(lit(35i64)));
    assert!(collect(scan_ipc(&[&path], Default::default()).filter(filter)).is_err());
}

#[cfg(all(
    feature = "dtype-date",
    feature = "dtype-datetime",
    feature = "timezones"
))]
#[test]
fn ipc_filter_temporal_columns_skip() {
    let _lock = lock();
    let dir = TestDir::new();
    // A sorted Date column of days 0 to 39, and a sorted Datetime column with a time unit and
    // a time zone, 0 to 39 seconds after the epoch.
    let tz = TimeZone::opt_try_new(Some("Europe/Amsterdam")).unwrap();
    let datetime = DataType::Datetime(TimeUnit::Milliseconds, tz.clone());
    let d = Series::new("d".into(), (0..40i32).collect::<Vec<_>>())
        .cast(&DataType::Date)
        .unwrap();
    let t = Series::new("t".into(), (0..40i64).map(|s| s * 1000).collect::<Vec<_>>())
        .cast(&datetime)
        .unwrap();
    let df = DataFrame::new_infer_height(vec![d.into(), t.into()]).unwrap();

    // The footer holds days and milliseconds, and reads back as Date and Datetime.
    let path = dir.path("roundtrip.ipc");
    write_ipc(&df, &path, &["d", "t"]);
    let md = footer_metadata(&path).unwrap();
    let [min_d, max_d, _] = md.column_statistics[0].to_columns(&DataType::Date).unwrap();
    let firsts: Vec<i32> = (0..4).map(|b| b * 10).collect();
    let lasts: Vec<i32> = (0..4).map(|b| b * 10 + 9).collect();
    let as_date =
        |v: Vec<i32>| Column::from(Series::new("".into(), v).cast(&DataType::Date).unwrap());
    assert_eq!(min_d, as_date(firsts));
    assert_eq!(max_d, as_date(lasts));
    let [min_t, _, _] = md.column_statistics[1].to_columns(&datetime).unwrap();
    let firsts: Vec<i64> = (0..4).map(|b| b * 10_000).collect();
    let as_datetime =
        |v: Vec<i64>| Column::from(Series::new("".into(), v).cast(&datetime).unwrap());
    assert_eq!(min_t, as_datetime(firsts));

    let d_range = col("d")
        .gt_eq(lit(Scalar::new_date(12)))
        .and(col("d").lt_eq(lit(Scalar::new_date(17))));
    check_skips(&dir, "d.ipc", &df, &["d", "t"], d_range, |i| i == 1);
    let t_range = col("t")
        .gt_eq(lit(Scalar::new_datetime(
            22_000,
            TimeUnit::Milliseconds,
            tz.clone(),
        )))
        .and(col("t").lt_eq(lit(Scalar::new_datetime(
            25_000,
            TimeUnit::Milliseconds,
            tz,
        ))));
    check_skips(&dir, "t.ipc", &df, &["d", "t"], t_range, |i| i == 2);
}

#[test]
fn ipc_filter_batch_edge_values() {
    let _lock = lock();
    let dir = TestDir::new();
    let df = frame();
    // Record batch 1 holds 10 to 19, record batch 2 holds 20 to 29.
    let a = || col("a");
    check_skips(
        &dir,
        "ge_max.ipc",
        &df,
        &["a"],
        a().gt_eq(lit(19i64)),
        |i| i >= 1,
    );
    check_skips(&dir, "gt_max.ipc", &df, &["a"], a().gt(lit(19i64)), |i| {
        i >= 2
    });
    check_skips(
        &dir,
        "le_min.ipc",
        &df,
        &["a"],
        a().lt_eq(lit(10i64)),
        |i| i <= 1,
    );
    check_skips(&dir, "lt_min.ipc", &df, &["a"], a().lt(lit(10i64)), |i| {
        i == 0
    });
    check_skips(&dir, "eq_min.ipc", &df, &["a"], a().eq(lit(20i64)), |i| {
        i == 2
    });
    check_skips(&dir, "eq_max.ipc", &df, &["a"], a().eq(lit(29i64)), |i| {
        i == 2
    });
}

#[test]
fn ipc_filter_row_index_batch_edges() {
    let _lock = lock();
    let dir = TestDir::new();
    let path = dir.path("0.ipc");
    write_ipc(&frame(), &path, &["a"]);
    zero_record_batches(&path, |i| i == 2);
    let indexed = frame().with_row_index("idx".into(), Some(100)).unwrap();

    // Record batch 2 holds the row indices 120 to 129.
    for (idx, row) in [(120, 20i64), (129, 29)] {
        let got = collect(
            scan_ipc(&[&path], Default::default())
                .with_row_index("idx", Some(100))
                .filter(col("idx").eq(lit(idx))),
        )
        .unwrap();
        assert_eq!(got, indexed.slice((row, 1usize)), "idx == {idx}");
    }
}

#[test]
fn ipc_filter_row_index_second_file() {
    let _lock = lock();
    let dir = TestDir::new();
    let paths = [dir.path("0.ipc"), dir.path("1.ipc")];
    write_ipc(&frame(), &paths[0], &["a"]);
    write_ipc(&frame(), &paths[1], &["a"]);
    // The row indices 45 to 47 are in record batch 0 of the second file.
    zero_record_batches(&paths[0], |_| false);
    zero_record_batches(&paths[1], |i| i == 0);

    let got = collect(
        scan_ipc(&[&paths[0], &paths[1]], Default::default())
            .with_row_index("idx", None)
            .filter(col("idx").gt_eq(lit(45)).and(col("idx").lt_eq(lit(47)))),
    )
    .unwrap();
    let want = frame()
        .slice((5i64, 3usize))
        .with_row_index("idx".into(), Some(45))
        .unwrap();
    assert_eq!(got, want);
}

#[test]
fn ipc_filter_row_index_with_slice() {
    let _lock = lock();
    let dir = TestDir::new();
    let path = dir.path("0.ipc");
    write_ipc(&frame(), &path, &["a"]);
    zero_record_batches(&path, |i| i == 3);

    // The slice keeps rows 15 to 34, of which the filter keeps those in record batch 3.
    let got = collect(
        scan_ipc(&[&path], Default::default())
            .with_row_index("idx", None)
            .slice((15i64, 20usize))
            .filter(col("idx").gt_eq(lit(31)).and(col("idx").lt_eq(lit(33)))),
    )
    .unwrap();
    let want = frame()
        .with_row_index("idx".into(), None)
        .unwrap()
        .slice((31i64, 3usize));
    assert_eq!(got, want);
}

#[test]
fn ipc_filter_unsigned_cast_column_skips() {
    let _lock = lock();
    let dir = TestDir::new();
    let paths = [dir.path("0.ipc"), dir.path("1.ipc")];
    write_ipc(&frame(), &paths[0], &["a"]);
    // The second file stores `a` as UInt32, which the scan casts to the Int64 of the first.
    let mut unsigned = frame();
    unsigned
        .apply("a", |a| a.cast(&DataType::UInt32).unwrap())
        .unwrap();
    write_ipc(&unsigned, &paths[1], &["a"]);
    zero_record_batches(&paths[1], |i| i == 1);

    let args = UnifiedScanArgs {
        cast_columns_policy: CastColumnsPolicy {
            integer_upcast: true,
            ..CastColumnsPolicy::ERROR_ON_MISMATCH
        },
        ..Default::default()
    };
    let got = collect(scan_ipc(&[&paths[0], &paths[1]], args).filter(a_between(12, 17))).unwrap();

    let mut want = frame().slice((12i64, 6usize));
    want.vstack_mut(&frame().slice((12i64, 6usize))).unwrap();
    assert_eq!(got, want);
}

#[cfg(feature = "dtype-datetime")]
#[test]
fn ipc_filter_statistics_cast_error_reads_batch() {
    let _lock = lock();
    let dir = TestDir::new();
    let paths = [dir.path("0.ipc"), dir.path("1.ipc")];
    // 40 timestamps of 0 to 38 and then `last`, in `unit`.
    let file = |unit: TimeUnit, last: i64| {
        let mut values: Vec<i64> = (0..40).collect();
        values[39] = last;
        let t = Series::new("t".into(), values)
            .cast(&DataType::Datetime(unit, None))
            .unwrap();
        DataFrame::new_infer_height(vec![t.into()]).unwrap()
    };
    write_ipc(&file(TimeUnit::Nanoseconds, 39), &paths[0], &["t"]);
    // The last value of the second file does not fit nanoseconds, so the scan cannot cast the
    // maximum of its record batch 3.
    write_ipc(
        &file(TimeUnit::Milliseconds, i64::MAX / 1000),
        &paths[1],
        &["t"],
    );

    let args = UnifiedScanArgs {
        cast_columns_policy: CastColumnsPolicy {
            datetime_milliseconds_upcast: true,
            ..CastColumnsPolicy::ERROR_ON_MISMATCH
        },
        ..Default::default()
    };
    // The slice ends in record batch 0 of the second file, so its record batch 3 is not read.
    let lf = scan_ipc(&[&paths[0], &paths[1]], args).slice((0i64, 45usize));
    assert_eq!(collect(lf.clone()).unwrap().height(), 45);
    let got = collect(lf.filter(col("t").is_not_null())).unwrap();
    assert_eq!(got.height(), 45);
}

/// Collects `lf` with local files read through the byte source of cloud files. It fetches
/// record batches that are close together in one request.
fn collect_as_cloud(lf: LazyFrame) -> PolarsResult<DataFrame> {
    // SAFETY: The lock that every test holds keeps the others from running meanwhile.
    unsafe { std::env::set_var("POLARS_FORCE_ASYNC", "1") };
    polars_config::config().reload_env_var("POLARS_FORCE_ASYNC");
    let out = collect(lf);
    unsafe { std::env::remove_var("POLARS_FORCE_ASYNC") };
    polars_config::config().reload_env_var("POLARS_FORCE_ASYNC");
    out
}

#[test]
fn ipc_filter_cloud_byte_source_skips() {
    let _lock = lock();
    let dir = TestDir::new();
    let path = dir.path("0.ipc");
    write_ipc(&frame(), &path, &["a"]);
    zero_record_batches(&path, |i| i == 0 || i == 3);

    // One record batch read.
    let lf = scan_ipc(&[&path], Default::default()).filter(col("a").lt(lit(5i64)));
    assert_eq!(collect_as_cloud(lf).unwrap(), frame().slice((0i64, 5usize)));

    // Two record batches read, with the skipped ones between them.
    let filter = col("a").lt(lit(5i64)).or(col("a").gt_eq(lit(35i64)));
    let got = collect_as_cloud(scan_ipc(&[&path], Default::default()).filter(filter)).unwrap();
    let mut want = frame().slice((0i64, 5usize));
    want.vstack_mut(&frame().slice((35i64, 5usize))).unwrap();
    assert_eq!(got, want);

    // Record batches 1 and 2 cannot be read, so the reads above skipped them.
    assert!(collect_as_cloud(scan_ipc(&[&path], Default::default())).is_err());
}

#[test]
fn ipc_filter_footer_statistics_off_reads_all() {
    let _lock = lock();
    let dir = TestDir::new();
    let path = dir.path("0.ipc");
    write_ipc(&frame(), &path, &["a"]);
    let scan = |use_footer_statistics: bool| {
        let sources = ScanSources::Paths(vec![PlRefPath::new(path.to_str().unwrap())].into());
        let options = IpcScanOptions {
            use_footer_statistics,
            ..Default::default()
        };
        LazyFrame::scan_ipc_sources(sources, options, Default::default())
            .unwrap()
            .filter(a_between(12, 17))
    };
    assert_eq!(
        collect(scan(false)).unwrap(),
        frame().slice((12i64, 6usize))
    );

    // Only record batch 1 can be read. With the statistics off, the scan reads the others too.
    zero_record_batches(&path, |i| i == 1);
    assert_eq!(collect(scan(true)).unwrap(), frame().slice((12i64, 6usize)));
    assert!(collect(scan(false)).is_err());
}

#[test]
fn ipc_sink_stale_sorted_flag_statistics_from_values() {
    let _lock = lock();
    // `a` is 39 down to 0, wrongly flagged as ascending.
    let mut a = Series::new("a".into(), (0..40i64).rev().collect::<Vec<_>>());
    a.set_sorted_flag(IsSorted::Ascending);
    let statistics = PlIpcBatchStatistics::from_column(&a.slice((0i64, 10usize)).into()).unwrap();
    assert_eq!(statistics.min, Some(PlIpcValue::Int(30)));
    assert_eq!(statistics.max, Some(PlIpcValue::Int(39)));
}

#[test]
fn ipc_filter_empty_file_other_dtype() {
    let _lock = lock();
    let dir = TestDir::new();
    let paths = [dir.path("0.ipc"), dir.path("1.ipc"), dir.path("2.ipc")];
    write_ipc(&frame(), &paths[0], &["a"]);
    // No rows, and `c` is an Int32 where the first file has an Int64. Reading a file without
    // rows does not check its casts, also with a filter.
    let mut empty = DataFrame::empty_with_schema(&Schema::from_iter([
        Field::new("a".into(), DataType::Int64),
        Field::new("b".into(), DataType::String),
        Field::new("c".into(), DataType::Int32),
    ]));
    // One empty record batch without Polars metadata, as a plain writer writes it.
    IpcWriter::new(File::create(&paths[1]).unwrap())
        .finish(&mut empty)
        .unwrap();
    // One empty record batch, with row counts, as a writer of footer statistics writes it.
    let metadata = PlIpcMetadata {
        record_batch_cum_len: vec![0],
        column_statistics: Vec::new(),
    };
    write_batches(&[empty], &paths[2], Some(&metadata));

    let sources = |paths: &[&PathBuf]| {
        ScanSources::Paths(
            paths
                .iter()
                .map(|path| PlRefPath::new(path.to_str().unwrap()))
                .collect::<Vec<_>>()
                .into(),
        )
    };
    let want = frame().slice((12i64, 6usize));
    // Without footer statistics, the scan reads the files as without a filter.
    let lf = LazyFrame::scan_ipc_sources(
        sources(&[&paths[0], &paths[1], &paths[2]]),
        IpcScanOptions::default(),
        Default::default(),
    )
    .unwrap();
    assert_eq!(collect(lf.clone()).unwrap(), frame());
    assert_eq!(collect(lf.filter(a_between(12, 17))).unwrap(), want);
    // With footer statistics, the scan skips the file, whose row counts say it has no rows.
    let lf = scan_ipc(&[&paths[0], &paths[2]], Default::default());
    assert_eq!(collect(lf.filter(a_between(12, 17))).unwrap(), want);
}
