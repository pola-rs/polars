//! Checks shared by the ewm states' `combine` tests: partitioned runs against a sequential one.

use std::fmt::Debug;
use std::ops::{AddAssign, DivAssign, MulAssign};

use num_traits::{AsPrimitive, Float};
use polars_arrow::array::PrimitiveArray;
use polars_arrow::types::NativeType;
use polars_utils::float16::pf16;
use rand::prelude::*;

use super::{EWMOptions, EwmMergeable, EwmStateUpdate};

pub(crate) trait TestFloat:
    NativeType + Float + AddAssign + DivAssign + MulAssign + AsPrimitive<f64> + Debug
{
}
impl TestFloat for pf16 {}
impl TestFloat for f32 {}
impl TestFloat for f64 {}

pub(crate) fn epsilon<T: TestFloat>() -> f64 {
    T::epsilon().as_()
}

pub(crate) fn min_normal<T: TestFloat>() -> f64 {
    T::min_positive_value().as_()
}

pub(crate) fn max_value<T: TestFloat>() -> f64 {
    T::max_value().as_()
}

pub(crate) fn to_f64<T: TestFloat>(xs: &[Option<T>]) -> Vec<Option<f64>> {
    xs.iter().map(|x| x.map(|x| x.as_())).collect()
}

pub(crate) fn from_f64<T: TestFloat>(xs: &[Option<f64>]) -> Vec<Option<T>>
where
    f64: AsPrimitive<T>,
{
    xs.iter().map(|x| x.map(|x| x.as_())).collect()
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Options {
    pub alpha: f64,
    pub adjust: bool,
    pub bias: bool,
    pub min_samples: usize,
    pub ignore_nulls: bool,
}

impl Options {
    pub(crate) fn ewm(&self) -> EWMOptions {
        EWMOptions {
            alpha: self.alpha,
            adjust: self.adjust,
            bias: self.bias,
            min_samples: self.min_samples,
            ignore_nulls: self.ignore_nulls,
        }
    }

    pub(crate) fn new(alpha: f64, adjust: bool, bias: bool, ignore_nulls: bool) -> Self {
        Self {
            alpha,
            adjust,
            bias,
            min_samples: 1,
            ignore_nulls,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Stat {
    Sum,
    Mean,
    Var,
}

pub(crate) trait Kernel: Clone + Debug {
    type T: TestFloat;
    const STAT: Stat;

    fn new(options: &Options) -> Self;
    fn run(&mut self, xs: &[Option<Self::T>]) -> Vec<Option<Self::T>>;
    fn merge(&mut self, other: &Self);

    /// Advances a partition's summary over its rows.
    fn summarize(&mut self, xs: &[Option<Self::T>]) {
        self.run(xs);
    }

    /// The outputs of rows resumed from this state.
    fn resume(&self, xs: &[Option<Self::T>]) -> Vec<Option<Self::T>> {
        self.clone().run(xs)
    }

    /// The factor between a sequential run's error bound and that of its outputs, row by row.
    fn bound_scale(_options: &Options, xs: &[Option<Self::T>]) -> Vec<f64> {
        vec![1.0; xs.len()]
    }
}

/// [`Kernel::summarize`] through [`EwmMergeable::advance`].
pub(crate) fn advance<S: EwmMergeable, T: TestFloat>(state: &mut S, xs: &[Option<T>]) {
    state.advance(&PrimitiveArray::from_iter(xs.iter().copied()));
}

/// [`Kernel::resume`] through [`EwmMergeable::into_plain`].
pub(crate) fn resume_plain<S: EwmMergeable, T: TestFloat>(
    state: &S,
    xs: &[Option<T>],
) -> Vec<Option<T>> {
    let out = state
        .clone()
        .into_plain()
        .ewm_state_update(&PrimitiveArray::from_iter(xs.iter().copied()));
    let out: &PrimitiveArray<T> = out.as_any().downcast_ref().unwrap();
    out.iter().map(|x| x.copied()).collect()
}

pub(crate) fn bits<T: TestFloat>(xs: &[Option<T>]) -> Vec<Option<u64>> {
    xs.iter()
        .map(|x| x.map(|x| AsPrimitive::<f64>::as_(x).to_bits()))
        .collect()
}

pub(crate) fn split<'a, X>(xs: &'a [X], cuts: &[usize]) -> Vec<&'a [X]> {
    let mut parts = Vec::with_capacity(cuts.len() + 1);
    let mut start = 0;
    for &cut in cuts {
        parts.push(&xs[start..cut]);
        start = cut;
    }
    parts.push(&xs[start..]);
    parts
}

pub(crate) fn sequential<K: Kernel>(options: &Options, xs: &[Option<K::T>]) -> Vec<Option<K::T>> {
    K::new(options).run(xs)
}

/// Runs each part from the `combine` of the earlier parts run from empty, and returns the outputs
/// and the `combine` of all parts.
pub(crate) fn distributed<K: Kernel>(
    options: &Options,
    parts: &[&[Option<K::T>]],
) -> (Vec<Option<K::T>>, K) {
    let mut incoming = K::new(options);
    let mut out = Vec::new();
    for part in parts {
        out.extend(incoming.resume(part));
        let mut summary = K::new(options);
        summary.summarize(part);
        incoming.merge(&summary);
    }
    (out, incoming)
}

/// The sequential and the partitioned outputs of `parts`, as `f64`.
pub(crate) fn run_parts<K: Kernel>(
    options: &Options,
    parts: &[Vec<Option<f64>>],
) -> (Vec<Option<f64>>, Vec<Option<f64>>)
where
    f64: AsPrimitive<K::T>,
{
    let parts: Vec<Vec<Option<K::T>>> = parts.iter().map(|p| from_f64(p)).collect();
    let refs: Vec<&[Option<K::T>]> = parts.iter().map(Vec::as_slice).collect();
    let seq = sequential::<K>(options, &parts.concat());
    (to_f64(&seq), to_f64(&distributed::<K>(options, &refs).0))
}

pub(crate) fn repeat(x: Option<f64>, n: usize) -> Vec<Option<f64>> {
    vec![x; n]
}

/// Asserts a nonzero `got` with `want`'s sign, within `tolerance` eps of `T` relative to `want`.
pub(crate) fn assert_relative<T: TestFloat>(
    context: &dyn Debug,
    got: f64,
    want: f64,
    tolerance: f64,
) {
    let error = (got - want).abs() / want.abs() / epsilon::<T>();
    assert!(
        got != 0.0 && (got > 0.0) == (want > 0.0) && error <= tolerance,
        "{context:?}: {got:e} vs {want:e}, {error} eps"
    );
}

/// The `combine` of all parts run from empty, folded right to left.
pub(crate) fn fold_right<K: Kernel>(options: &Options, parts: &[&[Option<K::T>]]) -> K {
    let mut acc = K::new(options);
    for part in parts.iter().rev() {
        let mut state = K::new(options);
        state.summarize(part);
        state.merge(&acc);
        acc = state;
    }
    acc
}

/// The forward error bound of the row kernel, row by row: each value adds `eps` times the larger
/// of the state and the value, and the bound decays with the state.
pub(crate) fn error_bound<T: TestFloat>(
    stat: Stat,
    options: &Options,
    alpha: T,
    xs: &[Option<T>],
) -> Vec<f64> {
    let a: f64 = alpha.as_();
    let r: f64 = (T::one() - alpha).as_();
    let eps = epsilon::<T>();
    let floor = eps * min_normal::<T>();
    let mut out = Vec::with_capacity(xs.len());
    let (mut s, mut e, mut w, mut seen) = (0.0f64, 0.0f64, 0.0f64, false);
    let power = if stat == Stat::Var { 2 } else { 1 };
    let new_weight = if options.adjust { 1.0 } else { a };
    for x in xs {
        let x: Option<f64> = x.map(|x| x.as_());
        if stat == Stat::Sum {
            if seen && (x.is_some() || !options.ignore_nulls) {
                s *= r;
                e *= r;
            }
            if let Some(x) = x {
                s += x.abs();
                seen = true;
                e += eps * s;
            }
            out.push(e.max(floor));
            continue;
        }
        let Some(x) = x else {
            if seen && !options.ignore_nulls {
                w *= r;
            }
            out.push(floor);
            continue;
        };
        let v = x.abs().powi(power);
        if !seen {
            seen = true;
            w = 1.0;
            s = v;
            e = eps * v;
        } else {
            w *= r;
            let nw = w + new_weight;
            let keep = w / nw;
            e = e * keep + eps * s.max(v);
            s = s * keep + v * (new_weight / nw);
            w = if options.adjust { nw } else { 1.0 };
        }
        out.push(e.max(floor));
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Class {
    Null,
    Nan,
    PosInf,
    NegInf,
    Finite,
}

pub(crate) fn class<T: TestFloat>(x: Option<T>) -> Class {
    match x {
        None => Class::Null,
        Some(x) if x.is_nan() => Class::Nan,
        Some(x) if x == T::infinity() => Class::PosInf,
        Some(x) if x == T::neg_infinity() => Class::NegInf,
        Some(_) => Class::Finite,
    }
}

/// Asserts equal null positions, and that finite rows differ by at most `64 * bound`; other rows
/// must have the same class unless `skip_non_finite`.
pub(crate) fn assert_rows_close<T: TestFloat>(
    context: &dyn Debug,
    got: &[Option<T>],
    want: &[Option<T>],
    bound: &[f64],
    skip_non_finite: bool,
) {
    assert_eq!(got.len(), want.len(), "{context:?}");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        match (g, w) {
            (None, None) => {},
            (Some(g), Some(w)) => {
                let (g, w): (f64, f64) = (g.as_(), w.as_());
                if g.is_finite() && w.is_finite() {
                    let tolerance = 64.0 * bound[i];
                    assert!(
                        (g - w).abs() <= tolerance,
                        "{context:?}: row {i}: {g:e} vs {w:e}, tolerance {tolerance:e}"
                    );
                } else if !skip_non_finite {
                    assert_eq!(
                        class(Some(g)),
                        class(Some(w)),
                        "{context:?}: row {i}: {g} vs {w}"
                    );
                }
            },
            _ => panic!("{context:?}: row {i}: {g:?} vs {w:?}"),
        }
    }
}

/// Every partition of `0..n` into up to three parts, empty parts included.
pub(crate) fn all_splits(n: usize) -> Vec<Vec<usize>> {
    let mut out = vec![vec![]];
    for i in 0..=n {
        out.push(vec![i]);
        for j in i..=n {
            out.push(vec![i, j]);
        }
    }
    out
}

/// Every option combination on a fixed input with nulls, every split into up to three parts, and
/// a few more rows after the `combine` of all parts folded either way.
pub(crate) fn split_test<K: Kernel>(adjusts: &[bool], biases: &[bool])
where
    f64: AsPrimitive<K::T>,
{
    let xs: Vec<Option<K::T>> = from_f64(&[
        None,
        Some(5.0),
        None,
        Some(7.0),
        Some(0.1),
        None,
        None,
        Some(-2.0),
        Some(1.0),
        Some(3.0),
    ]);
    let probe: Vec<Option<K::T>> = from_f64(&[Some(4.0), None, Some(-1.0)]);
    let all: Vec<_> = xs.iter().chain(&probe).copied().collect();
    for alpha in [0.3, 0.5, 1.0] {
        for &adjust in adjusts {
            for &bias in biases {
                for ignore_nulls in [false, true] {
                    for min_samples in [1, 3] {
                        let options = Options {
                            alpha,
                            adjust,
                            bias,
                            min_samples,
                            ignore_nulls,
                        };
                        let seq = sequential::<K>(&options, &all);
                        let mut bound = error_bound(K::STAT, &options, alpha.as_(), &all);
                        for (b, s) in bound.iter_mut().zip(K::bound_scale(&options, &all)) {
                            *b *= s;
                        }
                        for cuts in all_splits(xs.len()) {
                            let parts = split(&xs, &cuts);
                            let context = (&options, &cuts);
                            let (out, left) = distributed::<K>(&options, &parts);
                            let right = fold_right::<K>(&options, &parts);
                            assert_rows_close(&context, &out, &seq[..xs.len()], &bound, false);
                            for state in [left, right] {
                                let tail = state.resume(&probe);
                                let tail_bound = &bound[xs.len()..];
                                assert_rows_close(
                                    &context,
                                    &tail,
                                    &seq[xs.len()..],
                                    tail_bound,
                                    false,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Resuming through the plain state gives the bits resuming the mergeable one gives, and a summary
/// advanced without output is the one a run leaves.
pub(crate) fn mergeable_api_test<K: Kernel>(adjusts: &[bool], biases: &[bool])
where
    f64: AsPrimitive<K::T>,
{
    let xs: Vec<Option<K::T>> = from_f64(&[
        None,
        Some(5.0),
        None,
        Some(7.0),
        Some(0.1),
        None,
        None,
        Some(-2.0),
        Some(1.0),
        Some(3.0),
    ]);
    let probe: Vec<Option<K::T>> = from_f64(&[Some(4.0), None, None, Some(-1.0)]);
    for alpha in [0.3, 1.0] {
        for &adjust in adjusts {
            for &bias in biases {
                for ignore_nulls in [false, true] {
                    let options = Options::new(alpha, adjust, bias, ignore_nulls);
                    for cuts in all_splits(xs.len()) {
                        let context = (&options, &cuts);
                        let mut incoming = K::new(&options);
                        let mut through_run = K::new(&options);
                        for part in split(&xs, &cuts) {
                            assert_eq!(
                                bits(&incoming.resume(part)),
                                bits(&incoming.clone().run(part)),
                                "{context:?}"
                            );
                            let mut summary = K::new(&options);
                            summary.summarize(part);
                            let mut run = K::new(&options);
                            run.run(part);
                            assert_eq!(
                                bits(&summary.resume(&probe)),
                                bits(&run.resume(&probe)),
                                "{context:?}"
                            );
                            incoming.merge(&summary);
                            through_run.merge(&run);
                        }
                        assert_eq!(
                            bits(&incoming.resume(&probe)),
                            bits(&through_run.resume(&probe)),
                            "{context:?}"
                        );
                    }
                }
            }
        }
    }
}

pub(crate) const SUITES: [&str; 6] = [
    "ordinary", "dynrange", "bigsmall", "nullruns", "bigzero", "bignull",
];

fn is_long(suite: &str) -> bool {
    matches!(suite, "nullruns" | "bigzero" | "bignull")
}

pub(crate) fn seed(parts: &[&str]) -> u64 {
    parts
        .iter()
        .flat_map(|p| p.bytes())
        .fold(0xcbf29ce484222325, |h, b| {
            (h ^ b as u64).wrapping_mul(0x100000001b3)
        })
}

fn choose<X: Copy>(rng: &mut SmallRng, xs: &[X]) -> X {
    xs[rng.random_range(0..xs.len())]
}

pub(crate) fn random_cuts(rng: &mut SmallRng, n: usize) -> Vec<usize> {
    let count = (n - 1).min(rng.random_range(1..=5));
    let mut cuts = Vec::with_capacity(count);
    while cuts.len() < count {
        let c = rng.random_range(1..n);
        if !cuts.contains(&c) {
            cuts.push(c);
        }
    }
    cuts.sort_unstable();
    cuts
}

/// The rows needed for a weight of one to decay to zero in `T`.
pub(crate) fn underflow_rows<T: TestFloat>(alpha: f64) -> f64 {
    if alpha < 1.0 {
        (min_normal::<T>() * epsilon::<T>()).ln() / (1.0 - alpha).ln()
    } else {
        4.0
    }
}

/// One case of a random suite: its `alpha` and rows.
pub(crate) fn suite_case<T: TestFloat>(rng: &mut SmallRng, suite: &str) -> (f64, Vec<Option<T>>)
where
    f64: AsPrimitive<T>,
{
    let alphas: &[f64] = if is_long(suite) {
        &[0.9, 0.5, 0.25, 0.1, 0.03]
    } else {
        &[1.0, 0.9, 0.5, 0.25, 0.1, 0.01]
    };
    let alpha: f64 = AsPrimitive::<f64>::as_(AsPrimitive::<T>::as_(choose(rng, alphas)));
    let max = max_value::<T>();
    let half = epsilon::<T>() > 1e-4;
    let n = rng.random_range(2..=60);
    let p_null = choose(rng, &[0.0, 0.1, 0.4]);
    let mut xs: Vec<Option<T>> = (0..n)
        .map(|_| {
            if rng.random::<f64>() < p_null {
                return None;
            }
            let sign = choose(rng, &[-1.0, 1.0]);
            let v = match suite {
                "ordinary" | "nullruns" => rng.random_range(-100.0..100.0),
                "dynrange" => {
                    let range = if half { -3.0..4.0 } else { -6.0..6.0 };
                    sign * 10f64.powf(rng.random_range(range))
                },
                "bigsmall" => {
                    if rng.random::<f64>() < 0.05 {
                        max.sqrt() * 1e-3
                    } else {
                        rng.random_range(0.5..2.0)
                    }
                },
                _ => {
                    if rng.random::<f64>() < 0.1 {
                        sign * max.sqrt() * 1e-2 * rng.random_range(0.1..1.0)
                    } else {
                        0.0
                    }
                },
            };
            Some(v.as_())
        })
        .collect();
    if is_long(suite) {
        let at = rng.random_range(1..n);
        let len = (underflow_rows::<T>(alpha) * rng.random_range(0.2..2.5)) as usize;
        let fill: &[Option<f64>] = match suite {
            "nullruns" => &[None, None, Some(0.0)],
            "bigzero" => &[Some(0.0)],
            _ => &[None],
        };
        let fill = choose(rng, fill).map(|v| v.as_());
        xs.splice(at..at, std::iter::repeat_n(fill, len));
    }
    (alpha, xs)
}

/// The six random suites, each case under two random partitionings, against a sequential run and
/// against each other.
pub(crate) fn stress_test<K: Kernel>(adjusts: &[bool], biases: &[bool])
where
    f64: AsPrimitive<K::T>,
{
    let skip_non_finite = K::STAT == Stat::Var;
    let eps = epsilon::<K::T>();
    for suite in SUITES {
        let mut rng = SmallRng::seed_from_u64(seed(&[suite, &format!("{:?}{eps}", K::STAT)]));
        let cases = if is_long(suite) && eps < 1e-10 {
            40
        } else {
            120
        };
        for case in 0..cases {
            let (alpha, xs) = suite_case::<K::T>(&mut rng, suite);
            let cuts = [
                random_cuts(&mut rng, xs.len()),
                random_cuts(&mut rng, xs.len()),
            ];
            let ignore_nulls = rng.random::<f64>() < 0.3;
            let bias = choose(&mut rng, biases);
            for &adjust in adjusts {
                let options = Options::new(alpha, adjust, bias, ignore_nulls);
                let context = (suite, case, &options, &cuts);
                let seq = sequential::<K>(&options, &xs);
                let mut bound = error_bound(K::STAT, &options, alpha.as_(), &xs);
                for (b, s) in bound.iter_mut().zip(K::bound_scale(&options, &xs)) {
                    *b *= s;
                }
                let first = distributed::<K>(&options, &split(&xs, &cuts[0])).0;
                let second = distributed::<K>(&options, &split(&xs, &cuts[1])).0;
                assert_rows_close(&context, &first, &seq, &bound, skip_non_finite);
                assert_rows_close(&context, &first, &second, &bound, skip_non_finite);
            }
        }
    }
}

/// With NaN and infinite inputs, and `alpha` zero among the options, every row has the class it
/// has sequentially.
pub(crate) fn non_finite_test<K: Kernel>(adjusts: &[bool], biases: &[bool])
where
    f64: AsPrimitive<K::T>,
{
    let mut rng = SmallRng::seed_from_u64(seed(&[
        "non-finite",
        &format!("{:?}{}", K::STAT, epsilon::<K::T>()),
    ]));
    for case in 0..1500 {
        let n = rng.random_range(2..=20);
        let mut xs: Vec<Option<K::T>> = (0..n)
            .map(|_| {
                if rng.random::<f64>() < 0.15 {
                    None
                } else if rng.random::<f64>() < 0.1 {
                    Some(choose(&mut rng, &[f64::INFINITY, f64::NEG_INFINITY, f64::NAN]).as_())
                } else {
                    Some(rng.random_range(-100.0..100.0).as_())
                }
            })
            .collect();
        if rng.random::<f64>() < 0.25 {
            let at = rng.random_range(1..n);
            let len = rng.random_range(20..=200);
            xs.splice(at..at, std::iter::repeat_n(None, len));
        }
        let cuts = random_cuts(&mut rng, xs.len());
        let alpha = choose(&mut rng, &[1.0, 0.9, 0.5, 0.25, 0.1, 0.0, 0.0]);
        let ignore_nulls = rng.random::<f64>() < 0.3;
        let bias = choose(&mut rng, biases);
        for &adjust in adjusts {
            let options = Options::new(alpha, adjust, bias, ignore_nulls);
            let seq = sequential::<K>(&options, &xs);
            let (out, _) = distributed::<K>(&options, &split(&xs, &cuts));
            let classes = |xs: &[Option<K::T>]| xs.iter().map(|&x| class(x)).collect::<Vec<_>>();
            assert_eq!(
                classes(&out),
                classes(&seq),
                "{case} {options:?} {cuts:?} {xs:?}"
            );
        }
    }
}

/// States merged and resumed after serialization round trips, on either side of every `combine`,
/// give the bits they give without.
#[cfg(feature = "serde")]
pub(crate) fn serde_test<K>(adjusts: &[bool], biases: &[bool])
where
    K: Kernel + serde::Serialize + serde::de::DeserializeOwned,
    f64: AsPrimitive<K::T>,
{
    use polars_utils::pl_serialize::{deserialize_from_reader, serialize_to_bytes};

    let round_trip = |state: &K| -> K {
        let bytes = serialize_to_bytes::<_, false>(state).unwrap();
        deserialize_from_reader::<_, _, false>(bytes.as_slice()).unwrap()
    };

    let xs: Vec<Option<K::T>> = from_f64(&[
        Some(3.0),
        None,
        Some(-1.5),
        Some(2.0),
        None,
        None,
        Some(0.25),
        Some(8.0),
        None,
        Some(1.0),
        None,
    ]);
    let probe: Vec<Option<K::T>> = from_f64(&[Some(4.0), None, Some(-1.0)]);
    for &adjust in adjusts {
        for &bias in biases {
            for ignore_nulls in [false, true] {
                let options = Options::new(0.3, adjust, bias, ignore_nulls);
                let mut direct = K::new(&options);
                let mut through = K::new(&options);
                for part in split(&xs, &[3, 6]) {
                    assert_eq!(
                        bits(&through.resume(part)),
                        bits(&direct.resume(part)),
                        "{options:?}"
                    );
                    let mut summary = K::new(&options);
                    summary.summarize(part);
                    direct.merge(&summary);
                    through = round_trip(&through);
                    through.merge(&round_trip(&summary));
                }
                assert_eq!(
                    bits(&through.resume(&probe)),
                    bits(&direct.resume(&probe)),
                    "{options:?}"
                );
            }
        }
    }
}

/// A positive number as an `f64` mantissa in `[1, 2)` and a separate binary exponent, for exact
/// references far below the subnormal range.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scaled {
    m: f64,
    e: i64,
}

impl Scaled {
    pub(crate) fn new(v: f64) -> Self {
        Self { m: v, e: 0 }.normalized()
    }

    fn normalized(mut self) -> Self {
        if self.m == 0.0 || !self.m.is_finite() {
            return Self { m: self.m, e: 0 };
        }
        if self.m < f64::MIN_POSITIVE {
            self.m *= 2f64.powi(64);
            self.e -= 64;
        }
        let exp = ((self.m.to_bits() >> 52) & 0x7ff) as i64 - 1023;
        Self {
            m: self.m * 2f64.powi(-exp as i32),
            e: self.e + exp,
        }
    }

    pub(crate) fn mul(self, other: Self) -> Self {
        Self {
            m: self.m * other.m,
            e: self.e + other.e,
        }
        .normalized()
    }

    pub(crate) fn div(self, other: Self) -> Self {
        Self {
            m: self.m / other.m,
            e: self.e - other.e,
        }
        .normalized()
    }

    pub(crate) fn add(self, other: Self) -> Self {
        if self.m == 0.0 {
            return other;
        }
        if other.m == 0.0 {
            return self;
        }
        let (a, b) = if self.e >= other.e {
            (self, other)
        } else {
            (other, self)
        };
        let shift = a.e - b.e;
        if shift > 1100 {
            return a;
        }
        Self {
            m: a.m + b.m * 2f64.powi(-(shift as i32)),
            e: a.e,
        }
        .normalized()
    }

    pub(crate) fn powi(self, mut n: u64) -> Self {
        let mut out = Self::new(1.0);
        let mut base = self;
        while n > 0 {
            if n & 1 == 1 {
                out = out.mul(base);
            }
            base = base.mul(base);
            n >>= 1;
        }
        out
    }

    pub(crate) fn to_f64(self) -> f64 {
        if self.m == 0.0 || self.e < -1200 {
            0.0
        } else if self.e > 1023 {
            f64::INFINITY
        } else if self.e >= -1022 {
            self.m * 2f64.powi(self.e as i32)
        } else {
            self.m * 2f64.powi(-1022) * 2f64.powi((self.e + 1022) as i32)
        }
    }
}

/// The share of the first value in the weights of a sequential run, at every non-null row.
pub(crate) fn first_share(
    xs: &[Option<f64>],
    alpha: f64,
    r: f64,
    adjust: bool,
    ignore_nulls: bool,
) -> Vec<Option<Scaled>> {
    let r = Scaled::new(r);
    let a = Scaled::new(alpha);
    let mut out = Vec::with_capacity(xs.len());
    // The decaying row of each non-null value, counted from the first row.
    let mut value_rows: Vec<u64> = Vec::new();
    let mut rows = 0u64;
    let mut share = Scaled::new(1.0);
    for x in xs {
        if x.is_some() || !ignore_nulls {
            rows += 1;
        }
        if x.is_none() {
            out.push(None);
            continue;
        }
        if adjust {
            value_rows.push(rows);
            let total = value_rows
                .iter()
                .fold(Scaled::new(0.0), |acc, &k| acc.add(r.powi(rows - k)));
            share = r.powi(rows - value_rows[0]).div(total);
        } else if let Some(&last) = value_rows.last() {
            let kept = r.powi(rows - last);
            share = share.mul(kept.div(kept.add(a)));
            value_rows.push(rows);
        } else {
            value_rows.push(rows);
        }
        out.push(Some(share));
    }
    out
}

/// One value near the top of `T`'s range followed by zeros and null runs as long as the weights'
/// underflow, partitioned mostly inside the null runs, with the big value alone in the first part.
pub(crate) fn big_then_zeros_case<T: TestFloat>(
    rng: &mut SmallRng,
    big: f64,
) -> (f64, bool, Vec<Option<T>>, Vec<usize>)
where
    f64: AsPrimitive<T>,
{
    let alpha: f64 =
        AsPrimitive::<f64>::as_(AsPrimitive::<T>::as_(choose(rng, &[0.9, 0.5, 0.25, 0.1])));
    let under = underflow_rows::<T>(alpha);
    let sign = choose(rng, &[-1.0, 1.0]);
    let mut xs: Vec<Option<T>> = vec![Some((sign * big * rng.random_range(0.5..1.0)).as_())];
    let mut boundaries = Vec::new();
    let zero: Option<T> = Some(0.0.as_());
    for _ in 0..rng.random_range(1..=4) {
        xs.extend(std::iter::repeat_n(zero, rng.random_range(1..=3)));
        boundaries.push(xs.len());
        let len = match rng.random_range(0..3) {
            0 => rng.random_range(1..=5),
            1 => (under * rng.random_range(0.1..1.3)) as usize,
            _ => (under * rng.random_range(0.5..1.3)) as usize,
        };
        xs.extend(std::iter::repeat_n(None, len));
        boundaries.push(xs.len());
    }
    xs.extend(std::iter::repeat_n(zero, rng.random_range(1..=3)));
    let mut cuts = vec![1];
    for b in boundaries {
        for c in [b - 1, b, b + 1] {
            if rng.random::<f64>() < 0.15 {
                cuts.push(c);
            }
        }
    }
    for _ in 0..rng.random_range(0..=3) {
        cuts.push(rng.random_range(1..xs.len()));
    }
    cuts.retain(|&c| 0 < c && c < xs.len());
    cuts.sort_unstable();
    cuts.dedup();
    let ignore_nulls = rng.random::<f64>() < 0.2;
    (alpha, ignore_nulls, xs, cuts)
}

/// Asserts that a merged statistic is finite, nonzero with the reference's sign where the
/// reference is a normal number of `T`, and within 2,500 eps or 10% of it, whichever is smaller.
pub(crate) fn assert_state_close<T: TestFloat>(context: &dyn Debug, got: T, want: f64) {
    let got: f64 = got.as_();
    let eps = epsilon::<T>();
    let tolerance = (2500.0 * eps).min(0.1);
    assert!(got.is_finite(), "{context:?}: {got} vs {want:e}");
    if want.abs() >= min_normal::<T>() {
        assert!(
            got != 0.0 && (got > 0.0) == (want > 0.0),
            "{context:?}: {got:e} vs {want:e}"
        );
    }
    let error = (got - want).abs() / want.abs().max(min_normal::<T>());
    assert!(
        error <= tolerance,
        "{context:?}: {got:e} vs {want:e}, {} eps",
        error / eps
    );
}
