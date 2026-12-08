"""
Differential fuzz test for predicate pushdown into external scans.

Random frames are written as several files with small row groups, so statistics
pruning engages (constant groups, sorted runs, all-null and all-NaN groups), and
random predicate trees are evaluated two ways per backend: pushed into the scan
(`scan.filter(pred)`) and eagerly on the same data read back without a predicate
(`scan.collect().filter(pred)`). Differing rows, or an error on only one side, is
a finding.

Columns: Int64, Float64, String, Date, Datetime us/ns (naive and UTC). Predicates:
comparisons, `is_in`, `is_null`/`is_not_null` and `& | ~` two levels deep. Backends:
`scan_pyarrow_dataset`, `scan_delta(use_pyarrow=True)` and `scan_lance` (comparisons
and `is_in` only). A backend whose package is missing is skipped.

The default mode is a fast fixed-seed run. For a long run set (use `pytest -s`)::

    POLARS_PUSHDOWN_FUZZ_ITERS=5000   iterations (datasets) per backend
    POLARS_PUSHDOWN_FUZZ_SEED=1       first seed
    POLARS_PUSHDOWN_FUZZ_PREDS=30     predicates per dataset

Each distinct failure class is printed once, shrunk, with a repro and a count.
"""

from __future__ import annotations

import math
import os
import random
import shutil
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Iterator

ITERS = int(os.environ.get("POLARS_PUSHDOWN_FUZZ_ITERS", "0"))
LONG = ITERS > 0
SEED = int(os.environ.get("POLARS_PUSHDOWN_FUZZ_SEED", "1"))
PREDS = int(os.environ.get("POLARS_PUSHDOWN_FUZZ_PREDS", "30"))
FAST_ITERS = 3
NROWS = 8  # rows per row group (one chunk = one row group)
MAX_SHRINK_STEPS = 120

NS: dict[str, Any] = {
    "pl": pl,
    "date": date,
    "datetime": datetime,
    "timedelta": timedelta,
    "timezone": timezone,
    "Decimal": Decimal,
}

I64MAX = 2**63 - 1
IS_FLOAT = ("f64",)


# --------------------------------------------------------------------------- #
# Column specs
# --------------------------------------------------------------------------- #


def _isnan(v: Any) -> bool:
    return isinstance(v, float) and v != v


@dataclass
class Spec:
    """A column type: its value pool and literal code generators."""

    key: str
    kind: str  # int float bool str date dt dec
    dtype: str  # python code of the dtype
    code: str = ""  # python code of the column expression
    bits: int = 0
    signed: bool = True
    unit: str = ""  # dt: ms us ns
    tz: str | None = None
    fmax: float = 0.0
    pool: list[Any] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.code:
            self.code = f'pl.col("{self.key}")'
        k = self.kind
        if k == "int":
            lo = -(2 ** (self.bits - 1)) if self.signed else 0
            hi = 2 ** (self.bits - 1) - 1 if self.signed else 2**self.bits - 1
            self.pool = [lo, hi, 0, 1, 2, hi - 1, lo + 1] + (
                [-1] if self.signed else []
            )
        elif k == "float":
            f = self.fmax
            self.pool = [
                math.nan, math.inf, -math.inf, 0.0, -0.0, 1.0, -1.0, 1.5, 2.0, f, -f
            ]  # fmt: skip
        elif k == "bool":
            self.pool = [True, False]
        elif k == "str":
            self.pool = ["", "a", "b", "ab", "zz", "é"]
        elif k == "date":
            self.pool = [-719162, -1, 0, 1, 10957, 20000, 2932896]
        elif k == "dt":
            div = {"ns": 1, "us": 1000, "ms": 10**6}[self.unit]
            self.pool = sorted(
                {
                    0,
                    1,
                    -1,
                    10**9 // div,
                    -(10**9) // div,
                    946684800 * 10**9 // div,
                    I64MAX // div,
                    -(I64MAX // div),
                    I64MAX // div - 1,
                    I64MAX,
                    -I64MAX,
                }
                if self.unit != "ns"
                else {0, 1, -1, 10**9, 946684800 * 10**9, I64MAX, -I64MAX, I64MAX - 1}
            )
        elif k == "dec":
            self.pool = [0, 1, -1, 150, -150, 99999999, -99999999]

    @property
    def dt(self) -> Any:
        return eval(self.dtype, NS)

    def build(self, name: str, vals: list[Any]) -> pl.Series:
        if self.kind in ("date", "dt"):
            return pl.Series(name, vals, dtype=pl.Int64).cast(self.dt)
        if self.kind == "dec":
            return pl.Series(
                name,
                [None if v is None else Decimal(v).scaleb(-2) for v in vals],
                dtype=self.dt,
            )
        return pl.Series(name, vals, dtype=self.dt)

    # -- python-literal code of a physical value (None if not representable) ---
    def py(self, v: Any) -> str | None:
        k = self.kind
        if v is None:
            return "None"
        if k == "float":
            if _isnan(v):
                return "float('nan')"
            if v in (math.inf, -math.inf):
                return f"float('{'-' if v < 0 else ''}inf')"
            return repr(v)
        if k in ("int", "bool", "str"):
            return repr(v)
        if k == "date":
            return f"(date(1970,1,1)+timedelta(days={v}))"
        if k == "dt":
            us = v * {"ms": 1000, "us": 1}.get(self.unit, 1)
            if self.unit == "ns":
                if v % 1000:
                    return None
                us = v // 1000
            if not -62_135_596_800_000_000 <= us <= 253_402_300_799_000_000:
                return None
            if self.tz not in (None, "UTC"):
                return None
            tzs = ",tzinfo=timezone.utc" if self.tz else ""
            return f"(datetime(1970,1,1{tzs})+timedelta(microseconds={us}))"
        if k == "dec":
            s = f"{abs(v) // 100}.{abs(v) % 100:02d}"
            return f"Decimal('{'-' if v < 0 else ''}{s}')"
        return None

    def typed(self, v: Any) -> str:
        if v is None:
            return f"pl.lit(None, dtype={self.dtype})"
        if self.kind == "date":
            return f"pl.lit({v}, dtype=pl.Int32).cast(pl.Date)"
        if self.kind == "dt":
            return f"pl.lit({v}, dtype=pl.Int64).cast({self.dtype})"
        return f"pl.lit({self.py(v)}, dtype={self.dtype})"

    def series(self, vals: list[Any]) -> str:
        if self.kind in ("date", "dt"):
            return f"pl.Series({vals!r}, dtype=pl.Int64).cast({self.dtype})"
        if self.kind == "dec":
            return f"pl.Series([{', '.join(self.py(v) or '' for v in vals)}], dtype={self.dtype})"
        return f"pl.Series([{', '.join(self.py(v) or '' for v in vals)}], dtype={self.dtype})"

    def literal(self, rng: random.Random, v: Any) -> str:
        forms = [self.typed(v), self.typed(v)]
        p = self.py(v)
        if p is not None:
            forms += [p, p]
            if self.kind == "dt":
                unit = rng.choice(["ms", "us", "ns"])
                tz = f", {self.tz!r}" if self.tz else ""
                forms.append(f'pl.lit({p}, dtype=pl.Datetime("{unit}"{tz}))')
            if self.kind == "int":
                forms.append(f"pl.lit({p}, dtype=pl.Int64)")
        if self.kind == "int" and rng.random() < 0.3:
            forms = [
                rng.choice(
                    [str(2**self.bits), str(-(2**self.bits)), "1.5", "-1", "300", "2.0"]
                )
            ]
        return rng.choice(forms)

    def null_literal(self, rng: random.Random) -> str:
        return rng.choice(["None", "pl.lit(None)", f"pl.lit(None, dtype={self.dtype})"])


def _specs() -> dict[str, Spec]:
    fmax = 1.7976931348623157e308
    out = [
        Spec("i64", "int", "pl.Int64", bits=64),
        Spec("f64", "float", "pl.Float64", fmax=fmax),
        Spec("str", "str", "pl.String"),
        Spec("date", "date", "pl.Date"),
    ]
    for u in ("us", "ns"):
        out.append(Spec(f"dt_{u}", "dt", f'pl.Datetime("{u}")', unit=u))
        out.append(
            Spec(f"dtz_{u}", "dt", f'pl.Datetime("{u}", "UTC")', unit=u, tz="UTC")
        )
    return {s.key: s for s in out}


SPECS = _specs()


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


def _random_value(rng: random.Random, s: Spec) -> Any:
    k = s.kind
    if k == "int":
        lo, hi = min(s.pool), max(s.pool)
        return (
            rng.randint(lo, hi) if rng.random() < 0.5 else rng.randint(-5, 5) % (hi + 1)
        )
    if k == "float":
        return rng.uniform(-3, 3)
    if k == "str":
        return "".join(rng.choice("abz") for _ in range(rng.randint(0, 3)))
    if k == "dec":
        return rng.randint(-1000, 1000)
    if k in ("date", "dt"):
        return rng.randint(-(10**4), 10**4) * (1 if k == "date" else 10**6)
    return rng.choice(s.pool)


def gen_column(rng: random.Random, s: Spec, n: int) -> list[Any]:
    pats = ["rand", "rand", "rand", "const", "const", "sorted", "sorted", "allnull"]
    if s.kind == "float":
        pats += ["const_nan", "const_nan", "const_nan", "allnan", "nan_null"]
    pat = rng.choice(pats)
    non_nan = [v for v in s.pool if not _isnan(v)]

    def pick() -> Any:
        return rng.choice(s.pool) if rng.random() < 0.8 else _random_value(rng, s)

    if pat == "allnull":
        return [None] * n
    if pat == "allnan":
        return [math.nan] * n
    if pat == "nan_null":
        return [rng.choice([math.nan, None]) for _ in range(n)]
    if pat in ("const", "const_nan"):
        v = rng.choice(non_nan)
        vals: list[Any] = [v] * n
        for i in range(n):
            r = rng.random()
            if pat == "const_nan" and r < 0.25:
                vals[i] = math.nan
            elif r < 0.1:
                vals[i] = None
        return vals
    vals = [None if rng.random() < 0.15 else pick() for _ in range(n)]
    if pat == "sorted":
        nn = sorted((v for v in vals if v is not None), key=lambda x: (_isnan(x), x))
        return nn + [None] * (n - len(nn))
    return vals


@dataclass
class Data:
    """Generated values: files of row groups (chunks) of columns."""

    keys: list[str]
    files: list[
        list[dict[str, list[Any]]]
    ]  # file -> chunk (= row group) -> col -> vals

    def copy(self) -> Data:
        return Data(
            list(self.keys), [[dict(c) for c in f] for f in self.files]
        )  # lists are never mutated in place

    @property
    def nrows(self) -> int:
        return len(next(iter(self.files[0][0].values())))


def gen_data(rng: random.Random, keys: list[str]) -> Data:
    nfiles = rng.randint(1, 3)
    files = [
        [
            {k: gen_column(rng, SPECS[k], NROWS) for k in keys}
            for _ in range(rng.randint(1, 3))
        ]
        for _ in range(nfiles)
    ]
    return Data(keys, files)


def file_frames(data: Data) -> list[pl.DataFrame]:
    out = []
    off = 0
    for f in data.files:
        parts = []
        for chunk in f:
            n = len(next(iter(chunk.values())))
            cols = [pl.Series("id", range(off, off + n), dtype=pl.Int64)]
            off += n
            struct_f: list[pl.Series] = []
            for k in data.keys:
                if k == "s_f":
                    struct_f.append(SPECS[k].build("f", chunk[k]))
                elif k == "s_n_g":
                    g = SPECS[k].build("g", chunk[k])
                    struct_f.append(pl.DataFrame([g]).to_struct("n"))
                else:
                    cols.append(SPECS[k].build(k, chunk[k]))
            if struct_f:
                cols.append(pl.DataFrame(struct_f).to_struct("s"))
            parts.append(pl.DataFrame(cols))
        out.append(pl.concat(parts, rechunk=True))
    return out


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #

Builder = Callable[[list[pl.DataFrame], Path, int], dict[str, pl.LazyFrame]]


def _build_pyarrow(
    frames: list[pl.DataFrame], d: Path, nrows: int
) -> dict[str, pl.LazyFrame]:
    import pyarrow.dataset as pads

    paths = []
    for i, df in enumerate(frames):
        p = d / f"f{i}.parquet"
        df.write_parquet(p, row_group_size=nrows, statistics=True)
        paths.append(str(p))
    return {"pyarrow": pl.scan_pyarrow_dataset(pads.dataset(paths))}


def _build_delta(
    frames: list[pl.DataFrame], d: Path, nrows: int
) -> dict[str, pl.LazyFrame]:
    pytest.importorskip("deltalake")
    p = str(d / "delta")
    # One file per row group: deltalake's `WriterProperties` (needed to set the row
    # group size) makes it write String columns as string_view, which its own PyArrow
    # dataset cannot filter, and merges out-of-range timestamp statistics wrongly.
    for df in frames:
        for i in range(0, df.height, nrows):
            df.slice(i, nrows).write_delta(p, mode="append")
    return {"delta_pyarrow": pl.scan_delta(p, use_pyarrow=True)}


def _build_lance(
    frames: list[pl.DataFrame], d: Path, nrows: int
) -> dict[str, pl.LazyFrame]:
    import lance

    p = str(d / "plain.lance")
    for i, df in enumerate(frames):
        lance.write_dataset(
            df.to_arrow(),
            p,
            mode="create" if i == 0 else "append",
            max_rows_per_group=nrows,
        )
    return {"lance": pl.scan_lance(lance.dataset(p))}


BACKENDS: dict[str, Builder] = {
    "pyarrow": _build_pyarrow,
    "delta": _build_delta,
    "lance": _build_lance,
}

_SUPPORTED: dict[str, list[str]] = {}


def supported_keys(backend: str) -> list[str]:
    """Leaf columns the backend can write and read back (probed once)."""
    if backend not in _SUPPORTED:
        rng = random.Random(0)
        ok = []
        for k in SPECS:
            data = Data([k], [[{k: gen_column(rng, SPECS[k], NROWS)}]])
            d = Path(tempfile.mkdtemp())
            try:
                frames = file_frames(data)
                for lf in BACKENDS[backend](frames, d, NROWS).values():
                    got = lf.collect()
                    want, have = frames[0].schema[k], got.schema[k]
                    if SPECS[k].kind == "dt":
                        same = getattr(have, "time_zone", 0) == getattr(
                            want, "time_zone", 1
                        )
                    else:
                        same = have == want
                    if k not in ("s_f", "s_n_g") and not same:
                        msg = "dtype not preserved"  # e.g. Delta stores UInt as Int
                        raise TypeError(msg)  # noqa: TRY301
                ok.append(k)
            except pytest.skip.Exception:
                raise
            except Exception:
                pass
            finally:
                shutil.rmtree(d, ignore_errors=True)
        if backend == "delta":
            # Delta has no ns timestamps; with one in the table, deltalake writes
            # String columns as string_view, which its PyArrow dataset can't filter.
            ok = [k for k in ok if SPECS[k].unit != "ns"]
        _SUPPORTED[backend] = ok
    return _SUPPORTED[backend]


# --------------------------------------------------------------------------- #
# Predicates: trees of ("leaf", code, cols, kind) | ("not", n) | ("and"|"or", a, b)
#             | ("bcmp", op, a, b)
# --------------------------------------------------------------------------- #

Node = tuple[Any, ...]


def code(n: Node) -> str:
    t = n[0]
    if t == "leaf":
        return str(n[1])
    if t == "not":
        return f"(~{code(n[1])})"
    if t == "and":
        return f"({code(n[1])} & {code(n[2])})"
    if t == "or":
        return f"({code(n[1])} | {code(n[2])})"
    if n[1] in ("eq_missing", "ne_missing"):
        return f"({code(n[2])}).{n[1]}({code(n[3])})"
    return f"({code(n[2])} {n[1]} {code(n[3])})"


def leaves(n: Node) -> Iterator[Node]:
    if n[0] == "leaf":
        yield n
    else:
        for c in n[1:]:
            if isinstance(c, tuple):
                yield from leaves(c)


def cols_of(n: Node) -> set[str]:
    return {k for lf in leaves(n) for k in lf[2]}


def gen_leaf(rng: random.Random, keys: list[str], *, lance_only: bool) -> Node:
    k = rng.choice(keys)
    s = SPECS[k]
    c = s.code

    def lit() -> str:
        if rng.random() < 0.08:
            return s.null_literal(rng)
        return s.literal(rng, rng.choice(s.pool))

    kinds = ["cmp"] * 6 + ["is_in", "is_in"]
    if not lance_only:
        kinds += ["is_null", "is_not_null"]
    kind = rng.choice(kinds)
    if kind == "cmp":
        op = rng.choice([">", ">=", "<", "<=", "==", "!="])
        name = {">": "gt", ">=": "ge", "<": "lt", "<=": "le", "==": "eq", "!=": "ne"}[
            op
        ]
        if rng.random() < 0.2:
            flip = {">": "<", ">=": "<=", "<": ">", "<=": ">=", "==": "==", "!=": "!="}
            return ("leaf", f"({lit()} {flip[op]} {c})", (k,), name + "_rev")
        return ("leaf", f"({c} {op} {lit()})", (k,), name)
    if kind in ("eq_missing", "ne_missing"):
        return ("leaf", f"{c}.{kind}({lit()})", (k,), kind)
    if kind == "is_in":
        nulleq = rng.choice(["True", "False"])
        form = rng.randrange(4)
        vals = [rng.choice(s.pool + [None]) for _ in range(rng.choice([0, 1, 2, 3, 5]))]
        py = [s.py(v) for v in vals]
        if form == 0 and None not in py:
            arg = f"[{', '.join(py)}]"  # type: ignore[arg-type]
        elif form == 1 and vals:
            arg = s.series(vals) + ".implode()"
        else:
            arg = "[]" if form == 2 else s.series(vals) + ".implode()"
        return (
            "leaf",
            f"{c}.is_in({arg}, nulls_equal={nulleq})",
            (k,),
            f"is_in_{nulleq}",
        )
    if kind == "is_between":
        closed = rng.choice(["both", "left", "right", "none"])
        return (
            "leaf",
            f"{c}.is_between({lit()}, {lit()}, closed='{closed}')",
            (k,),
            "is_between_" + closed,
        )
    if kind == "bare":
        return ("leaf", c, (k,), "bare")
    return ("leaf", f"{c}.{kind}()", (k,), kind)


def gen_tree(rng: random.Random, keys: list[str], depth: int, lance: bool) -> Node:
    if depth == 0 or rng.random() < 0.3:
        return gen_leaf(rng, keys, lance_only=lance)
    r = rng.random()
    if r < 0.25:
        return ("not", gen_tree(rng, keys, depth - 1, lance))
    a = gen_tree(rng, keys, depth - 1, lance)
    b = gen_tree(rng, keys, depth - 1, lance)
    return ("and", a, b) if r < 0.6 else ("or", a, b)


def tree_shrinks(n: Node) -> Iterator[Node]:
    if n[0] == "leaf":
        return
    for c in n[1:]:
        if isinstance(c, tuple):
            yield c
    for i, c in enumerate(n):
        if i and isinstance(c, tuple):
            for sc in tree_shrinks(c):
                yield (*n[:i], sc, *n[i + 1 :])


# --------------------------------------------------------------------------- #
# Checking
# --------------------------------------------------------------------------- #


@dataclass
class Outcome:
    """How the pushed-down result differs from the eager one."""

    kind: str  # wrong | error_lazy | error_eager
    missing: list[int] = field(default_factory=list)  # in eager, not in lazy
    extra: list[int] = field(default_factory=list)
    detail: str = ""


def _float_tests_ok(n: Node, negated: bool = False) -> bool:
    """Float tests are only `>`, `>=`, `~(<)` or `~(<=)` (the accepted NaN limit)."""
    if n[0] == "leaf":
        if not any(SPECS[k].kind == "float" for k in n[2]):
            return True
        kind = str(n[3]).removesuffix("_rev")
        return kind in (("lt", "le") if negated else ("gt", "ge"))
    if n[0] == "not":
        return _float_tests_ok(n[1], not negated)
    return all(_float_tests_ok(c, negated) for c in n[1:] if isinstance(c, tuple))


def _is_known_nan_limit(base: pl.DataFrame, tree: Node, out: Outcome) -> bool:
    """A lazy subset of eager whose missing rows all hold NaN in a float column.

    Accepted limit: statistics pruning of a float file or row group whose non-NaN
    values are all equal loses the NaN row.
    """
    if out.kind != "wrong" or out.extra or not _float_tests_ok(tree):
        return False
    fcols = [k for k in cols_of(tree) if SPECS[k].kind == "float"]
    if not fcols:
        return False
    rows = base.filter(pl.col("id").is_in(out.missing))
    return all(
        any(v is not None and v != v for v in vals)
        for vals in zip(*(rows[k].to_list() for k in fcols), strict=True)
    )


def check(base: pl.DataFrame, scan: pl.LazyFrame, tree: Node) -> Outcome | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = _check(base, scan, code(tree))
    if out is not None and _is_known_nan_limit(base, tree, out):
        return Outcome("known_nan")
    return out


def _check(base: pl.DataFrame, scan: pl.LazyFrame, pred_code: str) -> Outcome | None:
    try:
        pred = eval(pred_code, NS)
    except Exception:
        return None  # an invalid expression is not a pushdown finding
    lazy: list[int] | None
    eager: list[int] | None
    try:
        lazy = sorted(scan.filter(pred).select("id").collect()["id"].to_list())
        lerr = ""
    except Exception as e:
        lazy, lerr = None, f"{type(e).__name__}: {str(e)[:160]}"
    try:
        eager = sorted(base.filter(pred)["id"].to_list())
        eerr = ""
    except Exception as e:
        eager, eerr = None, f"{type(e).__name__}: {str(e)[:160]}"
    if lazy is None and eager is None:
        return None
    if lazy is None:
        return Outcome("error_lazy", detail=lerr)
    if eager is None:
        return Outcome("error_eager", detail=eerr)
    if lazy == eager:
        return None
    ls, es = set(lazy), set(eager)
    return Outcome("wrong", sorted(es - ls), sorted(ls - es))


def run_variant(
    backend: str, variant: str, data: Data, tree: Node
) -> tuple[Outcome | None, pl.DataFrame]:
    d = Path(tempfile.mkdtemp())
    try:
        scans = BACKENDS[backend](file_frames(data), d, data.nrows)
        scan = scans[variant]
        base = scan.collect()
        return check(base, scan, tree), base
    finally:
        shutil.rmtree(d, ignore_errors=True)


def shrink(
    backend: str, variant: str, data: Data, tree: Node, kind: str
) -> tuple[Data, Node]:
    steps = 0

    def fails(dt: Data, tr: Node) -> bool:
        nonlocal steps
        steps += 1
        try:
            out, _ = run_variant(backend, variant, dt, tr)
        except pytest.skip.Exception:
            raise
        except Exception:
            return False
        return out is not None and out.kind == kind

    # keep only the predicate's columns
    used = [k for k in data.keys if k in cols_of(tree)]
    if used and used != data.keys:
        cand = data.copy()
        cand.keys = used
        for f in cand.files:
            for chunk in f:
                for k in list(chunk):
                    if k not in used:
                        del chunk[k]
        if fails(cand, tree):
            data = cand
    improved = True
    while improved and steps < MAX_SHRINK_STEPS:
        improved = False
        for t2 in tree_shrinks(tree):
            if fails(data, t2):
                tree, improved = t2, True
                break
        if improved:
            continue
        cands: list[Data] = []
        for fi in range(len(data.files)):
            if len(data.files) > 1:
                c = data.copy()
                del c.files[fi]
                cands.append(c)
            for ci in range(len(data.files[fi])):
                if len(data.files[fi]) > 1:
                    c = data.copy()
                    del c.files[fi][ci]
                    cands.append(c)
        for k in data.keys:
            if k not in cols_of(tree) and len(data.keys) > 1:
                c = data.copy()
                c.keys = [x for x in c.keys if x != k]
                for f in c.files:
                    for ch in f:
                        del ch[k]
                cands.insert(0, c)
        n = data.nrows
        for ri in range(n - 1, -1, -1) if n > 1 else []:
            c = data.copy()
            for f in c.files:
                for ch in f:
                    for k in ch:
                        ch[k] = ch[k][:ri] + ch[k][ri + 1 :]
            cands.append(c)
        for c in cands:
            if fails(c, tree):
                data, improved = c, True
                break
    return data, tree


def describe(base: pl.DataFrame, data: Data, tree: Node, out: Outcome) -> str:
    lines = [f"pred: {code(tree)}"]
    lines.append("layout (file / row group: column values):")
    for fi, f in enumerate(data.files):
        for ci, ch in enumerate(f):
            lines.append(f"  file {fi} group {ci}")
            lines.extend(f"    {k} {SPECS[k].dtype}: {ch[k]!r}" for k in data.keys)
    if out.kind == "wrong":
        lines.append(f"lazy lacks ids {out.missing}, lazy has extra ids {out.extra}")
        ids = (out.missing + out.extra)[:3]
        sel = base.filter(pl.col("id").is_in(ids)).select(
            "id",
            *(eval(SPECS[k].code, NS).alias(k) for k in sorted(cols_of(tree))),
        )
        lines.append(f"  differing rows:\n{sel}")
    else:
        lines.append(f"{out.kind}: {out.detail}")
    return "\n".join(lines)


def class_key(variant: str, tree: Node, out: Outcome) -> tuple[str, ...]:
    ops = sorted({lf[3] for lf in leaves(tree)})
    struct = sorted({t[0] if t[0] != "bcmp" else f"bcmp{t[1]}" for t in _nodes(tree)})
    dts = sorted({SPECS[k].dtype for k in cols_of(tree)})
    shape = (
        "missing"
        if out.kind == "wrong" and not out.extra
        else ("extra" if out.kind == "wrong" and not out.missing else out.kind)
    )
    return (variant, shape, "/".join(dts), "+".join(ops), "+".join(struct))


def _nodes(n: Node) -> Iterator[Node]:
    if n[0] != "leaf":
        yield n
        for c in n[1:]:
            if isinstance(c, tuple):
                yield from _nodes(c)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def fuzz_backend(backend: str, iters: int, seed0: int, npreds: int) -> list[str]:
    keys_all = supported_keys(backend)
    classes: dict[tuple[str, ...], list[Any]] = {}
    seen_quick: dict[tuple[str, ...], int] = {}
    seen_coarse: dict[tuple[str, ...], int] = {}
    known_nan: dict[str, int] = {}
    total = 0
    for it in range(iters):
        seed = seed0 + it
        rng = random.Random(f"{backend}-{seed}")
        nk = min(len(keys_all), rng.randint(4, 9))
        keys = rng.sample(keys_all, nk)
        if not any(k in IS_FLOAT for k in keys) and rng.random() < 0.7:
            keys[0] = rng.choice([k for k in IS_FLOAT if k in keys_all] or keys)
        keys = list(dict.fromkeys(keys))
        data = gen_data(rng, keys)
        d = Path(tempfile.mkdtemp())
        try:
            scans = BACKENDS[backend](file_frames(data), d, data.nrows)
            bases = {v: s.collect() for v, s in scans.items()}
            for _ in range(npreds):
                tree = gen_tree(rng, keys, 2, backend == "lance")
                for variant, scan in scans.items():
                    out = check(bases[variant], scan, tree)
                    if out is None:
                        continue
                    if out.kind == "known_nan":
                        known_nan[variant] = known_nan.get(variant, 0) + 1
                        continue
                    total += 1
                    qk = class_key(variant, tree, out)
                    seen_quick[qk] = seen_quick.get(qk, 0) + 1
                    coarse = (qk[0], qk[1], out.detail[:30])
                    seen_coarse[coarse] = seen_coarse.get(coarse, 0) + 1
                    if seen_quick[qk] > 3 or seen_coarse[coarse] > 25:
                        continue  # same shape already shrunk enough times
                    sd, st = shrink(backend, variant, data, tree, out.kind)
                    o2, b2 = run_variant(backend, variant, sd, st)
                    if o2 is None:  # flaky: keep the unshrunk case
                        sd, st, o2, b2 = data, tree, out, bases[variant]
                    k2 = class_key(variant, st, o2)
                    ent = classes.setdefault(
                        k2, [0, describe(b2, sd, st, o2), f"seed {seed}"]
                    )
                    ent[0] += 1
        finally:
            shutil.rmtree(d, ignore_errors=True)
        if LONG and it % 50 == 49:
            print(
                f"[{backend}] {it + 1}/{iters} iterations, {total} failing predicates,"
                f" {len(classes)} classes",
                flush=True,
            )
    report = [
        f"CLASS {' | '.join(k)}\n  first seen: {v[2]}; shrunk occurrences counted: {v[0]}\n"
        + "\n".join("  " + ln for ln in v[1].splitlines())
        for k, v in sorted(classes.items())
    ]
    if LONG:
        # unshrunk counts per quick key: the true volume per shape
        report.append(
            f"[{backend}] iterations={iters} seeds={seed0}..{seed0 + iters - 1}"
            f" preds/dataset={npreds} failing_predicates={total}"
            f" known_nan_limit_excluded={known_nan}"
        )
        report.append(
            "quick-key counts: "
            + "; ".join(f"{' | '.join(k)}: {c}" for k, c in sorted(seen_quick.items()))
        )
    return report


@pytest.mark.parametrize("backend", list(BACKENDS))
def test_predicate_pushdown_matches_eager(backend: str) -> None:
    pytest.importorskip("pyarrow")
    if backend == "delta":
        pytest.importorskip("deltalake")
    if backend == "lance":
        pytest.importorskip("lance")
    only = os.environ.get("POLARS_PUSHDOWN_FUZZ_BACKENDS")
    if only and backend not in only.split(","):
        pytest.skip("backend not selected")
    iters = ITERS if LONG else FAST_ITERS
    report = fuzz_backend(backend, iters, SEED, PREDS if LONG else 12)
    if LONG and report:
        print("\n\n".join(report))
    failing = [r for r in report if r.startswith("CLASS")]
    assert not failing, "\n\n".join(failing)
