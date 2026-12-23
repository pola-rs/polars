# One type system for Polars expressions

**Design proposal.** This describes the intended semantics and the boundaries between components,
not a new public API. See the [decision index](DECISIONS.md) for agreed and open policies, the
[implementation and validation plan](PLAN.md) for how to test the design and the
[progress log](progress/PROGRESS.md) for what has actually been tried.

## 1. Goal and guiding principles

Given an operation, its original operands and its static parameters, answer two questions once:

1. Is this invocation legal?
2. If it succeeds, what is the logical dtype of each value it produces?

Schema inference, lowering and execution should agree on the answer. Today, answering even the
second question for arithmetic can involve the frontend, coercion, field inference, constant folding
and a kernel. Agreement is particularly hard to maintain when a rewrite discards information that
one of the other paths needed.

We want one engine for **Polars native, Polars SQL and Spark ANSI**. Call a set of language rules a
_personality_. Sharing the engine does not mean making the languages agree. For example, suppose
`a: Decimal(10,2)` and `b: Decimal(20,6)`:

| `a * b`       | Result dtype    | Why                                                           |
| ------------- | --------------- | ------------------------------------------------------------- |
| Polars native | `Decimal(38,6)` | Take the larger operand scale.                                |
| Polars SQL    | `Decimal(38,8)` | Add the scales.                                               |
| Spark ANSI    | `Decimal(31,8)` | In this case, add the precisions plus one and add the scales. |

Native and SQL multiplication use the scales differently; Spark also needs the precisions.
Converting both inputs to a common decimal first would discard information. This example fits the
precision limit; it does not specify what happens above it.

The principles we want to test are:

- **Resolve locally.** The operation and its personality choose the rule, not a plan-wide mode.
- **Define a fallback wherever possible.** A new mechanism should not require writing a special rule
  for every operation before any of them can use it.
- **Preserve information until it is used.** Do not mistake a literal's default dtype for a type the
  user supplied, or a common result type for a prerequisite to arithmetic.
- **Decide once.** Lowering consumes the type decision. Kernels implement the resolved operation
  without having to know which frontend produced it.
- **Separate migration from behavior changes.** Review each observable difference on its merits.
  Preserve established behavior in one rule so it can be revised without another migration.
- **Separate questions.** Element dtype, height in a scope and guarantees about evaluation are
  different facts. Add each when a real consumer needs it.
- **Prove the design in depth before migrating in breadth.** Start with arithmetic; exercise the
  hard cases in all three languages before moving the rest of the catalogue.

## 2. Keep the language at the operation boundary

The personality belongs to an **invocation**, not to a frame, session, column or dtype. Consider:

```python
pl.sql_expr("x % 3") + (pl.col("x") % 3)
```

For `x = -5`, the SQL remainder is `-2`, the native modulus is `1`, and native addition gives `-1`.
A single planner switch cannot describe even this expression. Similarly, a native expression added
to a translated Spark plan must not change the meaning of the Spark operations underneath it.

The frontend chooses the operation and captures any relevant configuration in the DSL. It does not
guess operand types while parsing. Distinct DSL operations such as `ArithmeticOp`, `SqlArithmeticOp`
and `SparkArithmeticOp` are one way to encode this distinction. Where the contracts are identical,
the frontends can emit the same operation. The names and Rust representation are not decisions.

The engine supplies the same way to describe operands, match logical types, check constraints,
compute parameters and report errors. **The operation and personality together select a rule.** Even
within one personality, addition, division, equality and conditional selection need not agree on how
to combine the same input types. A personality is not a replacement for `get_supertype`.

Share rules explicitly where they agree. For example, two operations may need the same integer range
calculation but make different choices when no integer type covers that range. Do not copy the
native catalogue per frontend or silently use native semantics when a rule is missing.

## 3. Resolve one call at a time

The core is a partial function on concrete, logical dtypes:

```text
type_of(operation, personality, operand dtypes, static parameters)
    -> Typed(output dtype) | Invalid(reason) | Unsupported(reason)
```

`Invalid` establishes a language error, such as unequal array widths for an operation requiring
equal widths. `Unsupported` means the rule is missing or we lack the information to decide. An
ambiguous rule or an impossible output is a defect in the specification. A missing execution kernel
is an implementation limitation, not a proof that the language rejects the call.

### Defaults and exceptions

A fallback is part of the language rule, not error recovery. For example, an operation with no
special treatment for weak literals could bind them to their defaults and use its concrete
signature. A contextual rule can refine that behavior for a specified domain. If it rejects the
call, the default does not get a second chance. If neither rule covers the call, report
`Unsupported` rather than borrowing another personality's semantics.

Refining a default can change values, not just schemas. For `x: UInt8` containing `255`, native
`x + 1` returns `UInt8(0)`; making the `1` an explicit `Int32` instead gives `Int32(256)`. Making
every literal concrete up front would silently change the first query. A demonstrated bug may
warrant a breaking fix now. Where an earlier decision established the behavior, implement it in the
owning rule and record any proposed Polars 3.0 change separately. The planner and kernels should not
each need their own compatibility check.

### Inputs to a rule

Resolve bottom-up. A parent sees its immediate operands, not their implementation or the rest of the
query. A parent cast does not select an overload or accumulator for its child. A static parameter,
such as a field name or a cast target, is available because the operation explicitly accepts it. A
scalar computed at runtime, such as `x.first()`, is not a static parameter. Do not sample a column,
run a UDF or inspect the number of rows to decide legality.

Use ordinary Rust matches and named type functions first. A signature can bind an element type,
check two widths for equality, or compute a decimal scale with checked arithmetic. This needs
neither a global constraint solver nor a language for declaring signatures. Introduce a shared
abstraction when it makes multiple real rules simpler.

### Conditional results are not arithmetic operands

`when(p).then(a).otherwise(b)` checks the predicate separately and chooses a common **result** for
`a` and `b`. `a + b` chooses an arithmetic rule. `a == b` may compare heterogeneous domains without
first converting them to a common representation. For example, converting `2**53 + 1` to `Float64`
can discard precisely the distinction an equality test needs.

**Arity is local to the call.** A `coalesce(a, b, c)` rule may consider its three arguments
together. It need not repeatedly combine pairs of already materialized dtypes. For example,
`UInt32`, the weak integer `2**63 - 1` and the weak integer `-1` all fit in `Int64`. Committing to
`UInt64` for the first two inputs can unnecessarily force `Int128` when the third arrives.

This is not a request to discover maximal subtrees of unknowns. If one source `CASE` needs a rule
over all its arms, preserve those arms as one call until it is typed. If the input consists of
nested ternaries, type each ternary locally. Do not flatten separately authored expressions, cross
casts or reinterpret another personality's children. Whether a chained `when` should retain its
source boundary and which order-dependent results are intentional are language decisions to test,
not consequences of a generic unification algorithm.

## 4. Unknown literals are not unknown runtime types

The concrete rule above needs a small extension at its input boundary. An operand can be a concrete
dtype or a numeric literal whose dtype has not been chosen. Preserve the information needed to make
that choice:

| Operand                                          | Information that matters                                                |
| ------------------------------------------------ | ----------------------------------------------------------------------- |
| Column, explicit cast or explicitly typed scalar | The declared logical domain, not a sampled value.                       |
| Weak integer                                     | Exact integer, including its sign and whether it fits a candidate type. |
| Weak float                                       | The original floating value and its literal kind, before any narrowing. |
| Weak decimal                                     | Exact mantissa and decimal metadata, including the written scale.       |

The frontend must distinguish exact and approximate spellings and respect types already assigned by
the source language. A Spark Connect `Integer` literal is not a weak integer just because its value
fits in a byte. A decimal literal can have concrete metadata and still be treated specially by SQL.
`Null` is a known dtype; a null of type `Int32` is different again.

The consuming rule decides how to bind a weak operand, using only information available at that
call. This is different from casting an already typed value. For native `f: Float32` with value `3`:

| Expression                      | Output    | Value                |
| ------------------------------- | --------- | -------------------- |
| `1 / f`                         | `Float32` | `0.3333333432674408` |
| `pl.lit(1, dtype=pl.Int32) / f` | `Float64` | `0.3333333333333333` |
| `(1 / f).cast(pl.Float64)`      | `Float64` | `0.3333333432674408` |

### What a child passes to its parent

A standalone default is not necessarily a commitment. Distinguish what would be published as a
column now from what the expression can supply as an operand. Two examples:

- A wrapper around a weak integer may preserve its ability to adapt to a typed peer. Publishing the
  standalone `Int32` default as if the user had written an `Int32` cast loses that ability.
- In Polars SQL, `CASE WHEN p THEN 1.20 ELSE 2.30 END` has dtype `Decimal(3,2)`. Adding this
  expression inline to `f: Float32` in SQL gives `Float32`. Adding a column containing that same
  result gives `Float64`, as does native addition of the inline SQL expression. The `CASE` is not
  constant: the predicate can vary by row. The relevant fact is that all its results are literals.

Let each operation specify what it passes on. For example, a `CASE` rule can derive “all results are
literals” from its immediate arms. That fact does not say how the next operation should use it. SQL
addition can consult it; native addition can ignore it. Neither needs to walk the `CASE` subtree.
The same applies to a common result that is still weak: its next consumer chooses its own binding
rule, not necessarily another common-result rule.

Bind a weak operand at its use, without mutating a shared child to reflect its first consumer's
choice. An explicit cast fixes the target type. A published field has a concrete dtype. This keeps
the distinction local without admitting arbitrary unknowns inside resolved schemas.

### Constant evaluation versus folding

Does `lit(300) + lit(-1)` produce a typed result or an exact weak `299`? If the answer depends on
computing `299`, that computation is **semantic constant evaluation**: schema inference and
execution must both apply it, even with optimizations disabled. **Optimizer folding** may replace an
expression with a literal only if it preserves the decision, including what a parent sees, overflow,
rounding and observable errors. We can start with a default rule and consider individual refinements
without introducing a general constant evaluator. See [LIT-001](decisions/LIT-001.md).

## 5. Lower to a typed operation, not a frontend-specific kernel

The dtype rule specifies legality and the dtype of a successful result. The operation also has
**value semantics**. Carry them through the DSL and IR rather than encoding them as new dtypes.

```text
DSL: operation with its language semantics + original operands
                  |
       resolve types and literal bindings
                  |
IR:  operation on typed operands + result dtype + applicable execution policy
                  |
     generic implementation or equivalent specialized kernel
```

For example, native and Spark ANSI addition of two `Int64` values can both return `Int64`. Native
addition wraps on overflow; Spark ANSI raises. An IR addition might specify `Wrap` or `Raise`;
operations with null-on-failure semantics might support `Null`. This is illustrative, not a single
switch for all arithmetic. Truncating remainder and floor modulus differ even where nothing fails.
Decimal rounding, division by zero and evaluation of unselected branches have their own contracts.

Lowering consumes the typing decision, including required literal bindings and any semantically
required conversions. It must not run a second promotion algorithm. The IR must retain enough
information to implement the operation after the personality disappears. Retain distinctions in plan
equality, serialization, folding and common-subexpression elimination wherever they can change
results or observable errors.

**A logical conversion need not allocate a column.** A generic implementation can consume typed
inputs and a requested output type. An addition kernel could widen values as it loads them, much as
[`_sum_as_f64`](../../crates/polars-core/src/chunked_array/ops/aggregate/mod.rs) can accumulate
without first building a `Float64` column. A specialized implementation must agree with the
reference computation, including intermediate precision, nulls and failures. Widening after an
overflow is not widening before the addition. In general, input, computation, accumulator and output
types need not coincide.

## 6. Grow the language in independent dimensions

### Element dtype, including nested values

`List<T>` is the dtype of **one value**. The width `N` of `Array<T,N>` is part of its dtype, not the
height of the column. Reuse logical `DataType` values; physical storage alone does not give a date
the arithmetic of an integer. Examples of the machinery we want to exercise:

| Operation                           | Local rule                                                                        |
| ----------------------------------- | --------------------------------------------------------------------------------- |
| `list.get(List<T>, I)`              | Check the index domain and return `T`.                                            |
| Array addition where supported      | Check equal widths and apply the appropriate arithmetic rule to the element pair. |
| Array concatenation                 | Check element compatibility and compute the new width without overflow.           |
| `struct.field(S; name)`             | Look up a statically named field and return its dtype.                            |
| `implode(T)` and `explode(List<T>)` | Return `List<T>` and `T` respectively, without yet describing output height.      |

Structural recursion is opt-in per operation. It does not imply that every personality supports
array arithmetic or that every cast between structs matches fields in the same way. A typed opaque
function can supply a declared result. Runtime-dependent schemas are outside the initial model.

### Height in an evaluation scope

Later, ask a second question about the same expression: how many values does it produce **relative
to this scope**? Within a native group, `sort(x)` is a sequence of `T`; `implode(x)` is a scalar
`List<T>`. Both can leave `group_by().agg(...)` as `List<T>` because the group boundary collects the
former, not the latter. A one-row sequence is not a statically scalar expression.

Keep local shape, broadcasting, and the rules admitting and packaging a grouped projection separate.
Spark ANSI can reject an unaggregated non-key column where native Polars collects it. Some
operations need both dimensions: preserving a fixed-width array through `eval` requires a proof
about the body height as well as its element dtype. Defer such cases rather than guessing.

Start from [projection height](../../crates/polars-plan/src/plans/aexpr/projection_height.rs) and
the idea of height classes used in Polars Cloud: an operation can return a scalar, propagate an
input height, or introduce a new height. Two sequences can be known to have equal height without
knowing the number of rows. That does not prove row correspondence, ordering or partition alignment:
sorting preserves height while moving values. A later analysis can combine local facts across a plan
without making numeric type inference a global problem.

### Properties for specific consumers

An optimizer deciding whether it can reuse an expression and a distributed engine deciding whether
workers can independently reproduce a result ask different questions. For instance, a floating sum
is not [inherently random](../../crates/polars-plan/src/plans/aexpr/determinism.rs), yet changing
reduction order can change its bits. Likewise, checked addition and wrapping addition have different
constraints on reassociation. State the guarantee a consumer needs and the conditions under which it
holds. Unknown guarantees do not authorize a rewrite.

## 7. What would convince us

The
[earlier prototype](https://github.com/pola-rs/polars/blob/028166c048c0b2d7096beb96551b15334801bd74/tools/dtype-prototype/polars-type-system-design.md)
showed how to specify many operations independently. A successful example for every operation does
not show that their domains are covered, their rules compose, or the planner can use them.

Our next test is whether a small set of rules can **replace a real decision** in native and SQL
planning, express the Spark alternative, and survive the addition of nested values and grouped
scopes. Preserve the independent counterexamples. Avoid building a second planner to observe the
first one. Migrate in breadth only when adding a rule is routine and the old rule can go away.
