# Polars type system — design and rationale

**Status:** Exploratory design; not an accepted RFC  
**Date:** 2026-12-07  
**Prototype branch:** `dancsi/dtype-prototype`  
**Companion document:** `polars-typing-prototype-handover.md`

This document records the design discussed so far, the problems that justify each piece of machinery, and the boundaries we deliberately impose on the first implementation. It describes the intended abstraction, not the current contents of the prototype branch. The companion handover covers research and implementation milestones.

## 1. Motivation

Polars already has a type system in the informal sense: operations accept some combinations of input dtypes, reject others, perform conversions, and produce values of particular dtypes. These rules are distributed across schema inference, expression lowering, coercion, casts, kernels, and sometimes execution contexts. The proposal is to make the rules explicit and independently executable.

The motivating problems are:

- **Consistency:** schema inference and actual computation should agree on the dtype of every successful, statically typed operation.
- **Validity:** invalid combinations of types should be rejected for principled reasons, rather than because a particular kernel happens not to support them.
- **Expressiveness:** a specification must describe heterogeneous operands, nested dtypes, decimal parameters, array widths, and functions whose result depends on statically supplied arguments.
- **Maintainability:** adding a function or dtype should not require rediscovering the same compatibility and output-type rules in multiple subsystems.
- **Testability:** the intended rules should be testable independently of the existing implementation, including where the existing behavior is inconsistent or incorrect.

Consider three representative problems:

| Operation | Question the specification should answer |
|---|---|
| `add(Decimal<P,S>, Int64)` | Is this valid, and what precision and scale should the output have? |
| `add(Array<Int32,4>, Array<Int64,8>)` | Can the inner types interact, and do the widths satisfy the operation's requirements? |
| `struct.field(Struct{a: Int32, b: String}, "b")` | How does a statically supplied value determine the resulting dtype? |

A table of concrete input/output dtype combinations can express small finite cases. It becomes repetitive or infeasible for recursive and parameterized types. The purpose of introducing a signature system is to express those relationships directly — not to build a general-purpose programming language type checker.

**Central objective:** an executable specification of operation-level dtype semantics, which may eventually become a common source of truth for planning and execution.

## 2. Scope: three distinct layers

The long-term vision is broader than dtype inference, but the layers should remain conceptually separate.

| Layer | What it describes | Examples |
|---|---|---|
| 1. Scalar dtype | The type of each successfully produced value | `Int32`, `List<String>`, `Array<Float64,4>`, `Datetime<us,UTC>` |
| 2. Shape and evaluation context | How values are organized and evaluated | Scalar vs sequence, broadcasting, grouping, windows, row correspondence |
| 3. Properties and effects | Guarantees and dependencies of computations | Determinism, numerical reproducibility, fallibility, purity, partitionability |

These are dimensions of typing, not necessarily three independent Rust modules or three fields on every IR node. Later layers may depend on the resolved dtype and operation; they need not be expressible as scalar dtypes themselves.

### 2.1 The initial checker computes the dtype projection

The first implementation concerns layer 1. It is not restricted to elementwise functions. Sorting and aggregation also have dtype rules:

```text
sort(T)                 -> T
first(T)                -> T
implode(T)              -> List<T>
explode(List<T>)        -> T
list.get(List<T>, I)    -> T  where Integral(I)
```

Here the signatures describe input and output *element dtypes*, not whether the operation consumes or produces a scalar or a sequence. They do not claim that `sort` or `implode` acts on a single scalar value. Examples throughout this document are schematic, not normative declarations of current Polars behavior.

**Why defer shape?** Many real schema mismatches can be addressed at the operation boundary without solving broadcasting, group scopes, or window mappings. Encoding those concerns now would require much more of the planner and make the prototype harder to evaluate independently.

We do not want symbolic sequence lengths. An array width is a dtype parameter; a column's runtime length is not. These are unrelated kinds of information for the initial checker.

### 2.2 A longer-term shape system

Eventually, it will be useful to distinguish the following signatures:

```text
sort(Sequence<T>)             -> Sequence<T>
first(Sequence<T>)            -> Scalar<T>
implode(Sequence<T>)          -> Scalar<List<T>>
list.sort(Scalar<List<T>>)     -> Scalar<List<T>>
explode(Sequence<List<T>>)    -> Sequence<T>
```

The word `Scalar` here denotes the result shape of an expression in its evaluation scope, not necessarily the Rust `Scalar` type or a physically scalar-backed column.

This distinction is important because:

- A statically scalar expression is not equivalent to a sequence that happens to have one element.
- A scalar expression may be known to return one value without its value being known at planning time.
- A column of `T` is not a scalar of type `List<T>`.
- A group-by boundary may collect sequence-valued results into lists. That contextual collection is distinct from an explicit `implode` operation.
- Two sequences can have the same height without preserving the same relationship to the original rows.

For example, within a group, `sort(x)` is sequence-valued, while `implode(x)` is scalar-valued with dtype `List<T>`. Both may eventually yield an output column of dtype `List<T>` after group-by packaging. Dtype alone cannot distinguish their evaluation behavior.

Future shape typing should start with the scalar/sequence distinction, then investigate lifting elementwise functions, grouping scopes and window mappings. Symbolic cardinality and row correspondence are possible later analyses, not commitments of this design.

## 3. The scalar type universe

The intended logical universe includes the following families. This taxonomy is conceptual; it is not a proposal to replace the existing `DataType` enum with this exact hierarchy.

| Family | Representative types | Why distinguish them? |
|---|---|---|
| Primitive | Boolean, signed/unsigned integers, floats, string, binary | Base domains for arithmetic, comparison, encoding, etc. |
| Parameterized numeric and semantic | Decimal, date, time, datetime, duration | Dtype parameters and domain-specific rules matter independently of storage. |
| Domain-bearing | Enum, categorical | Domains and dictionary identity/compatibility may affect operations. |
| Containers | `List<T>`, `Array<T,N>`, `Map<K,V>` | Recursive element types and structural constraints. |
| Algebraic | Struct (product), typed union (sum), Variant (open/dynamic value domain) | Field-aware and alternative-aware typing; dynamic values distinct from unknown static types. |

Not all prospective types need to exist in Polars today or be introduced by the prototype. The initial checker should reuse existing concrete `DataType` values wherever possible and only cover the relevant supported types.

### 3.1 Logical versus physical types

A logical dtype specifies a value domain and its semantics. The physical representation specifies how that value is stored or processed.

For example, dates may be represented as integers, timestamps as integer counts of time units, decimals as scaled integers, and enums as integer codes. Sharing an integer representation does not imply that these logical types have the same arithmetic, comparison, or casting rules.

**Decision:** type rules operate on logical dtype information. Do not derive compatibility merely from physical representation.

**Why?** `Date + Int32`, `Date - Date`, decimal arithmetic, and enum comparison need decisions about semantics, not just the integer kernels available underneath. A future extension type may share a representation with a built-in type without inheriting every operation defined for that representation.

The exact classification of temporal, enum, categorical and extension types is open. In particular, we have not decided whether categorical encoding should be viewed primarily as a representation choice, a separate domain, or both. Dtype equality may also require care for domain identity and metadata; the prototype should establish the appropriate equality relation rather than assume that every equality operation on the current Rust enum is suitable.

### 3.2 Null, Variant and unknown information

`Null` denotes a known dtype. A typed value may also be null; the initial checker follows Polars' existing dtype/nullability model and does not add a separate `Nullable<T>` constructor. A future nullability analysis could refine types and distinguish a nullable container from a container of nullable elements.

A future `Variant` is a concrete logical dtype for dynamically typed values. It is not a type inference variable, an unresolved dtype, or necessarily a universal supertype with implicit casts from every type.

Unknown static types are explicitly outside the first implementation (section 8). There is also no present need for a bottom type or a formal subtyping lattice.

## 4. The core model: operations as partial type functions

For an operation `f`, let `D` be the set of supported, fully resolved logical dtypes and `P_f` the space of statically known operation parameters. The intended type rule is a partial function:

```text
TypeOf_f : (D^n, P_f) -> D
```

It is undefined for combinations that are statically invalid. Arity may be fixed or variadic. Multiple overloads may describe its domain, but after resolution the result is unique for any valid invocation.

The input to the resolver does not include an expected output dtype from a parent expression. It does not include ordinary runtime operand values. Its output concerns the dtype of a successful invocation, not the values of the result or the probability of successful execution.

The implementation is intentionally incomplete during prototyping, so it needs an additional outcome:

```text
resolve(operation, inputs, static_parameters)
    -> Typed(concrete_dtype)
     | Invalid(type_error)
     | Unsupported(reason)
```

`Unsupported` means the specification does not cover the case (or the required static information is unavailable); it is not a proof of invalidity. Internal specification defects, such as ambiguous overlapping rules, should be distinguishable from ordinary type errors. A successful result never contains an unresolved type variable or unknown dtype.

### 4.1 Why a function rather than a general inference engine?

The operation-local model makes type resolution predictable, easy to test and straightforward to compose bottom-up once expression traversal is introduced. It avoids solving global constraints, backtracking through a query plan, and changing a child expression's numerical semantics based on its consumers.

This is sufficient for our current goal: the input dtypes and relevant static parameters are generally already available at the boundary where we want to specify an operation. Unresolved literals are a special case, discussed separately in section 7.

No new runtime dtype system, global unification state, type-class solver, or general theorem prover is needed to implement this model.

## 5. What a signature needs, and why

The following notation is illustrative, not a decided DSL syntax. An implementation could use Rust data structures, helper functions, a small declarative DSL, or a mixture.

### 5.1 Type variables and structural patterns

A reusable signature needs to relate input and output types:

```text
list.get<T, I>(List<T>, I) -> T
    where Integral(I)
```

Without a variable `T`, we need a separate rule for `List<Int32>`, `List<String>`, `List<List<String>>`, and every other nested type. A variable expresses the invariant that the output type is the element type of the input list, independently of what that element type is.

Structural patterns allow destructuring nested dtypes and binding their parameters. Repeated variables express equality, not merely castability.

```text
f<T>(T, T) -> T
```

This signature means the two input types are identical under the relevant logical type equality relation. It does not mean the resolver may coerce one argument to the other.

### 5.2 Non-type parameters (indexed types)

Type constructors have parameters that are not themselves dtypes:

```text
Array<T, N>         N: array width (or shape metadata)
Decimal<P, S>       P, S: precision and scale
Datetime<U, TZ>     U: time unit; TZ: optional timezone
Struct<F>           F: ordered named fields
Enum<E>             E: domain metadata
```

These parameters have different kinds. A width must not accidentally bind to a timezone or an enum domain. The representation need not implement a general kind system: concrete Rust parameter types may be sufficient.

The motivating example is equal array widths:

```text
array.add<A, B, N>(Array<A, N>, Array<B, N>)
    -> Array<AddResult(A, B), N>
    where AddCompatible(A, B)
```

`Array<Int32,4>` and `Array<Int64,4>` bind the same `N`, while `Array<Int32,4>` and `Array<Int64,8>` do not. This checks an intrinsic dtype constraint, even though we know nothing about how many arrays are in the column.

**Why not a general symbolic solver?** Given concrete input dtypes, matching the first argument binds `N = 4`; matching the second checks equality. We do not need to discover unknown integers or solve equations. First-order pattern matching with consistent bindings is sufficient for this case.

### 5.3 Predicates and computed return types

Equality alone does not describe the domain of every operation. We need predicates over bound types and parameters, such as:

```text
Numeric(T)
Integral(T)
Comparable(A, B)
MembershipCompatible(A, B)
ValidDecimal(P, S)
```

Predicates can be unary, relational, structural, and parameter-dependent. They express actual operation requirements rather than a mandatory inheritance hierarchy. A broad predicate such as `Numeric` does not automatically imply that all pairs of numeric types are compatible for every operation.

Return types may need to compute new parameters:

```text
array.concat<T, N, M>(Array<T, N>, Array<T, M>)
    -> Array<T, CheckedAdd(N, M)>

multiply(Decimal<P1,S1>, Decimal<P2,S2>)
    -> Decimal<MulPrecision(P1,S1,P2,S2), MulScale(S1,S2)>
```

The decimal formulas and limits are intentionally unspecified here. They are semantic policy decisions for Polars, not facts of the type language. Computed parameters must be checked for validity and overflow.

**Why computation rather than only unification?** Neither `N + M` nor decimal precision rules can be obtained by simply selecting a variable from an input pattern. We need forward evaluation of functions over already bound parameters. We do not need to solve these equations backwards or implement arbitrary dependent type inference.

### 5.4 Structural recursion

Nested types make type-level computation recursive. A list cast may delegate to the element cast; struct arithmetic may derive each field's result using the same operation-level rule as primitive arithmetic.

For example, a schematic struct/scalar operation could derive:

```text
AddResult(Struct{a: A, b: B}, C)
    = Struct{a: AddResult(A, C), b: AddResult(B, C)}
```

This is not a proposal that every primitive operation must lift automatically to every container. A structural rule is justified only where the operation's semantics require it. It must also decide how fields are matched and how missing fields, incompatible field types, and nested errors are handled.

**Why support reusable type functions?** Enumerating recursive combinations duplicates compatibility logic and cannot scale with nesting depth. Reusing the same type rule at a lower structural level is both more expressive and easier to test. A programmable escape hatch may be simpler than inventing a declarative syntax for all possible structural transformations. The exact language/representation and how much recursion to abstract in the first version remain open.

### 5.5 Overloads

Operations may have different rules for different input domains:

```text
add(NumericA, NumericB) -> NumericAddResult(...)
add(Datetime<U,TZ>, Duration<V>) -> TemporalAddResult(...)
```

We need a means of selecting a rule based on actual input types and explicit static parameters. A rule for temporal arithmetic need not be forced into the shape of numeric promotion.

Resolve overlaps predictably. Prefer non-overlapping rules or a documented precedence mechanism; report unintended ambiguity as a specification defect. There is no need for a sophisticated overload ranking based on conversion costs because general implicit coercion is not part of matching.

### 5.6 Static arguments and explicit type parameters

Some operations return a type that depends on a value known at planning time, rather than only on the types of their operands.

```text
struct.field<F>(Struct<F>; field: StaticString)
    -> LookupField(F, field)

strptime(String; target: StaticType, options: ...)
    -> ParseResultType(target, options)
    where ValidTemporalTarget(target, options)

list.to_array<T>(List<T>; width: StaticInteger)
    -> Array<T, width>
```

The semicolon separates typed expression operands from statically available parameters. These are not necessarily presented separately in the public API; the distinction is about the information available to the resolver. A format string, field name, target dtype, width or cast option can participate in a type rule where needed.

**Why?** `struct.field` cannot distinguish fields based solely on the dtype `String` of a field name. Similarly, `strptime` cannot infer a requested temporal target from the dtype `String` of its input column. A resolver that only accepts operand dtypes cannot express these operations without external special cases.

A scalar expression is not a static parameter. For example, `n.first()` may produce a scalar but its value is unknown until execution. If a dtype truly depends on that runtime value, the operation is not covered by this initial model unless the relevant value can be resolved statically.

The initial checker should receive static parameters from its caller; it does not need to implement arbitrary compile-time evaluation or type-level expressions in the user language.

### 5.7 Why not return-type-directed overloading?

Suppose we want different sums over `Float16` inputs. These alternatives would make the output ambiguous from the inputs alone:

```text
sum(Float16) -> Float16
sum(Float16) -> Float32
sum(Float16) -> Float64
```

Instead, a hypothetical API may explicitly select a result type:

```text
sum<T>(T; dtype: StaticType = DefaultSumType(T)) -> dtype
    where Summable(T, dtype)
```

The caller provides the type argument, or a deterministic default is computed from the inputs. This is the same machinery as a cast target, not a separate inference algorithm. We do not need to infer the desired output type from the enclosing expression.

The example also exposes a separate problem: **input dtype, accumulator dtype, output dtype and numerical algorithm are not identical concepts.** `Float16 -> Float16` can accumulate in Float16, Float32, Float64 or some other internal state and round only at the end. Such implementations may differ substantially in accuracy and speed despite the same type signature.

Consequently, a choice of accumulation precision, exactness or algorithm is an operation parameter or a distinct operation if it has sufficiently different semantics. A choice of physical kernel is an implementation detail when it preserves the operation's contract. We have not agreed on a user-facing summation API or on whether accuracy modes should be separate functions.

The key design decision is to keep typing forward-directed. `x.sum().cast(Float64)` must not implicitly select a different sum overload simply because its result is cast. A request to compute a sum with another output or accumulator dtype must be explicit.

## 6. Compatibility, casting and coercion

### 6.1 Heterogeneous operations are the primary model

We could define arithmetic through homogeneous signatures and implicit coercion:

```text
add<T: Numeric>(T, T) -> T
```

A resolver would then find a suitable common `T`, convert the operands, and select the homogeneous implementation. Instead, the agreed direction is to permit heterogeneous signatures directly:

```text
add<A, B>(A, B) -> AddResult(A, B)
    where AddCompatible(A, B)
```

The second approach does not prohibit the implementation from converting either operand. It simply does not make conversion to a common input dtype a prerequisite for typing the operation.

**Why?** Many operations do not naturally reduce to homogeneous ones:

| Operation | Heterogeneous operands | Why common-type conversion is not fundamental |
|---|---|---|
| Temporal arithmetic | Datetime, Duration | The operands have different semantic roles. |
| Decimal multiplication | Decimals with differing scale | The resulting scale need not equal either input scale. |
| List indexing | List, Integer | The index and collection need not have comparable types. |
| Array concatenation | Arrays of different widths | Equalizing array types would remove the information the result depends on. |
| Comparison | Integer, Float | Conversion to float may erase a distinction relevant to equality. |
| Map lookup | Map key type, Query type | Exact key matching is not the same as permissive conversion. |

For example, consider the mathematical comparison of the integer `2**53 + 1` with the Float64 value `2**53`. Converting both to Float64 before comparison loses the distinction between them. An exact heterogeneous comparison need not perform that conversion. Whether Polars should provide exact comparison for a particular combination is a semantic decision, but the signature system must be capable of describing it.

A single global promotion hierarchy cannot express all these policies without operation-specific exceptions. Once those exceptions exist, the operation-specific compatibility relation is the more general abstraction.

### 6.2 Common types remain useful

Some operations genuinely need a common representation of their results, for example coalescing or conditional selection:

```text
coalesce<A, B>(A, B) -> CommonType(A, B)
```

A reusable common-type function is useful here. It can return failure for combinations with no supported common type, and its policy may be parameterized where necessary. It is an ordinary type-level helper, not a universal rule automatically applied by overload resolution.

We should distinguish:

- **Equality:** two logical dtypes are identical for the purpose of the signature.
- **Compatibility:** an operation is defined for a combination of dtypes.
- **Casting:** a conversion from one value domain to another is defined.
- **Promotion/common-type selection:** an operation chooses a representation for results or intermediate values.
- **Subtyping:** one type can stand in for another under a specified substitutability relation. A formal subtyping relation is not required by the prototype.

These are not interchangeable. In particular, compatibility may be symmetric or asymmetric depending on the operation, and does not imply the existence of an exact cast between the operands.

### 6.3 A dtype contract does not determine value semantics

The resolver specifies valid invocations and result dtypes. It does not specify the kernel's complete computation.

Consider the illustrative signature `add(Int8, Int8) -> Int64`. Widening before adding `127 + 1` can produce `128`; wrapping in Int8 and widening afterwards can produce `-128`. Both satisfy the output dtype contract.

This is not a reason to require coercion machinery in the type checker. It is a reason to document value semantics independently. The kernel is free to perform internal conversions only insofar as they preserve those semantics.

Future lowering might expose conversions explicitly in the IR to support optimization and reuse. This is separate from determining whether an operation is well-typed. The initial checker should not prescribe cast nodes, intermediate buffers, dispatch choices, or kernel implementations.

### 6.4 Casts themselves are typed operations

The signature of a cast is naturally parameterized by its target dtype:

```text
cast<A>(A; target: StaticType, options: CastOptions) -> target
    where Castable(A, target, options)
```

The compatibility predicate may recursively inspect containers, fields, array widths, domain metadata, and the relevant cast policy. Not every supported conversion should be treated as an implicit coercion, and not every useful operation is best expressed as a cast (a constructor can be semantically distinct from conversion).

**Why include options in the type rule?** Some options change only runtime handling of failures; others may affect whether a structural conversion is permitted at all. For example, a policy requiring identical struct field names/order has different static admissibility from one permitting dropped or missing fields. We should not force this distinction to be implemented outside type resolution.

### 6.5 Fallibility and lossiness are not scalar types

There are three different reasons an invocation may fail:

| Category | Example | Responsible layer |
|---|---|---|
| Static invalidity | Array widths differ where equality is required | Type checker |
| Value-dependent failure | An input string cannot be parsed as an integer | Value semantics and execution policy |
| Execution failure | Resource exhaustion or infrastructure failure | Execution environment |

A checked narrowing cast may fail for some values but preserve the numeric value whenever it succeeds. A widening integer-to-float conversion may always produce a value while losing precision for some inputs. Totality and losslessness therefore need not coincide.

A strict parsing cast and a null-on-failure parsing cast can have the same output dtype. In the first case, a successful invocation produces the requested dtype; in the second, failed individual conversions may produce nulls within that dtype. Neither requires introducing `Fallible<T>` as a runtime dtype.

In Rust-like terms, a computation returning `Result<Column, Error>` is not a column whose element dtype is an algebraic `Result<T, Error>`. The first describes computation failure; the second represents errors as data. These are different language features.

Nested casts introduce additional semantic questions (e.g. whether a failed child conversion nulls that child or the whole container). These are not solved by knowing the output dtype.

**Decision:** no exception types or general effect system in the initial type language. If necessary, cast and function contracts can later carry metadata about partiality, lossiness and failure handling. Such metadata can eventually inform optimizer rules that might change which errors are observable.

## 7. Literals: a small but important boundary

The core resolver accepts concrete input dtypes. This is intentionally simpler than the full problem of assigning dtypes to expression operands.

Consider:

```python
pl.col("x") + 1
pl.col("x") + 10000000000
pl.col("x") + pl.lit(1, dtype=pl.Int64)
```

If `x` has dtype Int8, the untyped literal `1` may be materializable in Int8, whereas `10000000000` cannot be. The explicitly typed literal has already made a type choice. The three expressions must not necessarily be collapsed to the same input dtype tuple before resolution.

**Why is this not just implicit coercion?** An unmaterialized literal does not yet have a chosen concrete dtype. Choosing one is different from converting an existing typed value. This distinction lets us preserve contextual literal behavior without introducing generic coercion into overload matching.

Two reasonable designs are still open:

1. A separate literal materialization stage using operation-specific policies, followed by ordinary resolution on concrete dtypes.
2. A small input descriptor that distinguishes concrete dtypes from known unmaterialized literal values, with the operation resolving them explicitly before or during signature matching.

The second option might resemble:

```text
Argument = Typed(DataType) | UnmaterializedLiteral(LiteralValue)
```

The exact representation depends on the existing Polars literal machinery, including how values and categories are preserved. We should not invent another general unknown type to solve this problem.

We agreed to begin with the concrete-dtype core. The recent literal-related issue leads suggest that literal materialization should be an early extension once the core is established, not deferred until planner integration. In particular, a shadow checker that receives only post-coercion operands cannot independently validate the original operation's full typing policy.

## 8. No runtime-unknown types initially

There are different situations that are easy to conflate:

| Situation | Appropriate treatment |
|---|---|
| Signature not implemented yet | Return `Unsupported` from the prototype. |
| Operation statically invalid | Return a type error where the rule establishes invalidity. |
| Concrete dtype unavailable to the prototype | Return an unsupported/unresolved-input diagnostic. |
| Generic variable in a signature | Bind it from inputs or static arguments during resolution. |
| UDF declares a concrete output dtype | Can be treated as an opaque operation with an explicit type contract. |
| UDF output dtype only known at runtime | Outside initial scope. |

The prototype will run independently of existing inference, so incompleteness does not force us to invent a type denoting "we do not know yet". An unsupported operation does not change the existing execution path.

An unknown type inside the type universe would immediately raise difficult questions: what does equality mean for `Unknown`? Is `List<Unknown>` compatible with `List<Int32>`? Can constraints be undecidable? Should overload resolution defer decisions or compute partial results? Can a plan proceed without a concrete dtype? These are important problems only if we decide to support genuinely incomplete type information.

**Decision:** do not require support for UDFs lacking a declared output dtype. Do not model partially resolved nested dtypes or three-valued constraints in the first checker. Every successful resolution produces a fully concrete dtype. Existing `DataType` variants with unresolved metadata, if any, are not automatically valid members of this concrete universe.

Typed UDFs can later expose an opaque contract such as `udf(A; return_dtype=R) -> R`; runtime validation is separate. This does not require understanding Python or proving the body correct. Even typed UDF support is not necessary to establish the core prototype's viability.

We have not decided whether runtime-dependent schemas should eventually be supported by the lazy planner. Excluding them from the new prototype neither removes current APIs nor settles that broader question.

## 9. Relationship to existing Polars abstractions

We should avoid replacing existing abstractions merely to implement the prototype.

| Abstraction | Proposed role |
|---|---|
| `DataType` | Concrete logical dtype, where fully resolved. |
| Generic signature representation | Patterns, bound parameters, constraints and return-type computations; not a runtime dtype. |
| `Scalar`, `AnyValue` | Runtime value representations. |
| `Series`, `Column` | Runtime sequences/column representations, independent of static expression shape. |
| `LiteralValue` | Literal input information; potentially already typed or awaiting materialization. |
| `Expr` | Expression syntax, potentially requiring expansion or resolution. |
| Expression IR (`AExpr` or successor) | Possible eventual consumer of resolved type/shape contracts. |
| `DataTypeExpr` and type-directed expansion | Existing or future ways for users to compute with dtypes at planning time. |

This mapping is conceptual, not a requirement to change those Rust types. Exact integration points should follow codebase inspection. For the prototype, even expression traversal is optional: an operation identifier plus inputs and parameters is enough to experiment with signature resolution.

The operation identity should ultimately be specific enough to distinguish semantically different variants; a function name alone may be insufficient. If a dtype rule depends on an aggregation or evaluation mode, the prototype must either receive that mode as explicit static information or delimit the cases it covers. It must not pretend that unrelated semantic contexts are interchangeable.

## 10. Independent validation and eventual integration

The agreed implementation strategy is shadow checking. The new specification should be developed independently of existing dtype inference and computation logic.

```text
                 operation + original input dtypes + static parameters
                          /                            \
             existing inference / execution       new specification
                       |                                 |
              planned and actual dtype             expected dtype
                          \                            /
                                  compare
```

Initially, the existing planner and engines remain authoritative. The new resolver must not change accepted inputs, inferred schemas, casts, physical execution, or user-facing behavior.

**Why independence?** If the new system delegates its rules to the existing inference implementation, agreement would prove little. Conversely, making the new checker authoritative too early would require full coverage and immediate resolution of existing semantic inconsistencies. Side-by-side comparison lets us discover discrepancies while introducing the specification incrementally.

For each operation where practical, distinguish:

- The dtype predicted by the new specification.
- The dtype inferred by the existing planner.
- The dtype actually produced by a successful computation, across relevant implementations and contexts.

A disagreement does not automatically imply that the new checker is wrong. It may expose a bug in the existing planner or kernel, or an unresolved choice about desired semantics. Record and investigate disagreements explicitly. An unimplemented signature is a coverage gap, not a static rejection; a value-dependent execution error is not proof of invalid input dtypes.

The new specification must see original operand information before implicit coercions if it is to independently reason about compatibility and promotion. Tests should also compare like-for-like output boundaries: a group-by's implicit list packaging is not necessarily part of a function's local dtype rule.

Dtype consistency is necessary but insufficient for semantic correctness. The differential harness cannot detect every lossy cast, incorrect comparison or numerical error merely by comparing result dtypes. Value-level tests and independent semantic specifications remain necessary.

Eventually, if the approach proves useful, it could supply authoritative rules for covered functions, reduce duplicated inference code, and support better diagnostics. We are not committing to the integration mechanism yet. The companion handover details the milestones and acceptance criteria for evaluating that path.

## 11. Longer-term properties, effects and user extensions

These topics motivate the separation into layers but do not expand the initial scope.

### 11.1 Determinism is not one boolean

Consider these distinct sources of variability:

| Case | Example |
|---|---|
| Inherent nondeterminism | Unseeded randomness, dependence on external mutable state. |
| Deterministic inputs but execution-order variation | Parallel floating-point reduction. |
| Underspecified result choice | Selecting any representative satisfying a contract. |
| Seeded randomness | Reproducible under the specified RNG and execution assumptions. |
| Bit-perfect reproducibility | Identical bits under a defined set of changes to execution conditions. |

A pure floating-point sum may not be bit-reproducible across partitionings. A seeded operation may depend on how work is partitioned. A result that is nondeterministic within an explicitly allowed choice is different from uncontrolled external dependence.

A future contract should distinguish these dimensions and specify the scope of any reproducibility guarantee (thread count, partitioning, engine, architecture, version, etc.). A requirement for bit-perfect results may constrain kernel selection without changing the dtype.

Other useful properties include row separability, null propagation, monotonicity, order preservation, associativity, commutativity, injectivity, purity and possible semantic errors. These are often conditional on resolved dtypes and operation parameters. Mathematical associativity does not establish associativity of a finite-precision or checked arithmetic implementation.

Properties belong to resolved operations or inferred expressions, not necessarily to the scalar dtype universe. A type-and-effect system or abstract interpretation pass may eventually provide an appropriate framework. No such formalism is required by the first resolver.

### 11.2 Extensibility

There are at least three distinct forms of possible user extension:

1. **Typed opaque runtime functions:** declare a signature and optionally a shape/property contract; the implementation remains opaque.
2. **Type-directed expression expansion:** inspect resolved dtypes at planning time and construct an ordinary expression whose typing is subsequently checked.
3. **New logical types:** associate domain semantics with a physical representation and define applicable operations, casts and compatibility rules.

For example, a nominal `Money<Currency>` type could share a decimal representation but reject addition across currencies unless a conversion is specified. Supporting this does not imply automatically inheriting all decimal operations.

The open question is how much authority user-provided contracts should have, particularly for optimizer transformations. An output dtype contract can be validated at runtime; claims about purity, determinism or associativity may be harder to verify. We should not require an extensible plugin registry or formal type-class mechanism to build the first resolver.

## 12. Design decisions at a glance

| Mechanism | Status | Why introduce it (or why not)? |
|---|---|---|
| Concrete logical dtypes | Core | Describe value domains and resolved outputs. |
| Type variables and structural patterns | Core | Avoid enumerating every recursive dtype combination. |
| Bound non-type parameters | Core where needed | Express array widths, decimal metadata, field sequences and domains. |
| Equality and concrete predicates | Core | Enforce actual requirements, including equal widths and heterogeneous compatibility. |
| Forward type-level computations | Core | Derive output precision, array width, selected field type, etc. |
| Static function parameters | Core | Type operations such as `struct.field`, casts and `strptime`. |
| Input/static-parameter-directed overloads | Core as needed | Express different operation rules for different domains. |
| Reusable recursive type functions | Early extension / encouraged | Avoid duplicating structural casting and arithmetic rules. |
| Literal materialization | Early extension | Preserve meaningful information not present in concrete dtypes. |
| Global implicit coercion | Not required | Heterogeneous signatures and explicit operation-specific policies suffice. |
| Universal subtype or promotion lattice | Not required | Compatibility is operation-specific; many type pairs lack a meaningful common type. |
| Return-type-directed overload selection | Excluded | Explicit parameters suffice; avoid contextual inference and semantic ambiguity. |
| Runtime-unknown types | Deferred | Shadow checking avoids the need for incomplete-type reasoning. |
| Generic symbolic constraint solving | Excluded | Inputs and parameters are concrete; match, check and compute forward. |
| Static scalar/sequence typing | Later | Needed for broadcasting, grouping and windows, but distinct from local dtype typing. |
| Symbolic sequence lengths | Deferred; no current need | Runtime height is not an intrinsic dtype parameter. |
| Exception and fallibility types | Not required | Failure behavior is a computation contract, not a scalar value type. |
| Formal properties/effects | Later | Useful for optimizer guarantees, but not necessary for dtype resolution. |
| Independent shadow checker | Core | Evaluate the specification without altering existing Polars behavior. |

### 12.1 Explicitly open questions

- Exact syntax and representation: declarative patterns, Rust type functions, a DSL, or a combination.
- Which operations need overloads versus a single programmable rule; how to express overlap and precedence.
- Logical equality and parameter identity for temporal, enum, categorical and extension types; whether categories are primarily logical domains or storage representations.
- Exact operation-specific promotion, casting, decimal, temporal and comparison policies; these must be established separately from the design of the type language.
- Literal representation, materialization defaults and the interface between literal resolution and ordinary signature matching.
- Whether and how to represent runtime-dependent types and more refined nullability in the future.
- The minimal shape model after dtype typing, and the exact boundary between operation parameters and contextual typing.
- How user-defined logical types, functions and trusted semantic guarantees should be represented.
- What planner, IR and kernel interfaces should eventually consume the specification.

The prototype branch is a place to investigate these implementation choices, not evidence that they have already been resolved. It should remain possible to revise the design in light of actual implementation experience.

## 13. Evidence and research leads

The previous issue-tracker investigation identified candidate examples for several design pressures. These links are retained as research leads rather than independently verified descriptions of current behavior. Confirm their titles, status, patches and relevance against the current checkout as part of the handover's research phase.

| Design pressure | Candidate Polars issues / PRs |
|---|---|
| Prior signature work | [#23883](https://github.com/pola-rs/polars/issues/23883) |
| Inference vs execution, including literals and decimals | [#31386](https://github.com/pola-rs/polars/issues/31386), [#30158](https://github.com/pola-rs/polars/pull/30158), [#29122](https://github.com/pola-rs/polars/pull/29122) |
| Exact heterogeneous comparison, membership and lookup | [#29486](https://github.com/pola-rs/polars/pull/29486), [#29487](https://github.com/pola-rs/polars/pull/29487), [#31194](https://github.com/pola-rs/polars/issues/31194) |
| Structural typing and casting | [#29261](https://github.com/pola-rs/polars/pull/29261), [#28587](https://github.com/pola-rs/polars/issues/28587) |
| Aggregation output types and context | [#30262](https://github.com/pola-rs/polars/pull/30262), [#30433](https://github.com/pola-rs/polars/pull/30433), [#30942](https://github.com/pola-rs/polars/pull/30942) |
| Scalar arguments and broadcasting | [#30914](https://github.com/pola-rs/polars/pull/30914), [#30970](https://github.com/pola-rs/polars/issues/30970) |
| UDF output inference | [#31401](https://github.com/pola-rs/polars/issues/31401) |
| Type-directed expansion and properties | [#29547](https://github.com/pola-rs/polars/pull/29547), [#29428](https://github.com/pola-rs/polars/pull/29428) |

The companion handover contains a broader set of leads and instructions for the evidence collection. The design rationale does not depend on assuming that every reported bug remains present. Even a fixed discrepancy can be a valuable regression test and demonstrate why a particular abstraction is needed.

## 14. Guiding principle

The simplest useful system is not a complete formalization of Polars' expression language. It is a forward-directed specification of operations over concrete logical dtypes and static parameters, using only the machinery required to express their relationships.

Introduce a mechanism when an actual operation needs it. Keep value semantics, execution shape and optimizer properties distinguishable from dtype inference. Make incomplete coverage explicit rather than weakening the type contract. Verify the specification against existing inference and computation before allowing it to change behavior.

If that foundation proves useful, it can grow into a richer expression type and operation contract system. It need not start as one.
