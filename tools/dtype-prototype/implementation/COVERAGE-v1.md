# Typed family coverage and decision ledger, v1

This ledger records forward rules in the experimental native checker, not public Polars semantics.
Its reference is the T2+T3 snapshot on `840f65fb23`, plus the [T5 fixtures](../check_families.py).
The key is **(operation variant, frontend, operand family, static parameters, feature set)**. All
rows below use **Polars expressions, typed original operands, root select**, unless stated
otherwise. The private Python adapter supplies the native operation and logical dtypes directly;
these fixtures do not establish that an observer mapped an operation.

**Status:** _tested_ means an independent expected dtype was compared with the native rule, plan and
collected non-null data. _Invalid_ means the experimental contract positively rejects a specific
combination; it does not say when the engine rejects it. _Gap_ means unimplemented; absence of a
kernel is not an invalidity rule. All implemented rules here are **experimental**.
**Maintainer-approved: none recorded.** Revisit this ledger on approval or when an observation
changes; don't turn an execution error into a new type rule or suppress a new discrepancy.

| Operation / static parameters         | Operand family                                                                | Features / frontend boundary                                             | Status and falsifier                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| ------------------------------------- | ----------------------------------------------------------------------------- | ------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `add`                                 | `Decimal(p,s)` and `Int64`, either order                                      | decimal                                                                  | Tested: `Decimal(38,s)` even when `p=3`. Precision 38 tested at scales 0 and 38. `(10^38−1) + 1` is typed and planned; collection overflows. `(10^38−1) + (−1)` with the **same dtypes** succeeds.                                                                                                                                                                                                                                                    |
| `coalesce` / two operands             | `Decimal(p,s)`, `Decimal(q,t)`                                                | decimal                                                                  | Tested: `u=max(s,t)`, result `Decimal(min(38,max(p−s,q−t)+u),u)`. `(5,2)/(6,3)` gives `(6,3)`, not arithmetic precision 38; `(7,2)/(3,3)` needs precision 8. This operation aligns values; the precision cap does not guarantee every value will fit.                                                                                                                                                                                                 |
| `add`, `sub`                          | `Datetime` and `Duration`; addition either order, subtraction timestamp first | datetime + duration, naive or UTC (rt32 has timezones)                   | Tested: coarser of the two units, retaining the timestamp's zone. `ms/us` and `us/ms` both give `ms`; `ns/us` gives `us`, `ns/ns` preserves nanoseconds.                                                                                                                                                                                                                                                                                              |
| `sub`                                 | `Duration(us)` − `Datetime(ms,UTC)`                                           | same                                                                     | Invalid: an instant is not an interval to subtract from a duration. Plans `Datetime(ms,UTC)`, but collection rejects `sub`. Early rejection is **not** implemented by the planner.                                                                                                                                                                                                                                                                    |
| `eq` (ordinary equality only)         | `Enum`/`Enum`, `Categorical`/`Categorical`                                    | categorical                                                              | Tested: Boolean for the same logical domain. Invalid for differing domains in this contract. The native equality relation uses interned domain identity (ordered labels for Enum; name, namespace and physical type for Categories), **not** row codes or merely the storage width. Reordered Enum labels and different category names can have identical row codes; plan Boolean, collect `SchemaError`. No decision to move that error to planning. |
| `cast` / target + `strict=true,false` | `List(Struct{n:String})` → `List(Struct{n:Int64})`                            | struct                                                                   | Tested: target dtype; valid strings parse. In the same shape, `"bad"` makes strict collection fail, permissive collection sets only that leaf to null. Empty lists and null lists are preserved.                                                                                                                                                                                                                                                      |
| `cast` / target + `strict=true,false` | nested structs with integer leaves, changed order or missing names            | struct                                                                   | [Existing cases](../check_structural.py): permissive matches by name, fills missing target fields with null. Invalid for strict mismatched ordered fields; populated data plans target then fails at collect, [empty/all-null controls](../check_boundaries.py) can succeed (#28587). The target alone is not proof of legality.                                                                                                                      |
| `map.get` / no default                | `Map(Int8,V)`, `Int64`                                                        | native spec `dtype-map`; private adapter bridges a concrete Map receiver | Tested: projects `V`. With key 44, needle 44 hits, 300 misses (must not wrap to 44). Null map and empty map return null. Exact representability is a value question; never cast or scan the Map to type this call.                                                                                                                                                                                                                                    |

### Gaps and feature boundaries

- **Numeric:** decimal add with other numeric partners or two decimals, decimal array leaves,
  arbitrary-length or mixed-family coalesce, and conditionals are not established by these rules.
  The existing T3 integer-array add domain stays unchanged.
- **Temporal/domains:** non-UTC zones, two-timestamp subtraction, DST/calendar offsets, mixed
  Enum/String/Categorical comparison, ordering, and domain-bearing repeated bindings in `concat_arr`
  remain gaps. A named zone is not equivalent to a naive timestamp. Supporting `eq` does not add
  support for arbitrary nested Enum metadata in existing rules.
- **Containers:** the Map rule does not cover other key/needle pairs, literal needles, defaults,
  nested Map results, or `contains_key`. `V` must be in the original concrete metadata domain. With
  the native feature off, `map.get` has no rule. Only the private adapter decodes concrete top-level
  Maps for this operation. No shared `pyo3-polars` conversion changed.
- **SQL frontend:** all rows above are **unimplemented as SQL contracts**. None of the fixtures
  exercises SQL lowering, SQL decimal result policies or SQL literal typing. Arrow/Parquet physical
  representation likewise is not a typing frontend for Map expressions.
- **Literal frontend/origin:** unmaterialized literals are not typed columns. See
  [T4](milestones/T4.md) for literal-specific decisions. No claim for Variant/union, UDFs, group or
  window packaging, or a feature-reduced engine that lacks the corresponding kernel.

### Existing contract slices

For the same expression frontend, the [T2](milestones/T2.md) and [T3](milestones/T3.md) recaps
remain the evidence for `arr.dot` (fixed equal widths, selected numeric elements), `concat_arr`
(equal logical elements, checked widths), `list.to_array(width)`, `struct.field(name)`, `list.get`
(integral index), `cov` (float pairs), `truediv` (selected float/decimal pairs), binary integer
`concat_list`, numeric `list.contains`, and scalar/equal-width array integer `add`. Array, decimal,
and struct metadata are enabled in the base spec crate. Their unsupported combinations and known
plan/collection discrepancies have not been reclassified by T5.

**Evidence behind the decisions:** compare `test_decimal_integer_ops_mixed_scale`,
`test_decimal_supertype_keeps_integer_digits`, `test_tz_datetime_duration_arithm_5221`,
`test_different_enum_comparison_order` (ordering, not proof about `eq`),
`test_map_get_narrows_a_wider_integer_key`, and `test_struct_cast_strict_field_mismatch_28587` in
`py-polars/tests/unit/datatypes/`. See the
[2.0 migration notes](../../../docs/source/releases/upgrade/2.md) on exact Map lookup, strict
ordered struct casts, and SQL-specific decimal operations.
