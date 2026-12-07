# C2 — String expression contracts

The shadow resolver matches the original `StringFunction` exhaustively, with the same feature gates
as the DSL. An arm is not a claim that every operand domain is covered. The resolver does not ask
the production planner for an output dtype or execute kernels. Normal execution is unchanged. The
observer walks the original operands and only allocates split/capture fields and report metadata
when shadowing is enabled.

| Variants                                                                                                                                                       | Contract covered                                                                                                                                                         | Outstanding domains                                                                                                                            |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `Lowercase`, `Uppercase`, `Titlecase`, `Normalize`, `Reverse`, `EscapeRegex`, `HexEncode`, `Base64Encode`, `HexDecode`, `Base64Decode`, `LenBytes`, `LenChars` | String receiver; fixed String, Binary or UInt32 result                                                                                                                   | No implicit receiver cast                                                                                                                      |
| `ToCodePoint`, `FromCodePoint`                                                                                                                                 | String or Null to UInt32; integer or Null to String                                                                                                                      | Invalid Unicode scalar values are execution errors                                                                                             |
| `StartsWith`, `EndsWith`, `Contains`, `Find`, `Extract`, `Replace`                                                                                             | String receiver; String, Null, Boolean and primitive numeric arguments in the common String coercion domain                                                              | Other coercion inputs, including logical, binary and nested dtypes; regex compilation, broadcasting and replacement limits are not dtype rules |
| `StripPrefix`, `StripSuffix`, `CountMatches`, `ExtractAll`, `Split`, `SplitRegex`, `JsonPathMatch`                                                             | Strict String operands with fixed result types                                                                                                                           | Pattern/path validity and broadcasting are execution constraints                                                                               |
| `StripChars`, `StripCharsStart`, `StripCharsEnd`                                                                                                               | Strict String receiver; String pattern or Null whitespace sentinel                                                                                                       | No implicit pattern cast                                                                                                                       |
| `PadStart`, `PadEnd`, `ZFill`, `Slice`, `Head`, `Tail`, `ToInteger`                                                                                            | String receiver; integer, String, Boolean or Null cast operands; integer parsing uses requested integer target or Int64                                                  | Other integer cast sources (including float, decimal and logical dtypes); sign, width/range and radix validity are value checks                |
| `ContainsAny`, `ExtractMany`, `FindMany`, `ReplaceMany`                                                                                                        | String receiver and List(String) patterns/replacements                                                                                                                   | List cardinality, per-row support and matching algorithm limits are execution constraints, not inferred from List dtype                        |
| `SplitExact`, `SplitN`, `ExtractGroups`                                                                                                                        | Ordered String struct fields from split count (`n + 1` vs. `n`) or regex capture names and indices                                                                       | The observer does not model row shapes; capture typing ignores the DSL's cached output dtype                                                   |
| `ToDecimal`                                                                                                                                                    | Decimal(38, scale) with a valid scale                                                                                                                                    | Parse failures and decimal value range are execution checks                                                                                    |
| `Strptime`                                                                                                                                                     | Literal enabled Date, Time or Datetime target; Datetime derives UTC for an explicit offset format without an explicit zone                                               | Nonliteral target expressions; unavailable target features; inferred format and ambiguous-time values are not oracle inputs                    |
| `JsonDecode`                                                                                                                                                   | Literal JSON target with primitive, temporal, decimal, list, array or struct fields                                                                                      | Nonliteral target expressions; binary, map and nominal targets are not independently modeled                                                   |
| `Format`, `ConcatHorizontal`, `ConcatVertical`                                                                                                                 | Plain concatenation/string formatting of String, Null, Boolean and primitive numeric operands; `Format` also checks explicit format codes with the shared format grammar | Other string cast domains, observer expansion of wildcards/selectors, and broadcast/format value errors                                        |

### Source-traced planner/kernel discrepancy

```python
import polars as pl

q = pl.LazyFrame({"x": [1]}).select(pl.col("x").str.len_chars())
q.collect_schema()  # planner advertises {"x": UInt32}
q.collect()         # execution rejects the Int64 receiver
```

`IRStringFunction::get_field` assigns `UInt32` without validating the receiver;
`dispatch::strings::len_chars` requires `Column::str()`. The independent contract rejects operand 0.
Cleanup: have the planner validate the String receiver at the typing boundary, after applying any
operation-specific coercion rules. Do not copy the planner's permissive result into the shadow rule.
The repro is not part of the strict focused tests; it is a candidate for the discrepancy report.

### Validation

`check_shadow_string.py` uses hand-expected values and exact metadata for real lazy queries: Unicode
length vs. offsets, pattern casts/operands, multi-pattern lists, format specifiers, split and
capture field order, binary decoding, radix and decimal targets, nested JSON, and timezone-aware
parsing. A dynamic JSON target explicitly requires an `Unsupported` shadow result despite an
executable query. Native build and query execution require the parent thread's integrated shadow
runtime.
