# ANSI-001 — Pin the Spark arithmetic contract for 1C

**Provisional. Chosen by the agent for the arithmetic experiment, not a public API.**

Use Spark 4.3.0 with ANSI and `decimalOperations.allowPrecisionLoss` enabled, as in the
[reference](../spark_reference.py). Use the analyzed dtype even when execution must fail.
Unsupported inputs, including unsigned integers, must not fall back to native Polars.

Keep overflow behavior on the operation, not the integer dtype. `Int64 + Int64` can wrap or raise
with the same output type. For exact decimal arithmetic, derive precision and scale before executing
and round ties away from zero. Casting a rounded native result would lose information. For integer
division distinguish integral operands from decimal ones: Spark checks `Int64::MIN DIV -1`, but
narrows an already computed decimal quotient to its low 64 bits. See the
[observations](../progress/01c-arithmetic.md#edge-cases).

The alternative of using native promotion, rounding or null-on-error semantics for uncovered cases
would hide missing support. Revisit before adding Spark settings, weak operands or a public
frontend. No change to the default Polars language follows from this choice.
