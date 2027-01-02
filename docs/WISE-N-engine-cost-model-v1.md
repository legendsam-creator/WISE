# WISE Engine Cost Model v1

The adaptive reasoning controller initially uses deterministic structural cost
estimates. This module adds an optional persistent calibration layer.

## Method
- Store aggregate observations keyed by engine, task schema and a bounded
  complexity bucket.
- Update running means for measured operation counts and peak memory bytes.
- Track latency mean and sample variance using Welford's online algorithm.
- Keep raw task text and inputs out of the cost database.
- Use a configurable minimum sample count before replacing fallback estimates.
- Apply a safety factor and a two-standard-deviation latency margin.

The model is stored in SQLite and does not load all observations into RAM.
Callers must provide actual operation counts, peak memory and latency from
instrumented executions. Do not pass the controller's own estimates as if they
were measurements.

## Limitations
This is an empirical calibration helper, not hard resource enforcement. It
cannot prevent an engine from exceeding a budget after routing. The current
controller remains responsible for route selection and verified execution;
operating-system limits and runtime instrumentation are still needed for hard
caps. Calibration is local to the recorded engine/schema/complexity bucket and
should be reset or versioned when an engine implementation changes.
