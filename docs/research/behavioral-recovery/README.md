# Behavioral recovery

## Questions and order

1. Which reference and quantized pair supports a matched comparison?
2. Can a candidate restore lost behavior within every regression limit?

## Hypotheses

Restoring selected tensors may recover individual losses while introducing regressions elsewhere.

## Reasoning

Weight error and linear probes cannot by themselves show how the model behaves on a task.

## Method

Preserve the [selection record](evidence/real-artifact-selection.md), [frozen protocol](evidence/behavioral-engine.md) and [behavior contract](../../behavior.md). Compare all three variants under the same gates.

## Evidence and status

The [first experiment](../../results/2026/11-08/behavioral-inference-attempt-2.md) failed its recovery criteria. Keep the negative verdict when evaluating a successor.
