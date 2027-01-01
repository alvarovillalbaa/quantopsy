# Five decisions you can make with Quantopsy

Each example points to an observed result. The linked records let you follow the decision without downloading model weights or running a new experiment. For a new pair, supply licensed local files and choose fresh output names. The [full commands](../../README.md#use-from-source) assume Python 3.11+ on macOS or Linux.

## 1. Check whether a model labelled Q4 is actually supported

A model engineer wants to evaluate a 15M GGUF file. Run `python3 -m quantopsy inspect model.gguf` on your own file and read the reported tensor types or refusal. In the [recorded inspection](../results/2026/11-07/public-gguf-observation-attempt-2.md) a Q4-labelled file contained 43 Q4_0 tensors, 13 F32 tensors and a Q8_0 output head. The default profile refused it.

**Decision.** If the Q8_0 tensor can remain opaque, inspect with explicit `--profile v2`. This still cannot decode that tensor or use it as a repair target. The original observation stays closed.

## 2. Scope a repair before spending disk space

A developer needs a new model with just the first attention query matrix restored. Read the [compatibility result](../results/2026/11-07/gguf-compat-v2-attempt-1.md). Its matrix had a matching F32 source, so v2 applied. With your own compatible inputs and [provenance](../../examples/provenance.example.json), create a plan.

```sh
python3 -m quantopsy plan ref.gguf q4.gguf --profile v2 \
  --tensor blk.0.attn_q.weight --max-added-bytes 1048576 \
  --provenance local-provenance.json --output attention-plan.json
```

Check the selected name, hashes, byte delta and available disk before writing a separate bundle. The recorded candidate was 19,362,432 bytes. Its verified bytes justify taking it to evaluation. They say nothing about task accuracy.

## 3. Find out which task benefited from a larger embedding

Open the [viewer](index.html) locally. Choose **42 matrices** and the **Paint / Accuracy** cell. Both the baseline and this candidate score 31.82%. Switch to **+ input embedding** without changing cells. The candidate reaches the 36.36% reference and recovers that loss.

**Decision.** The added 31.68 MB helped this case under the fixed settings. The evidence covers one model and one exact intervention. Check the other tasks before accepting the size increase.

## 4. Stop a release that looks successful in aggregate

Select **+ input embedding** and **Scarf / Accuracy**. Compare the 56.25% quantized score with the 54.17% restored score. Expand the exact values. A two-point limit catches the decline even though the restored result matches the reference. Puzzle, Hat and Bridge also have out-of-bound cases.

**Decision.** Keep the quantized baseline as the comparison control and reject promotion. A pipeline consuming [behavior records](../behavior.md) must read `acceptance.supplied_recovery_records_pass`. Exit code 0 only means a report was written.

## 5. Audit a public benchmark claim without rerunning inference

A reviewer sees 10/11 recovered in the [first study](../results/2026/11-08/behavioral-inference-attempt-2.md) and 12/12 in the [follow-up](../results/2026/11-13/embedding-study-v2-attempt-1.md). Read the [protocol](../studies/embedding-v2.json) and check the task identities. The studies used different story sets. Within the follow-up, both candidates used the same target tokens and thresholds.

```sh
python3 docs/launch/check_data.py
```

**Decision.** Report 9/12 versus 12/12 on the shared follow-up set, with four excessive regressions each. The command checks the viewer's transcription against the archived report. The [independent audit](../results/2026/11-13/embedding-study-v2-audit-4.json) covers the original arithmetic and execution record.
