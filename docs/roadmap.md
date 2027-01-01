# Quantopsy and Model Autopsy

**Proposed product plan · 1 January 2027 · one repository**

A developer with a laptop and a private task suite should be able to answer two questions. Which local variant meets my quality, memory and latency constraints? If the smaller one fails, which behaviors changed, and which explicit intervention is worth evaluating next?

## One name and one evidence model

Keep `alvarovillalbaa/quantopsy`, the `quantopsy` module, existing subcommands and versioned records. Use **Model Autopsy** as the proposed report view for any paired model change. Quantization remains the first supported intervention and the only one with a weight restoration path. The current [product contract](spec.md) and [behavior contract](behavior.md) still govern released behavior.

Both features need aligned tasks, artifact identity, a baseline, observed deltas, regression thresholds and an inspectable result. A second repository would duplicate these contracts. Independent backends can produce records without entering the core. Reconsider a rename after two non-quantization workflows have repeat users. First inventory downstream imports, AI Lab references, registry names, repository links, old commands and data readers. A later proposal must preserve aliases, redirects, parser fixtures and rollback. This plan changes no package names.

## Starting evidence

| Available now | Boundary |
| --- | --- |
| [GGUF inspection, diagnostics, probes, plans and restoration](format.md) | Bounded GGUF v3 subset. The 8 GiB input limit excludes many large checkpoints. Explicit Q4_0 selection only. |
| [Supplied behavior records](behavior.md) | The comparator consumes data. An external scorer must establish execution. |
| [First study](results/2026/11-08/behavioral-inference-attempt-2.md) | 10/11 qualifying losses recovered, four excessive regressions, negative. |
| [Embedding study](results/2026/11-13/embedding-study-v2-attempt-1.md) | 9/12 versus 12/12 with four excessive regressions each. Both candidates failed. |
| [Offline viewer](launch/index.html) | The 32 task/metric decisions come from that second experiment. File size is distinct from runtime peak memory. |

Keep both protocols closed. Reuse their public evidence for teaching and format validation. Every new experimental claim needs new predeclared inputs, criteria and a held-out evaluation.

## User journey

1. **Declare the workload.** Select local task files and metrics, mandatory checks, a separate exploration split and a locked holdout. Example constraints could be at least 98% valid tool arguments, p95 first output under two seconds and peak memory below 12 GiB. Those are illustrative user choices.
2. **Inventory artifacts.** Record digest, byte size, format, declared license and parent revision. Mark unsupported operations explicitly. File size alone cannot establish that a model fits in RAM.
3. **Collect observations.** Start with imported records. Optional external adapters can later measure local engines in an isolated process under explicit resource limits. Keep prompts, weights, vectors and generated responses local by default.
4. **Compare like with like.** Show paired gains, losses and ties per task. Separate memory, throughput, first output and quality. Surface incomplete runs and incomparable measurements.
5. **Choose or decline.** Filter candidates by required checks, then list the non-dominated choices. Ask the user to select among remaining tradeoffs. If none qualify, explain the first failed condition for each.
6. **Inspect an intervention.** Show task differences alongside compatible numerical diagnostics. The operator explicitly chooses a tensor and byte budget. Write a new candidate bundle, verify it, then evaluate on fresh held-out tasks before recommending anything.
7. **Share selectively.** Preview the exact fields in an aggregate report and export offline HTML plus machine-readable JSON. Keep sensitive task names, raw examples, local paths and stable device identifiers out by default.

## Engineering sequence

The schedule below assumes one maintainer working part-time. Each row is a proposed independently reviewable PR. Start the next dependent step only when the previous evidence is ready. Hardware validation and new runs depend on access and review, so these are planning windows.

| PR / window | Deliverable | Acceptance and dependency |
| --- | --- | --- |
| Q01 · week 1 | Offline evidence viewer, walkthrough, contribution path | 32 saved cases match archived bytes. Desktop and mobile show both negative decisions. No network. |
| Q02 · weeks 1–2 | New, separately versioned comparison manifest and JSON examples | Validate units, direction, role IDs and unique task order. Reject mismatched digests, extra keys, invalid decimals, partial coverage and incompatible units for ranking. Existing v1 imports remain byte compatible. |
| Q03 · weeks 2–3 | Personal task packs and Open Evals import | Round-trip authored JSON, tool-call and exact-answer tasks. Keep unknown metrics visible and unranked. Invalid exports explain which field failed. No direct database access. Depends on Q02. |
| Q04 · weeks 3–4 | Report generator and candidate filter over saved observations | Deterministic output under input reordering. Simulated tests cover ties, every candidate over budget, missing memory, split overlap and incomplete trials. Support a clean empty result. Depends on Q02–03. |
| Q05 · weeks 4–5 | External adapter proposal and dry-run plan for llama.cpp | Freeze executable, tokenizer, chat template, context, batch, seed, threads, cache state, timeout and memory ceiling. Show expected work and bytes. Review before execution. Depends on Q02. |
| Q06 · weeks 5–7 | First approved hardware runs and platform receipts | Separate per-host records for CPU and Apple silicon where available. Verify cancellation, error output, cache isolation, cleanup and baseline repeatability. Do not extrapolate to untested platforms. Depends on Q05. |
| Q07 · weeks 7–8 | Model Autopsy report with task-level differences and export | Compare two same-family variants with a third optional intervention. Drill down to each recorded limit. Pass redaction fixtures and offline checks. Present unknown timing/memory as unavailable. Depends on Q04, Q06 for hardware claims. |
| Q08 · weeks 8–10 | Prospective selective-restoration study | Predeclare the question, tensor sets, budget, controls, split, sample size and rejection rules. Keep every attempted outcome. Document a negative result if the candidate fails. Depends on Q07 and a separate approved execution scope. |
| Q09 · weeks 10–11 | Adapter for a second local engine and second intervention | Validate an MLX or Ollama export with pinned versions, then compare a base and tuned checkpoint using common task outcomes. Disable GGUF-specific repair on incompatible inputs. Depends on Q02 and Q07. |
| Q10 · week 12 | Reproducible public comparison pack and release candidate | Clean install on declared platforms, sample data rights, version manifest, changelog, uninstall steps and offline report. Require independent reproductions or clearly mark an experimental build. |

## Contracts and boundaries

| Proposed record | Minimum information | Failure behavior |
| --- | --- | --- |
| Study | Version, immutable suite and split hashes, target checks, metric definitions, tolerances, work budget and roles | Any changed holdout or threshold creates a new study. |
| Variant | Parent revision, artifact digest and size, transformation history, tokenizer and template versions, quantization and adapter identities | Unknown lineage disables attribution. A supported observation can still be displayed. |
| Run | Study and variant IDs, scorer revision, machine class, memory accounting method, runtime flags, warmup policy, repeat ID, completion and failures | Incomplete measurements cannot qualify as passing. |
| Task observation | Stable local case ID, scorer, outcome, units, timing definition, generated token count and optional local detail pointer | Duplicate IDs, unavailable units and inconsistent coverage block the affected comparison. |
| Shareable report | Explicit whitelist of aggregates, denominator, missing cases, uncertainty, anonymized environment, report version and evidence level | Default to local preview. Exclude raw text, paths, unique identifiers and small sensitive slices. |

Keep the existing Python runtime offline. Implement comparison, validation and reporting as data-only modules. Keep backend dependencies, model downloads, user-supplied executable code and GPU processes outside the core. Reuse [Open Evals](https://github.com/alvarovillalbaa/open-evals) for task definitions where mappings are exact and [AI Lab](https://github.com/alvarovillalbaa/ai-lab) for multi-project studies. Avoid a hard runtime dependency on either repository.

## What makes a comparison defensible

- **Behavior.** Freeze exact outcomes for deterministic tasks. For sampled generation, predeclare seed schedules and repeats. Pair cases before aggregation. Show new failures even when average quality rises. Keep extraction, tool-call validity, task completion and safety constraints separate.
- **Uncertainty.** For paired task deltas, bootstrap over independent tasks or task families with a fixed seed and disclosed sample size. Show an interval and the count of discordant cases. Treat the eight-story study as descriptive. Decide sample size for future promotion studies from a minimum meaningful effect and pilot variability before opening holdout data.
- **Comparability.** Use token likelihood only with matching tokenization and target alignment. Across different tokenizers compare task outcomes and wall time, reporting token throughput separately. Keep cache, batch, device, model revision and decoding changes visible. A comparison with multiple changed factors is descriptive.
- **Resources.** Time first nonempty output separately from end-to-end duration. Measure cold and warm runs in separate groups, publish repeat counts and decline tail estimates when samples are inadequate. Distinguish process RSS, accelerator allocation and unified memory. Avoid adding overlapping counters. Preserve crashes and out-of-memory attempts.
- **Attribution.** A task delta indicates where to investigate. To attribute an effect, predeclare a matched intervention with one changed factor, unchanged controls and a fresh evaluation. Rank diagnostic hypotheses separately from observed causal evidence.
- **Release.** Reject a candidate that violates any mandatory regression limit. Keep baseline references and all prior studies immutable. Mark cases without a qualifying loss as such. Never infer task recovery from repaired bytes or an engine's successful exit.

## Validation, launch and ownership

**First week.** Ask five local-model users to explain the failed 12/12 example and identify a specific regression without assistance. Record only opt-in feedback. If fewer than four can do so, simplify the viewer before broadening it.

**First month.** Give ten evaluators an authored, non-sensitive task pack and the import tool. Aim for five independent imports, three reproduced reports and one contribution to a metric definition. Track setup failures by platform. Seek permission before publishing any third-party case.

**Weeks 5–12.** Publish one reproducible experiment per material release. Start with the failed restoration, then a constrained local comparison and a held-out intervention. Share the viewer and source in local-inference communities according to their posting rules. Offer a small adapter example to interested maintainers. Track visits, stars, external issues, completed independent reproductions and accepted adapters separately. A 5,000-star target is a distribution ambition, never a scientific acceptance condition.

**Stop conditions.** Pause expansion if users cannot import tasks reliably, measurements are incomparable or private fields survive export. Keep the last working reader and source installation path. Roll back a new adapter by disabling its import path while preserving historical records. If no intervention wins, release the diagnosis and retain the failed candidates' evidence.

The maintainer owns release decisions and compatibility. An independent reviewer should reproduce the arithmetic before any performance claim. The study author owns the frozen protocol, data rights, resource budget and cleanup record. A contributor can start with one [documented decision](launch/use-cases.md) or one [reviewable task](../CONTRIBUTING.md).
