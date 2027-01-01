# Contributing to Quantopsy

Start with the [offline viewer](docs/launch/index.html). Pick one task and ask
whether a reader can explain the decision from the numbers on screen. Small
improvements to a single interaction, example or error message are welcome.

## Choose a contribution

| Area | A useful first change | Check before opening a PR |
| --- | --- | --- |
| Documentation | Explain a refused file with a tiny example | Match the flags in [cli.py](quantopsy/cli.py) |
| Offline viewer | Improve keyboard or mobile navigation | Inspect both candidates and every cell with networking disabled |
| GGUF | Add a minimal, independently encoded example for an ambiguous span | Link the pinned format contract and describe the expected refusal |
| Research | Propose an experiment with a falsifiable prediction | State the controls, exact regression limits, resource ceiling and stopping rule before results exist |

Read [AGENTS.md](AGENTS.md), the [product contract](docs/spec.md) and
[test inventory](tests/README.md) before touching code or proposing execution.
Discuss new dependencies, CI jobs, direct model execution, new file formats and
changes to the evidence rules with the maintainer first. The CLI stays offline
and standard-library only. Preserve existing profile defaults and explicit user
selection. Keep every original study and negative outcome intact.

## Work locally

1. Fork the repository, clone your fork and create a topic branch from current `main`.
2. Make one reviewable change. Keep weight files, prompts, vectors, credentials,
   device paths and downstream logs out of commits and screenshots. Create small
   synthetic examples instead.
3. Run the lightweight checks below from the repository root with Python 3.11+.
   They inspect the source and retained report only.

```sh
git diff --check
python3 -c 'import ast,pathlib; [ast.parse(p.read_text(encoding="utf-8"), filename=str(p)) for p in pathlib.Path("quantopsy").glob("*.py")]'
python3 docs/launch/check_data.py
```

For viewer changes open `docs/launch/index.html` at desktop and mobile widths.
Use Tab and Enter to compare Paint accuracy between profiles. Check Scarf against
the two-point limit. Verify that neither candidate passes and that each recovery
count stays constant when you select a different task.

Existing observations and inference studies are closed. Do not replay them.
For new fixture, CLI or engine tests, propose the smallest changed scope under
the repository's [execution rules](AGENTS.md). Include input ownership, storage
preflight, allowed network access, timeout and cleanup. An approved external
scorer stays separate from the product runtime.

## Submit a pull request

Describe the user problem, expected result, implementation, checks actually run,
and any gaps. For a changed decision, include a minimal synthetic record and
show both directions of the boundary. For a new study, separate the proposed
protocol from execution. Report incomplete cases, resource use and regressions,
including ones that contradict the hypothesis. A green process exit alone
does not establish recovery.

Contributions to this project use the existing [MIT license](LICENSE).
Only include material you can license. Weight files and third-party datasets
have separate terms and should remain outside the repository.
