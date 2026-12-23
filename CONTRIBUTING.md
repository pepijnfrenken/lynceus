# Contributing to lynceus

`lynceus` is a local-first command-line analyzer that scores text for statistical similarity to modern AI-generated writing. It is a review signal, not proof of authorship.

## What fits

- Detector backends that run locally and report evidence, not just a verdict.
- Writing-quality metrics and explanations that are deterministic and auditable.
- CLI, JSON, evaluation, and documentation fixes that keep output reproducible.
- Tests for any change to scoring, thresholds, or output shape.

## What will not be merged

- Claims that detection proves authorship or can drive automatic enforcement.
- Rewrite, evasion, or humanizer features that help text bypass detection.
- Integrations that send the text being analyzed to a third-party API.
- Model weights or code with terms incompatible with MITNC-1.0.
- Changes that alter scores or output without a test or benchmark showing why.

## Reporting a bug

Open an issue with:

- lynceus version, Python version, and operating system
- exact command and detector or model used
- minimal input text, or a description if it cannot be shared
- full output including stderr, and what you expected instead

For wrong scores, include sentence-level output and, where possible, a comparison against another detector.

## Pull requests

- Run the test suite before opening a PR: `uv run python -m pytest tests/ -q`
- Byte-compile the package: `uv run python -m compileall lynceus tests`
- Keep changes scoped, and explain the behavior change and how you verified it.
- Update README or tests when user-visible behavior or output changes.

## Licence

By contributing, you agree that your contribution is licensed under the same MIT + NO CLAUDE License (MITNC-1.0) as the project (inbound = outbound). See [LICENSE](./LICENSE) and https://github.com/the-shop/mitnc.
