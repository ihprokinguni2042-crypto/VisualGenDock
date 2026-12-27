# Contributing to VisualGenDock

Read the [code of conduct](CODE_OF_CONDUCT.md) and use the
[security process](SECURITY.md) for sensitive reports. Review open issues
before starting a change that affects stored data or public interfaces.

1. Build a clean checkout using the [README](README.md). Create a topic branch.
2. Add a regression test. Keep unrelated formatting and dependencies out of the patch.
3. Use synthetic model headers or a small, locally licensed model. Exercise cancellation, offline startup and missing dependencies. Describe the backend and the hardware you actually tested.
4. Run the checks in [CI](.github/workflows/ci.yml) locally where possible.
   Document skipped checks, new permissions and changes to existing data.
5. Submit a focused pull request. Include reproduction steps and sanitized output.
   Update the relevant guide and changelog if behavior changes.

Prompts, model paths, generated media, source images and generation metadata must stay out of public reports and test fixtures.
Use invented examples. Review the staged diff before committing.

Submit only work you may distribute under GPL-3.0-only. Keep existing notices
and identify the upstream version and license of any new dependency.
