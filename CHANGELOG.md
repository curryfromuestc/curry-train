# Changelog

All notable changes to curryTrain are recorded here.

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) formatting and adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

### Changed

### Deprecated

### Removed

### Fixed

### Security

## [0.2.0] - 2026-05-04

**Breaking** (allowed under pre-1.0 `0.x` bumps per `RELEASING.md`): four formerly user-invoked slash commands have been removed. Workflows that scripted `/curry-train:new-experiment`, `/curry-train:runs-diff`, `/curry-train:diagnose`, or `/curry-train:bench` will no longer match. The skills themselves still load and now activate from natural-language phrasing — see the trigger phrases in each skill's `description`.

### Changed

- Reduced the user-invoked slash-command surface to a single command, `/curry-train:init`. The other four formerly user-invoked skills (`new-experiment`, `runs-diff`, `diagnose`, `bench`) are now description-activated only. Their `description` fields list explicit trigger phrases ("compare run A and run B", "loss went to NaN", "smoke test the runtime", "scaffold a new model called X") so the router still picks them up reliably from plain English.
- Cross-references in skill bodies, agent descriptions, and both READMEs now point users at skill names plus natural-language phrasings instead of the removed commands.

### Removed

- Slash-command exposure for `new-experiment`, `runs-diff`, `diagnose`, and `bench`. Concretely: `argument-hint`, `allowed-tools`, and the slash-command H1 are dropped from those four SKILL.md files. The skills remain loaded as description-activated skills.

## [0.1.2] - 2026-05-04

### Fixed

- User-invoked SKILL.md files (`init`, `new-experiment`, `runs-diff`, `diagnose`, `bench`) declared `allowed-tools` as a comma-separated string (`Bash, Read, Write, Glob`). Claude Code's marketplace resolver expects a YAML array or a space-separated string and treated the comma form as a single unknown tool name, which prevented the skills from registering as slash commands. Switched to YAML flow-style array (`["Bash", "Read", "Write", "Glob"]`), matching the format used by every other audited marketplace plugin.
- Added `disable-model-invocation: true` to file-writing skills (`init`, `new-experiment`) so the destructive operations are only triggered by an explicit slash command, never via description-based auto-activation. Read-only skills (`bench`, `diagnose`, `runs-diff`) keep model-invocation enabled so users can also reach them through natural-language phrasing.

## [0.1.1] - 2026-05-04

### Fixed

- `marketplace.json` plugin entry used `"source": "."` (bare dot), which Claude Code reports as an unsupported source type and which prevents `/plugin install curry-train@curry-train` from succeeding. Changed to `"source": "./"` to match the working pattern used by other marketplaces.
- Added `version` and `author` fields to the marketplace plugin entry so the listing matches the format consumed by Claude Code's marketplace resolver.

## [0.1.0] - 2026-05-04

### Added

- Initial release: methodology-first deep learning training framework.
- 47 skills covering the six-stage methodology (skeleton, sanity, pre-validate, scale-up, stabilize, iterate).
- 4 specialized subagents: scaffolder, hpo-proposer, failure-diagnoser, runs-diff.
- Python template at `template/curry_train/` with three-layer architecture (Runtime / Primitive / Model).
- 14 primitive interfaces; `GradientAccumulation` and `RMSNorm` fully implemented; remaining 12 ship as documented stubs.
- Marketplace listing in `.claude-plugin/marketplace.json` for `/plugin marketplace add curryfromuestc/curry-train`.
- English (`README.md`) and Chinese (`README.zh.md`) documentation.
- Release process documentation in `RELEASING.md`.

[Unreleased]: https://github.com/curryfromuestc/curry-train/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/curryfromuestc/curry-train/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/curryfromuestc/curry-train/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/curryfromuestc/curry-train/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/curryfromuestc/curry-train/releases/tag/v0.1.0
