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

[Unreleased]: https://github.com/curryfromuestc/curry-train/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/curryfromuestc/curry-train/releases/tag/v0.1.0
