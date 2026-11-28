# Contributing to Cache-Linux

We love your input! We want to make contributing to `cache-linux` as easy and transparent as possible, whether it's:

- Reporting a bug
- Discussing the current state of the code
- Submitting a fix
- Proposing new features
- Becoming a maintainer

## Development Workflow

1. Fork the repo and create your branch from `master`.
2. Ensure all unit tests pass:
   ```bash
   cargo test
   ```
3. Format your code and ensure clippy passes with zero warnings:
   ```bash
   cargo fmt --check
   cargo clippy -- -D warnings
   ```
4. Issue that pull request!

## Code Guidelines

- **Zero-Allocation in Hot Loops:** The telemetry acquisition loop (`/proc` and Mach/Win32 calls) must remain zero-allocation on steady-state.
- **Safety First:** Actuators must always respect the `SafeAutoTune` guardrails (PSI ceiling, anti-thrashing cooldown, OOM barrier).
- **Quantile Predictions:** Any changes to neural architectures must preserve monotonic quantile bounds: $P_{10} \le P_{50} \le P_{90}$.

## License

By contributing, you agree that your contributions will be licensed under its dual MIT and Apache-2.0 licenses.
