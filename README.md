# sn46-providers

The compiled-in provider table: where each provider is, what it is called there, and what it accepts. Never configuration.

Split out of `sn46-miner-proxy` with its history (ADR 0023); the services pin it by git revision.

Checks: `../../scripts/check-rust-quality.py --root <this clone>` from the v2 workspace (fmt, house rules, clippy, tests, canary build, nested builds). House style: sn46-shared's `STYLE.md`.
