# sn46-providers

The whitelist as compiled into the miner proxy: for every provider, whether it is called in this
release and, if so, everything the proxy needs to call it. Never configuration: a miner supplies
keys and a hotkey, never an endpoint, model id or limit, so a different table is a different image.

- `listing(provider)` -> `Listing::Whitelisted(Entry)` or `NotWhitelisted`; a `match` over the
  closed provider list, so a new provider cannot be added without deciding its listing.
  `WHITELISTED` lists the release's providers; `entry(provider)` is the shortcut.
- `Entry`: URL and `Auth`, the model id asked for and the one answers name, the largest body it
  takes, its output floor, how thinking is turned off (`ThinkingOff`), the request and response
  allow lists, and the starting and maximum group capacity.
- The `dev` feature adds the fake provider for local stacks only.

## Build and test

```sh
cargo test
```

`tests/table.rs` holds every whitelisted entry against the provider check records copied into
`tests/*.jsonl`; a new or changed entry needs a fresh provider check. Full house checks:
`scripts/check-rust-quality.py --root <this clone>` from the v2 workspace.

Used by `sn46-miner-proxy`; builds on `v2-sn46-wire`. Decisions: ADR 0005 (one model, thinking
off), 0021 (provider terms are the miners'), 0022 (release-one providers).
