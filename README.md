# parimutuel-kit

Small, separate tools for betting pools, where the odds are set by the other bettors and several bets can win on the same result. Each crate stands alone; take only the one you need.

| | |
|---|---|
| [joint-kelly](crates/joint-kelly) | Kelly stakes for bets that overlap, such as a win bet on A and a quinella on A-B |
| [order-prob](crates/order-prob) | Probabilities from odds, and of finishing orders from win probabilities |
| [hash-ledger](crates/hash-ledger) | SQLite log that refuses late entries and shows later edits |
| [edge-monitor](crates/edge-monitor) | Alarms for a forecast that stops beating the market, and for odds that stop updating |
| [onnx-inline-if](tools/onnx-inline-if) | Python script that removes an `If` some ONNX runtimes cannot load |

None of this finds winning bets. It contains no data, no fitted coefficients and no model.

The crates are not on crates.io. Use them from git:

```toml
[dependencies]
joint-kelly = { git = "https://github.com/mirinnano/parimutuel-kit" }
```

```sh
cargo test --workspace
```
