# edge-monitor

Rules that raise a `Caution` or `Stop` status when a forecast or a betting rule gets weaker than a threshold you set.

```rust
use edge_monitor::{log_score_diff, Monitor, RollingMean, RollingReturn, Severity, Status};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Caution: mean of the last 3 log-score differences is 0 or more.
    // Stop: returns over the last 4 bets are below 85% of stake.
    let mut monitor = Monitor::new()
        .with_mean(Severity::Caution, RollingMean::new(3, 0.0)?)
        .with_return(Severity::Stop, RollingReturn::new(4, 0.85)?);

    // Model and market probabilities for three events; the winner is index 0 in each.
    let events = [([0.6, 0.4], [0.5, 0.5]), ([0.55, 0.45], [0.5, 0.5]), ([0.7, 0.3], [0.5, 0.5])];
    for (model, market) in events {
        monitor.push_value(log_score_diff(&model, &market, 0)?)?;
    }
    assert_eq!(monitor.status(), Status::Ok);

    // (returned, staked): 250 returned on 400 staked is 62.5%.
    for (returned, staked) in [(0.0, 100.0), (250.0, 100.0), (0.0, 100.0), (0.0, 100.0)] {
        monitor.push_bet(returned, staked)?;
    }
    assert_eq!(monitor.status(), Status::Stop);
    Ok(())
}
```

## Behaviour

- `log_score_diff(model, market, winner)` returns `ln(q / p)` for the winning outcome after normalising both lists. Negative means the model gave the winner more probability than the market did.
- `RollingMean` alarms when the mean of the last `window` values is at or above `limit`.
- `RollingReturn` alarms when total returned over total staked for the last `window` bets is strictly below `limit`.
- Both rules report `Collecting` until `window` values exist. A value that is not finite, or a bet with negative returns or zero stake, is rejected and changes nothing.
- `Monitor::status` gives `Collecting` while every rule is collecting, `Stop` or `Caution` for the highest alarmed severity, and `Ok` otherwise.
- `is_frozen` and `FrozenWindow` treat a feed as frozen when no id present in both snapshots changed. Fewer shared ids than `min_shared` is an error, never a frozen result.
- `calibrate_scores` and `calibrate_returns` resample historical blocks with replacement and return the share of runs that alarm within the horizon, and the median block of the first alarm. Results depend only on the seed.

## Limits

- Thresholds are yours to choose. Calibrate on history that was not used to build the model. Set the line before looking at results, and do not move it afterwards.
- A slow decline is found late. The alarm needs the whole window to cross the line, so a gradual loss of edge may only show after many blocks. Use `calibrate_scores` to see how late.
- Returns are much noisier than log-score differences. The same window needs far more bets to give a stable signal, so a returns rule with a small window will alarm on luck.
- Alarms are checked when you ask for the status. Nothing runs in the background.
