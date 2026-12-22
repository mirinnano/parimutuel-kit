use crate::rules::{check_bet, check_limit, check_window, RollingMean, RollingReturn, RuleState};
use crate::Error;

/// Result of a calibration run. `median_blocks_to_alarm` is `None` when no run alarmed.
#[derive(Debug, Clone, PartialEq)]
pub struct Calibration {
    pub runs: usize,
    /// Share of runs that alarmed within the horizon, from 0.0 to 1.0.
    pub alarm_probability: f64,
    /// Median block number (1-based) of the first alarm, over the runs that alarmed.
    pub median_blocks_to_alarm: Option<f64>,
}

/// Replays historical blocks of log-score differences with `shift` added to every value.
///
/// Each run draws `horizon_blocks` blocks with replacement and checks a `RollingMean` rule
/// after each block. The same seed gives the same result. The same draws are used for every
/// shift, so a larger shift never lowers the alarm probability.
pub fn calibrate_scores(
    blocks: &[Vec<f64>],
    shift: f64,
    window: usize,
    limit: f64,
    horizon_blocks: usize,
    runs: usize,
    seed: u64,
) -> Result<Calibration, Error> {
    check_plan(
        blocks.len(),
        blocks.iter().map(Vec::len),
        horizon_blocks,
        runs,
    )?;
    check_window(window)?;
    check_limit(limit)?;
    if !shift.is_finite() {
        return Err(Error::InvalidParameter {
            name: "shift",
            reason: "must be finite",
        });
    }
    if blocks.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Error::NonFiniteValue);
    }
    simulate(
        blocks,
        horizon_blocks,
        runs,
        seed,
        || RollingMean::new(window, limit),
        |rule, v| rule.push(v + shift),
        RollingMean::state,
    )
}

/// Replays historical blocks of `(returned, staked)` bets, with every returned amount multiplied
/// by `return_factor`. A factor of 0.9 models a 10% drop in returns.
///
/// Same sampling and seeding rules as [`calibrate_scores`].
pub fn calibrate_returns(
    blocks: &[Vec<(f64, f64)>],
    return_factor: f64,
    window: usize,
    limit: f64,
    horizon_blocks: usize,
    runs: usize,
    seed: u64,
) -> Result<Calibration, Error> {
    check_plan(
        blocks.len(),
        blocks.iter().map(Vec::len),
        horizon_blocks,
        runs,
    )?;
    check_window(window)?;
    check_limit(limit)?;
    if !return_factor.is_finite() || return_factor < 0.0 {
        return Err(Error::InvalidParameter {
            name: "return_factor",
            reason: "must be finite and 0 or more",
        });
    }
    for &(returned, staked) in blocks.iter().flatten() {
        check_bet(returned, staked)?;
    }
    simulate(
        blocks,
        horizon_blocks,
        runs,
        seed,
        || RollingReturn::new(window, limit),
        |rule, &(returned, staked)| rule.push(returned * return_factor, staked),
        RollingReturn::state,
    )
}

fn check_plan(
    block_count: usize,
    block_lengths: impl Iterator<Item = usize>,
    horizon: usize,
    runs: usize,
) -> Result<(), Error> {
    if block_count == 0 {
        return Err(Error::NoBlocks);
    }
    if let Some(index) = block_lengths
        .enumerate()
        .find(|(_, len)| *len == 0)
        .map(|(i, _)| i)
    {
        return Err(Error::EmptyBlock { index });
    }
    if horizon == 0 {
        return Err(Error::InvalidParameter {
            name: "horizon_blocks",
            reason: "must be at least 1",
        });
    }
    if runs == 0 {
        return Err(Error::InvalidParameter {
            name: "runs",
            reason: "must be at least 1",
        });
    }
    Ok(())
}

fn simulate<B, R>(
    blocks: &[Vec<B>],
    horizon: usize,
    runs: usize,
    seed: u64,
    new_rule: impl Fn() -> Result<R, Error>,
    feed: impl Fn(&mut R, &B) -> Result<(), Error>,
    state: impl Fn(&R) -> RuleState,
) -> Result<Calibration, Error> {
    let mut rng = SplitMix64(seed);
    let mut first_alarms: Vec<f64> = Vec::new();
    for _ in 0..runs {
        // Draw the whole path first, so the random stream does not depend on where a run stops.
        let picks: Vec<usize> = (0..horizon).map(|_| rng.below(blocks.len())).collect();
        let mut rule = new_rule()?;
        for (week, &pick) in picks.iter().enumerate() {
            let block = blocks.get(pick).ok_or(Error::NoBlocks)?;
            for value in block {
                feed(&mut rule, value)?;
            }
            if state(&rule) == RuleState::Alarm {
                first_alarms.push((week + 1) as f64);
                break;
            }
        }
    }
    Ok(Calibration {
        runs,
        alarm_probability: first_alarms.len() as f64 / runs as f64,
        median_blocks_to_alarm: median(&mut first_alarms),
    })
}

fn median(xs: &mut [f64]) -> Option<f64> {
    if xs.is_empty() {
        return None;
    }
    xs.sort_by(f64::total_cmp);
    let mid = xs.len() / 2;
    Some(if xs.len() % 2 == 1 {
        xs[mid]
    } else {
        (xs[mid - 1] + xs[mid]) / 2.0
    })
}

/// SplitMix64. Small and deterministic, so results depend only on the seed.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform-ish index in `0..n`. `n` must be at least 1; the bias is below 2^-64 times `n`.
    fn below(&mut self, n: usize) -> usize {
        ((u128::from(self.next_u64()) * n as u128) >> 64) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alternating(len: usize, a: f64, b: f64) -> Vec<f64> {
        (0..len).map(|i| if i % 2 == 0 { a } else { b }).collect()
    }

    #[test]
    fn same_seed_gives_the_same_result() {
        let blocks: Vec<Vec<f64>> = (0..8).map(|i| vec![(i as f64 - 4.0) / 50.0; 3]).collect();
        let a = calibrate_scores(&blocks, 0.02, 6, 0.0, 26, 500, 7).unwrap();
        let b = calibrate_scores(&blocks, 0.02, 6, 0.0, 26, 500, 7).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn strongly_good_series_almost_never_alarms() {
        let blocks: Vec<Vec<f64>> = (0..10).map(|_| alternating(4, -0.6, -0.4)).collect();
        let c = calibrate_scores(&blocks, 0.0, 20, 0.0, 52, 400, 1).unwrap();
        assert_eq!(c.alarm_probability, 0.0);
        assert_eq!(c.median_blocks_to_alarm, None);
    }

    #[test]
    fn strongly_bad_series_always_alarms() {
        let blocks: Vec<Vec<f64>> = (0..10).map(|_| alternating(4, 0.4, 0.6)).collect();
        let c = calibrate_scores(&blocks, 0.0, 20, 0.0, 52, 400, 1).unwrap();
        assert_eq!(c.alarm_probability, 1.0);
        // Each block adds 4 values, so 20 values need 5 blocks.
        assert_eq!(c.median_blocks_to_alarm, Some(5.0));
    }

    #[test]
    fn alarm_probability_never_falls_as_the_shift_grows() {
        let blocks: Vec<Vec<f64>> = (0..12)
            .map(|i| alternating(5, -0.15 + i as f64 * 0.01, 0.1 - i as f64 * 0.01))
            .collect();
        let probs: Vec<f64> = [-0.1, -0.02, 0.0, 0.02, 0.05, 0.1, 0.3]
            .iter()
            .map(|&s| {
                calibrate_scores(&blocks, s, 25, 0.0, 30, 800, 42)
                    .unwrap()
                    .alarm_probability
            })
            .collect();
        assert!(
            probs.windows(2).all(|w| w[0] <= w[1]),
            "not monotone: {probs:?}"
        );
        assert_eq!(probs[0], 0.0);
        assert_eq!(*probs.last().unwrap(), 1.0);
    }

    #[test]
    fn single_value_blocks_alarm_at_the_window_length() {
        let blocks = vec![vec![1.0]];
        let c = calibrate_scores(&blocks, 0.0, 3, 0.0, 10, 50, 0).unwrap();
        assert_eq!(c.alarm_probability, 1.0);
        assert_eq!(c.median_blocks_to_alarm, Some(3.0));
    }

    #[test]
    fn returns_alarm_when_the_factor_pushes_the_ratio_below_the_limit() {
        let blocks = vec![vec![(120.0, 100.0), (100.0, 100.0)]];
        let healthy = calibrate_returns(&blocks, 1.0, 4, 0.85, 20, 200, 3).unwrap();
        assert_eq!(healthy.alarm_probability, 0.0);
        let collapsed = calibrate_returns(&blocks, 0.5, 4, 0.85, 20, 200, 3).unwrap();
        assert_eq!(collapsed.alarm_probability, 1.0);
    }

    #[test]
    fn invalid_input_is_an_error_not_a_panic() {
        let ok = vec![vec![0.1]];
        assert_eq!(
            calibrate_scores(&[], 0.0, 3, 0.0, 5, 5, 0),
            Err(Error::NoBlocks)
        );
        assert_eq!(
            calibrate_scores(&[vec![]], 0.0, 3, 0.0, 5, 5, 0),
            Err(Error::EmptyBlock { index: 0 })
        );
        assert!(matches!(
            calibrate_scores(&ok, 0.0, 0, 0.0, 5, 5, 0),
            Err(Error::InvalidParameter { name: "window", .. })
        ));
        assert!(matches!(
            calibrate_scores(&ok, 0.0, 3, 0.0, 0, 5, 0),
            Err(Error::InvalidParameter {
                name: "horizon_blocks",
                ..
            })
        ));
        assert!(matches!(
            calibrate_scores(&ok, 0.0, 3, 0.0, 5, 0, 0),
            Err(Error::InvalidParameter { name: "runs", .. })
        ));
        assert!(matches!(
            calibrate_scores(&ok, f64::NAN, 3, 0.0, 5, 5, 0),
            Err(Error::InvalidParameter { name: "shift", .. })
        ));
        assert_eq!(
            calibrate_scores(&[vec![f64::NAN]], 0.0, 3, 0.0, 5, 5, 0),
            Err(Error::NonFiniteValue)
        );
        assert!(matches!(
            calibrate_returns(&[vec![(1.0, 0.0)]], 1.0, 3, 0.5, 5, 5, 0),
            Err(Error::InvalidParameter { name: "staked", .. })
        ));
        assert!(matches!(
            calibrate_returns(&[vec![(1.0, 1.0)]], -1.0, 3, 0.5, 5, 5, 0),
            Err(Error::InvalidParameter {
                name: "return_factor",
                ..
            })
        ));
    }

    #[test]
    fn median_of_even_count_is_the_mean_of_the_middle_pair() {
        assert_eq!(median(&mut [4.0, 1.0, 3.0, 2.0]), Some(2.5));
        assert_eq!(median(&mut [5.0]), Some(5.0));
        assert_eq!(median(&mut []), None);
    }
}
