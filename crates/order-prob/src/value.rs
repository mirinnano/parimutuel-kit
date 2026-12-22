use crate::Error;

/// Expected profit per unit stake: `p * odds - 1`.
///
/// `odds` is the gross decimal return, stake included. Errors unless `probability`
/// is in `[0, 1]` and `odds` is finite and at least 1 (a pool can pay exactly the stake back).
pub fn expected_value(probability: f64, odds: f64) -> Result<f64, Error> {
    check_probability(probability)?;
    check_odds(odds)?;
    Ok(probability * odds - 1.0)
}

/// Break-even probability for gross odds: `1 / odds`.
pub fn break_even_probability(odds: f64) -> Result<f64, Error> {
    check_odds(odds)?;
    Ok(1.0 / odds)
}

/// Odds a parimutuel pool pays on a runner holding `share` of it: `(1 - takeout) / share`.
///
/// These are the odds shown on the board, so they go straight into [`expected_value`].
/// Real pools round the result down and may guarantee a minimum of 1.0; this does neither.
/// `share` must be in `(0, 1]` and `takeout` in `[0, 1)`.
pub fn pool_odds(share: f64, takeout: f64) -> Result<f64, Error> {
    check_probability(share)?;
    if share == 0.0 {
        return Err(Error::Degenerate("odds for an empty share"));
    }
    if !takeout.is_finite() {
        return Err(Error::NonFinite("takeout"));
    }
    if !(0.0..1.0).contains(&takeout) {
        return Err(Error::OutOfRange("takeout must be in [0, 1)"));
    }
    Ok((1.0 - takeout) / share)
}

fn check_probability(p: f64) -> Result<(), Error> {
    if !p.is_finite() {
        return Err(Error::NonFinite("probability"));
    }
    if !(0.0..=1.0).contains(&p) {
        return Err(Error::OutOfRange("probability must be in [0, 1]"));
    }
    Ok(())
}

fn check_odds(odds: f64) -> Result<(), Error> {
    if !odds.is_finite() {
        return Err(Error::NonFinite("odds"));
    }
    if odds < 1.0 {
        return Err(Error::OutOfRange("odds must be at least 1"));
    }
    Ok(())
}
