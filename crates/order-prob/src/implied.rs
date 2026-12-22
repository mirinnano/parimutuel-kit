use crate::Error;

/// Implied probabilities from proportional normalisation of `1 / odds`.
#[derive(Debug, Clone, PartialEq)]
pub struct Implied {
    /// Probabilities, summing to 1.
    pub probabilities: Vec<f64>,
    /// Sum of `1 / odds`. Above 1 by the margin the book keeps.
    pub overround: f64,
}

/// Implied probabilities from the power method.
#[derive(Debug, Clone, PartialEq)]
pub struct PowerImplied {
    /// Probabilities `(1 / odds_i)^exponent`, renormalised to sum to 1.
    pub probabilities: Vec<f64>,
    /// Sum of `1 / odds`.
    pub overround: f64,
    /// Exponent `k` for which `Σ (1 / odds_i)^k = 1`.
    pub exponent: f64,
}

/// Proportional normalisation: `p_i = (1 / o_i) / Σ (1 / o_j)`.
///
/// `odds` are decimal odds, each finite and at least 1, for at least two runners.
pub fn implied_proportional(odds: &[f64]) -> Result<Implied, Error> {
    check_odds(odds)?;
    let q: Vec<f64> = odds.iter().map(|o| 1.0 / o).collect();
    let overround: f64 = q.iter().sum();
    Ok(Implied {
        probabilities: q.iter().map(|x| x / overround).collect(),
        overround,
    })
}

/// Power method: finds `k` with `Σ (1 / o_i)^k = 1` by bisection, then uses
/// `p_i = (1 / o_i)^k`. With an overround above 1, `k > 1`: favourites gain and
/// longshots lose probability compared with proportional normalisation.
///
/// Same input rules as [`implied_proportional`], except that no `k` exists when a runner is at
/// exactly 1.0; that returns [`Error::Degenerate`]. Preserves the order of the odds.
pub fn implied_power(odds: &[f64]) -> Result<PowerImplied, Error> {
    check_odds(odds)?;
    // 1^k stays 1, so the sum only reaches 1 in the limit. Rounding would hide that below.
    if odds.contains(&1.0) {
        return Err(Error::Degenerate("power exponent"));
    }
    let q: Vec<f64> = odds.iter().map(|o| 1.0 / o).collect();
    let overround: f64 = q.iter().sum();
    let excess = |k: f64| q.iter().map(|x| x.powf(k)).sum::<f64>() - 1.0;
    // excess(0) = n - 1 > 0 and excess is decreasing, so bisect on [0, hi].
    let mut hi = 1.0_f64;
    let mut doublings = 0;
    while excess(hi) > 0.0 {
        hi *= 2.0;
        doublings += 1;
        if doublings > 64 {
            return Err(Error::Degenerate("power exponent"));
        }
    }
    let (mut lo, mut hi_k) = (0.0_f64, hi);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi_k);
        if excess(mid) > 0.0 {
            lo = mid;
        } else {
            hi_k = mid;
        }
    }
    let exponent = 0.5 * (lo + hi_k);
    let raw: Vec<f64> = q.iter().map(|x| x.powf(exponent)).collect();
    let total: f64 = raw.iter().sum();
    Ok(PowerImplied {
        probabilities: raw.iter().map(|x| x / total).collect(),
        overround,
        exponent,
    })
}

fn check_odds(odds: &[f64]) -> Result<(), Error> {
    if odds.len() < 2 {
        return Err(Error::TooFewRunners {
            required: 2,
            found: odds.len(),
        });
    }
    for &o in odds {
        if !o.is_finite() {
            return Err(Error::NonFinite("odds"));
        }
        if o < 1.0 {
            return Err(Error::OutOfRange("odds must be at least 1"));
        }
    }
    Ok(())
}
