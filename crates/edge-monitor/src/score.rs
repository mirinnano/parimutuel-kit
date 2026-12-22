use crate::{Error, Side};

/// Returns `ln(q / p)` for the winning outcome, where `p` is the model and `q` the market.
/// Both slices are normalised to sum to 1 first, so `1 / odds` can be passed directly.
/// Negative values mean the model gave the winner more probability than the market did.
/// Errors on mismatched lengths, fewer than 2 outcomes, an out-of-range winner,
/// negative or non-finite inputs, and a zero probability for the winner.
pub fn log_score_diff(
    model_probs: &[f64],
    market_probs: &[f64],
    winner: usize,
) -> Result<f64, Error> {
    if model_probs.len() != market_probs.len() {
        return Err(Error::LengthMismatch {
            model: model_probs.len(),
            market: market_probs.len(),
        });
    }
    let len = model_probs.len();
    if len < 2 {
        return Err(Error::TooFewOutcomes { len });
    }
    if winner >= len {
        return Err(Error::WinnerOutOfRange { winner, len });
    }
    let p = normalise(model_probs, Side::Model)?[winner];
    let q = normalise(market_probs, Side::Market)?[winner];
    // Normalised values are finite, so `<= 0.0` is the full zero check.
    if p <= 0.0 {
        return Err(Error::ZeroWinnerProbability { side: Side::Model });
    }
    if q <= 0.0 {
        return Err(Error::ZeroWinnerProbability { side: Side::Market });
    }
    Ok(q.ln() - p.ln())
}

fn normalise(xs: &[f64], side: Side) -> Result<Vec<f64>, Error> {
    for (index, &value) in xs.iter().enumerate() {
        if !value.is_finite() || value < 0.0 {
            return Err(Error::InvalidProbability { index, value });
        }
    }
    let total: f64 = xs.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(Error::InvalidTotal { side });
    }
    Ok(xs.iter().map(|x| x / total).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_when_the_model_favoured_the_winner() {
        let d = log_score_diff(&[0.8, 0.2], &[0.5, 0.5], 0).unwrap();
        assert!((d - (0.5f64 / 0.8).ln()).abs() < 1e-12);
        assert!(d < 0.0);
        assert!(log_score_diff(&[0.2, 0.8], &[0.5, 0.5], 0).unwrap() > 0.0);
    }

    #[test]
    fn scaling_either_side_does_not_change_the_result() {
        let a = log_score_diff(&[0.8, 0.2], &[0.5, 0.5], 0).unwrap();
        let b = log_score_diff(&[8.0, 2.0], &[0.25, 0.25], 0).unwrap();
        assert!((a - b).abs() < 1e-12);
    }

    #[test]
    fn invalid_input_is_reported_with_a_typed_error() {
        assert_eq!(
            log_score_diff(&[0.5, 0.5], &[1.0], 0),
            Err(Error::LengthMismatch {
                model: 2,
                market: 1
            })
        );
        assert_eq!(
            log_score_diff(&[1.0], &[1.0], 0),
            Err(Error::TooFewOutcomes { len: 1 })
        );
        assert_eq!(
            log_score_diff(&[0.5, 0.5], &[0.5, 0.5], 2),
            Err(Error::WinnerOutOfRange { winner: 2, len: 2 })
        );
        assert!(matches!(
            log_score_diff(&[f64::NAN, 0.5], &[0.5, 0.5], 0),
            Err(Error::InvalidProbability { index: 0, .. })
        ));
        assert!(matches!(
            log_score_diff(&[-0.1, 1.1], &[0.5, 0.5], 0),
            Err(Error::InvalidProbability { index: 0, .. })
        ));
        assert!(matches!(
            log_score_diff(&[f64::INFINITY, 1.0], &[0.5, 0.5], 0),
            Err(Error::InvalidProbability { .. })
        ));
        assert_eq!(
            log_score_diff(&[0.0, 0.0], &[0.5, 0.5], 0),
            Err(Error::InvalidTotal { side: Side::Model })
        );
        assert_eq!(
            log_score_diff(&[0.0, 1.0], &[0.5, 0.5], 0),
            Err(Error::ZeroWinnerProbability { side: Side::Model })
        );
        assert_eq!(
            log_score_diff(&[0.5, 0.5], &[1.0, 0.0], 1),
            Err(Error::ZeroWinnerProbability { side: Side::Market })
        );
    }
}
