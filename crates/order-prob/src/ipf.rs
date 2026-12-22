use crate::Error;

/// Result of [`symmetric_ipf`].
#[derive(Debug, Clone, PartialEq)]
pub struct PairFit {
    /// Scale factors `a_i`. Off-diagonal fitted value is `a_i * a_j / Z` with `Z = Σ_{i != j} a_i a_j`.
    pub factors: Vec<f64>,
    /// Fitted pair matrix, summing to 1, zero diagonal.
    pub fitted: Vec<Vec<f64>>,
    /// `ln(observed / fitted)` per ordered pair. `None` where either value is 0.
    pub log_ratio: Vec<Vec<Option<f64>>>,
    /// Multiplicative update rounds used.
    pub iterations: usize,
    /// Whether the row sums of the fit match the observed row sums to 1e-12.
    pub converged: bool,
}

const MAX_ROUNDS: usize = 100_000;
const MARGIN_TOLERANCE: f64 = 1e-12;

/// Fits `a_i * a_j` to a symmetric zero-diagonal pair matrix whose entries sum to 1, keeping the row sums.
///
/// Errors on a non-square, asymmetric, or mis-normalised matrix. `converged` is false if the row sums miss by more than 1e-12.
pub fn symmetric_ipf(pairs: &[Vec<f64>]) -> Result<PairFit, Error> {
    let n = pairs.len();
    if n < 2 {
        return Err(Error::TooFewRunners {
            required: 2,
            found: n,
        });
    }
    let mut total = 0.0;
    for (i, row) in pairs.iter().enumerate() {
        if row.len() != n {
            return Err(Error::LengthMismatch {
                expected: n,
                found: row.len(),
            });
        }
        for (j, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(Error::NonFinite("pair probability"));
            }
            if v < 0.0 {
                return Err(Error::OutOfRange("pair probabilities must be non-negative"));
            }
            if i == j && v != 0.0 {
                return Err(Error::OutOfRange("diagonal must be zero"));
            }
            if (v - pairs[j][i]).abs() > 1e-12 {
                return Err(Error::NotSymmetric(i, j));
            }
            total += v;
        }
    }
    if (total - 1.0).abs() > 1e-9 {
        return Err(Error::ProbabilitySum(total));
    }

    let margins: Vec<f64> = pairs.iter().map(|row| row.iter().sum()).collect();
    let mut a: Vec<f64> = margins.iter().map(|m| m.sqrt()).collect();
    let mut converged = false;
    let mut iterations = 0;
    while iterations < MAX_ROUNDS {
        iterations += 1;
        let sum_a: f64 = a.iter().sum();
        let mut worst = 0.0_f64;
        let mut next = a.clone();
        for i in 0..n {
            let row_fit = a[i] * (sum_a - a[i]);
            worst = worst.max((row_fit - margins[i]).abs());
            if margins[i] == 0.0 {
                next[i] = 0.0;
            } else if row_fit <= 0.0 || (sum_a - a[i]) <= 0.0 {
                return Err(Error::Degenerate("symmetric fit"));
            } else {
                next[i] = a[i] * (margins[i] / row_fit).sqrt();
            }
        }
        if worst <= MARGIN_TOLERANCE {
            converged = true;
            break;
        }
        a = next;
    }

    let mut z = 0.0;
    for i in 0..n {
        for j in 0..n {
            if i != j {
                z += a[i] * a[j];
            }
        }
    }
    if z.is_nan() || z <= 0.0 {
        return Err(Error::Degenerate("symmetric fit"));
    }
    let fitted: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| if i == j { 0.0 } else { a[i] * a[j] / z })
                .collect()
        })
        .collect();
    let log_ratio: Vec<Vec<Option<f64>>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    if i == j || pairs[i][j] == 0.0 || fitted[i][j] == 0.0 {
                        None
                    } else {
                        Some((pairs[i][j] / fitted[i][j]).ln())
                    }
                })
                .collect()
        })
        .collect();
    Ok(PairFit {
        factors: a,
        fitted,
        log_ratio,
        iterations,
        converged,
    })
}
