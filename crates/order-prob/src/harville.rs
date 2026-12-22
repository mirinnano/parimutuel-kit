use crate::Error;

const SUM_TOLERANCE: f64 = 1e-9;

/// Harville model over win probabilities.
///
/// The second place is drawn from the other runners with weights `p^second`,
/// and third place with weights `p^third`. Both exponents default to 1, which
/// is the classic Harville model.
#[derive(Debug, Clone, PartialEq)]
pub struct Harville {
    win: Vec<f64>,
    second: f64,
    third: f64,
}

impl Harville {
    /// Classic Harville model. `win` must be non-negative and sum to 1 within 1e-9.
    pub fn new(win: &[f64]) -> Result<Self, Error> {
        Self::with_exponents(win, 1.0, 1.0)
    }

    /// Harville model with exponents on the second and third stage. Each must be
    /// finite and positive. `second = third = 1.0` gives [`Harville::new`].
    pub fn with_exponents(win: &[f64], second: f64, third: f64) -> Result<Self, Error> {
        if win.len() < 2 {
            return Err(Error::TooFewRunners {
                required: 2,
                found: win.len(),
            });
        }
        let mut sum = 0.0;
        for &p in win {
            if !p.is_finite() {
                return Err(Error::NonFinite("win probability"));
            }
            if p < 0.0 {
                return Err(Error::OutOfRange("win probabilities must be non-negative"));
            }
            sum += p;
        }
        if (sum - 1.0).abs() > SUM_TOLERANCE {
            return Err(Error::ProbabilitySum(sum));
        }
        for e in [second, third] {
            if !e.is_finite() || e <= 0.0 {
                return Err(Error::OutOfRange("exponents must be finite and positive"));
            }
        }
        Ok(Harville {
            win: win.to_vec(),
            second,
            third,
        })
    }

    /// Number of runners.
    pub fn runners(&self) -> usize {
        self.win.len()
    }

    /// Probability that `first` wins and `second` finishes second.
    pub fn exact_pair(&self, first: usize, second: usize) -> Result<f64, Error> {
        self.check_distinct(&[first, second])?;
        let denom: f64 = self
            .win
            .iter()
            .enumerate()
            .filter(|&(l, _)| l != first)
            .map(|(_, p)| p.powf(self.second))
            .sum();
        if denom.is_nan() || denom <= 0.0 {
            return Err(Error::Degenerate("second-place probability"));
        }
        Ok(self.win[first] * self.win[second].powf(self.second) / denom)
    }

    /// Probability of the exact order `first`, `second`, `third`.
    pub fn exact_trio(&self, first: usize, second: usize, third: usize) -> Result<f64, Error> {
        self.check_distinct(&[first, second, third])?;
        let pair = self.exact_pair(first, second)?;
        let denom: f64 = self
            .win
            .iter()
            .enumerate()
            .filter(|&(l, _)| l != first && l != second)
            .map(|(_, p)| p.powf(self.third))
            .sum();
        if denom.is_nan() || denom <= 0.0 {
            return Err(Error::Degenerate("third-place probability"));
        }
        Ok(pair * self.win[third].powf(self.third) / denom)
    }

    /// Probability that `a` and `b` fill the top two places, in either order.
    pub fn unordered_pair(&self, a: usize, b: usize) -> Result<f64, Error> {
        self.check_distinct(&[a, b])?;
        Ok(self.exact_pair(a, b)? + self.exact_pair(b, a)?)
    }

    /// Probability that `a`, `b` and `c` fill the top three places, in any order.
    pub fn unordered_trio(&self, a: usize, b: usize, c: usize) -> Result<f64, Error> {
        self.check_distinct(&[a, b, c])?;
        self.require_runners(3)?;
        let perms = [
            (a, b, c),
            (a, c, b),
            (b, a, c),
            (b, c, a),
            (c, a, b),
            (c, b, a),
        ];
        let mut total = 0.0;
        for (x, y, z) in perms {
            total += self.exact_trio(x, y, z)?;
        }
        Ok(total)
    }

    /// Probability that both `a` and `b` finish in the top three.
    /// Summed over all pairs, the result is 3.
    pub fn wide(&self, a: usize, b: usize) -> Result<f64, Error> {
        self.check_distinct(&[a, b])?;
        self.require_runners(3)?;
        let mut total = 0.0;
        for c in self.others(&[a, b]) {
            total += self.unordered_trio(a, b, c)?;
        }
        Ok(total)
    }

    /// Probability that `a` finishes in the top three. Summed over all runners, the result is 3.
    pub fn top3(&self, a: usize) -> Result<f64, Error> {
        self.check_distinct(&[a])?;
        self.require_runners(3)?;
        let others = self.others(&[a]);
        let mut total = 0.0;
        for (i, &b) in others.iter().enumerate() {
            for &c in &others[i + 1..] {
                total += self.unordered_trio(a, b, c)?;
            }
        }
        Ok(total)
    }

    fn check_distinct(&self, idx: &[usize]) -> Result<(), Error> {
        for &i in idx {
            if i >= self.win.len() {
                return Err(Error::IndexOutOfRange {
                    index: i,
                    runners: self.win.len(),
                });
            }
        }
        for (k, &i) in idx.iter().enumerate() {
            if idx[..k].contains(&i) {
                return Err(Error::RepeatedIndex);
            }
        }
        Ok(())
    }

    fn require_runners(&self, required: usize) -> Result<(), Error> {
        if self.win.len() < required {
            return Err(Error::TooFewRunners {
                required,
                found: self.win.len(),
            });
        }
        Ok(())
    }

    fn others(&self, excluded: &[usize]) -> Vec<usize> {
        (0..self.win.len())
            .filter(|i| !excluded.contains(i))
            .collect()
    }
}
