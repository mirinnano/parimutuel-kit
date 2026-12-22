//! Joint Kelly staking for bets on the same event whose outcomes overlap.
//!
//! Given outcome probabilities and the gross return of each bet in each
//! outcome, the crate finds the stake fractions that maximise expected log
//! growth `E[ln(1 - Σf + Σ R f)]` under per-bet and total caps.
//!
//! The result is only as good as the probabilities. Wrong probabilities make
//! Kelly staking lose money.
//!
//! ```
//! use joint_kelly::{solve_bets, Bet, Options};
//!
//! // Outcomes: 0 = A wins, 1 = B wins, 2 = C wins.
//! let probs = [0.5, 0.3, 0.2];
//! let bets = [
//!     Bet { gross_odds: 2.4, winning_outcomes: vec![0] },
//!     Bet { gross_odds: 4.0, winning_outcomes: vec![0, 1] },
//! ];
//! let sol = solve_bets(&probs, &bets, &Options::default()).unwrap();
//! assert!(sol.converged);
//! assert!(sol.fractions.iter().sum::<f64>() <= Options::default().max_total_fraction);
//! ```

#![forbid(unsafe_code)]

use std::fmt;

/// Input validation and solver errors.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// No outcomes or no bets.
    Empty,
    /// Two arrays that must have the same length do not.
    LengthMismatch { expected: usize, found: usize },
    /// A value is NaN or infinite. The payload names the input.
    NonFinite(&'static str),
    /// A value is negative. The payload names the input.
    Negative(&'static str),
    /// Probabilities do not sum to 1 within `probability_tolerance`.
    ProbabilitySum(f64),
    /// A winning outcome index is not a valid outcome.
    OutcomeOutOfRange { bet: usize, outcome: usize },
    /// The same outcome is listed twice for one bet.
    DuplicateOutcome { bet: usize, outcome: usize },
    /// An option is outside its valid range. The payload names it.
    InvalidOption(&'static str),
    /// The rounding input is too large to represent as whole units.
    Overflow,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Empty => write!(f, "no outcomes or no bets"),
            Error::LengthMismatch { expected, found } => {
                write!(f, "length mismatch: expected {expected}, found {found}")
            }
            Error::NonFinite(what) => write!(f, "{what} contains a non-finite value"),
            Error::Negative(what) => write!(f, "{what} contains a negative value"),
            Error::ProbabilitySum(s) => write!(f, "probabilities sum to {s}, not 1"),
            Error::OutcomeOutOfRange { bet, outcome } => {
                write!(f, "bet {bet} lists outcome {outcome}, which does not exist")
            }
            Error::DuplicateOutcome { bet, outcome } => {
                write!(f, "bet {bet} lists outcome {outcome} twice")
            }
            Error::InvalidOption(name) => write!(f, "invalid option: {name}"),
            Error::Overflow => write!(f, "rounding input is too large"),
        }
    }
}

impl std::error::Error for Error {}

/// Solver options. The defaults are examples, not recommendations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Upper bound on each bet's fraction, in `(0, 1]`. Default 0.05.
    pub max_fraction_per_bet: f64,
    /// Upper bound on the sum of all fractions, in `(0, 1]`. Default 0.20.
    pub max_total_fraction: f64,
    /// Factor applied to the optimum, in `(0, 1]`. Default 0.5.
    pub kelly_multiplier: f64,
    /// Tolerance on the projected-gradient residual of each inner solve. Default 1e-10.
    pub tolerance: f64,
    /// Maximum number of Newton steps. Default 10 000.
    pub max_sweeps: usize,
    /// Allowed deviation of `Σ p` from 1. Default 1e-9.
    pub probability_tolerance: f64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            max_fraction_per_bet: 0.05,
            max_total_fraction: 0.20,
            kelly_multiplier: 0.5,
            tolerance: 1e-10,
            max_sweeps: 10_000,
            probability_tolerance: 1e-9,
        }
    }
}

/// Result of [`solve`] and [`solve_bets`].
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    /// Stake fraction per bet, after the multiplier is applied.
    /// Values below 1e-12 are reported as 0.
    pub fractions: Vec<f64>,
    /// Expected log growth at `fractions`.
    pub expected_log_growth: f64,
    /// Whether every inner solve reached `tolerance` within `max_sweeps`. When rounding stops the
    /// line search first, a residual of up to 1e-7 also counts.
    pub converged: bool,
    /// Number of Newton steps used.
    pub sweeps: usize,
}

/// A bet described by its gross payout and the outcomes it wins in.
#[derive(Debug, Clone, PartialEq)]
pub struct Bet {
    /// Total return per unit staked when the bet wins, stake included.
    pub gross_odds: f64,
    /// Indices into the probability slice of the outcomes that win this bet.
    pub winning_outcomes: Vec<usize>,
}

/// Builds the return matrix `returns[outcome][bet]` from a list of bets.
///
/// Entries are `gross_odds` where the bet wins and 0.0 otherwise.
pub fn returns_from_bets(outcomes: usize, bets: &[Bet]) -> Result<Vec<Vec<f64>>, Error> {
    if outcomes == 0 || bets.is_empty() {
        return Err(Error::Empty);
    }
    let mut matrix = vec![vec![0.0; bets.len()]; outcomes];
    for (k, bet) in bets.iter().enumerate() {
        if !bet.gross_odds.is_finite() {
            return Err(Error::NonFinite("gross odds"));
        }
        if bet.gross_odds < 0.0 {
            return Err(Error::Negative("gross odds"));
        }
        let mut seen = vec![false; outcomes];
        for &o in &bet.winning_outcomes {
            if o >= outcomes {
                return Err(Error::OutcomeOutOfRange { bet: k, outcome: o });
            }
            if seen[o] {
                return Err(Error::DuplicateOutcome { bet: k, outcome: o });
            }
            seen[o] = true;
            matrix[o][k] = bet.gross_odds;
        }
    }
    Ok(matrix)
}

/// Solves for the stake fractions of a list of bets. See [`solve`].
pub fn solve_bets(
    probabilities: &[f64],
    bets: &[Bet],
    options: &Options,
) -> Result<Solution, Error> {
    if probabilities.is_empty() {
        return Err(Error::Empty);
    }
    let returns = returns_from_bets(probabilities.len(), bets)?;
    solve(probabilities, &returns, options)
}

/// Solves for the stake fractions given a return matrix `returns[outcome][bet]`.
///
/// Maximises `Σ p_s ln(1 - Σf + Σ_k returns[s][k] f_k)` under the caps. Errors on invalid input or options.
pub fn solve(
    probabilities: &[f64],
    returns: &[Vec<f64>],
    options: &Options,
) -> Result<Solution, Error> {
    check_options(options)?;
    let k = check_problem(probabilities, returns, options.probability_tolerance)?;
    let model = Model {
        p: probabilities,
        r: returns,
        k,
    };
    let cap = options.max_fraction_per_bet;
    let total = options.max_total_fraction;
    let (raw, converged, sweeps) =
        optimise(&model, cap, total, options.tolerance, options.max_sweeps);
    let capped = enforce_caps(raw, cap, total);
    let fractions: Vec<f64> = capped
        .iter()
        .map(|x| {
            let scaled = x * options.kelly_multiplier;
            if scaled < 1e-12 {
                0.0
            } else {
                scaled
            }
        })
        .collect();
    let expected_log_growth = model
        .objective(&fractions)
        .map_or(f64::NEG_INFINITY, |(v, _)| v);
    Ok(Solution {
        fractions,
        expected_log_growth,
        converged,
        sweeps,
    })
}

/// Converts fractions into whole units of `unit` currency, deterministically.
///
/// Errors on non-finite or negative input. Values within 1e-9 units of an integer count as that integer.
pub fn round_to_units(
    fractions: &[f64],
    bankroll: f64,
    unit: f64,
    max_total: f64,
) -> Result<Vec<u64>, Error> {
    if !bankroll.is_finite() {
        return Err(Error::NonFinite("bankroll"));
    }
    if bankroll < 0.0 {
        return Err(Error::Negative("bankroll"));
    }
    if !unit.is_finite() {
        return Err(Error::NonFinite("unit"));
    }
    if unit <= 0.0 {
        return Err(Error::InvalidOption("unit must be positive"));
    }
    if !max_total.is_finite() || !(0.0..=1.0).contains(&max_total) {
        return Err(Error::InvalidOption("max_total must be in [0, 1]"));
    }
    let mut units = Vec::with_capacity(fractions.len());
    for &f in fractions {
        if !f.is_finite() {
            return Err(Error::NonFinite("fraction"));
        }
        if f < 0.0 {
            return Err(Error::Negative("fraction"));
        }
        units.push(floor_units(f * bankroll / unit)?);
    }
    let budget = floor_units(max_total * bankroll / unit)?;
    let total: u128 = units.iter().map(|&x| x as u128).sum();
    if total <= budget as u128 {
        return Ok(units);
    }
    Ok(units
        .iter()
        .map(|&x| ((x as u128 * budget as u128) / total) as u64)
        .collect())
}

fn floor_units(x: f64) -> Result<u64, Error> {
    if !(0.0..9.0e15).contains(&x) {
        return Err(Error::Overflow);
    }
    let nearest = x.round();
    if (x - nearest).abs() <= 1e-9 {
        return Ok(nearest as u64);
    }
    Ok(x.floor() as u64)
}

fn check_options(o: &Options) -> Result<(), Error> {
    let in_unit_interval = |x: f64| x.is_finite() && x > 0.0 && x <= 1.0;
    if !in_unit_interval(o.max_fraction_per_bet) {
        return Err(Error::InvalidOption(
            "max_fraction_per_bet must be in (0, 1]",
        ));
    }
    if !in_unit_interval(o.max_total_fraction) {
        return Err(Error::InvalidOption("max_total_fraction must be in (0, 1]"));
    }
    if !in_unit_interval(o.kelly_multiplier) {
        return Err(Error::InvalidOption("kelly_multiplier must be in (0, 1]"));
    }
    if !o.tolerance.is_finite() || o.tolerance <= 0.0 {
        return Err(Error::InvalidOption(
            "tolerance must be a positive finite number",
        ));
    }
    if o.max_sweeps == 0 {
        return Err(Error::InvalidOption("max_sweeps must be at least 1"));
    }
    if !o.probability_tolerance.is_finite() || o.probability_tolerance < 0.0 {
        return Err(Error::InvalidOption(
            "probability_tolerance must be finite and >= 0",
        ));
    }
    Ok(())
}

fn check_problem(probabilities: &[f64], returns: &[Vec<f64>], tol: f64) -> Result<usize, Error> {
    if probabilities.is_empty() {
        return Err(Error::Empty);
    }
    if returns.len() != probabilities.len() {
        return Err(Error::LengthMismatch {
            expected: probabilities.len(),
            found: returns.len(),
        });
    }
    let mut sum = 0.0;
    for &p in probabilities {
        if !p.is_finite() {
            return Err(Error::NonFinite("probability"));
        }
        if p < 0.0 {
            return Err(Error::Negative("probability"));
        }
        sum += p;
    }
    let deviation = (sum - 1.0).abs();
    if deviation.is_nan() || deviation > tol {
        return Err(Error::ProbabilitySum(sum));
    }
    let k = returns[0].len();
    if k == 0 {
        return Err(Error::Empty);
    }
    for row in returns {
        if row.len() != k {
            return Err(Error::LengthMismatch {
                expected: k,
                found: row.len(),
            });
        }
        for &r in row {
            if !r.is_finite() {
                return Err(Error::NonFinite("return"));
            }
            if r < 0.0 {
                return Err(Error::Negative("return"));
            }
        }
    }
    Ok(k)
}

/// If the line search stalls with a residual below this, the point is accepted.
const STALL_RESIDUAL: f64 = 1e-7;

struct Model<'a> {
    p: &'a [f64],
    r: &'a [Vec<f64>],
    k: usize,
}

impl Model<'_> {
    /// Wealth of each outcome at `f`.
    fn wealth(&self, f: &[f64]) -> Vec<f64> {
        let sum_f: f64 = f.iter().sum();
        self.r
            .iter()
            .map(|row| 1.0 - sum_f + row.iter().zip(f).map(|(r, x)| r * x).sum::<f64>())
            .collect()
    }

    /// Objective value and wealth at `f`. `None` if a positive-probability
    /// outcome has non-positive wealth.
    fn objective(&self, f: &[f64]) -> Option<(f64, Vec<f64>)> {
        let w = self.wealth(f);
        let mut value = 0.0;
        for (s, &ws) in w.iter().enumerate() {
            let ps = self.p[s];
            if ps <= 0.0 {
                continue;
            }
            if ws.is_nan() || ws <= 0.0 {
                return None;
            }
            value += ps * ws.ln();
        }
        Some((value, w))
    }

    /// Change of the objective when moving by `d` from wealth `w`.
    ///
    /// Computed as `Σ p ln(1 + ΔW / W)` with `ΔW = Σ (R - 1) d`. A difference
    /// of two objective values loses all digits near the optimum.
    fn change(&self, w: &[f64], d: &[f64]) -> Option<f64> {
        let mut delta = 0.0;
        for (s, row) in self.r.iter().enumerate() {
            let ps = self.p[s];
            if ps <= 0.0 {
                continue;
            }
            let dw: f64 = row.iter().zip(d).map(|(r, x)| (r - 1.0) * x).sum();
            let next = w[s] + dw;
            if next.is_nan() || next <= 0.0 {
                return None;
            }
            delta += ps * (dw / w[s]).ln_1p();
        }
        Some(delta)
    }

    /// Gradient `∂/∂f_k = Σ_s p_s (R_sk - 1) / W_s`.
    fn gradient(&self, w: &[f64]) -> Vec<f64> {
        let mut g = vec![0.0; self.k];
        for (s, row) in self.r.iter().enumerate() {
            let ps = self.p[s];
            if ps <= 0.0 {
                continue;
            }
            let c = ps / w[s];
            for (gk, &rk) in g.iter_mut().zip(row) {
                *gk += c * (rk - 1.0);
            }
        }
        g
    }

    /// Negative Hessian of the objective, `Σ_s p_s v_s v_s' / W_s^2` with `v_s = R_s - 1`.
    /// It is positive semidefinite.
    fn neg_hessian(&self, w: &[f64]) -> Vec<Vec<f64>> {
        let k = self.k;
        let mut m = vec![vec![0.0; k]; k];
        for (s, row) in self.r.iter().enumerate() {
            let ps = self.p[s];
            if ps <= 0.0 {
                continue;
            }
            let c = ps / (w[s] * w[s]);
            for i in 0..k {
                for j in 0..k {
                    m[i][j] += c * (row[i] - 1.0) * (row[j] - 1.0);
                }
            }
        }
        m
    }
}

/// Maximises `F(f) - lam * Σf` over the box `[0, cap]^K` by projected Newton.
/// Adds the Newton steps used to `budget`. Returns the point and whether it converged.
fn box_solve(
    model: &Model<'_>,
    lam: f64,
    cap: f64,
    tol: f64,
    budget: &mut usize,
    start: &[f64],
) -> (Vec<f64>, bool) {
    let mut f = start.to_vec();
    let mut w = match model.objective(&f) {
        Some((_, w)) => w,
        None => {
            f = vec![0.0; model.k];
            model.wealth(&f)
        }
    };
    let mut alpha = 1.0_f64;
    while *budget > 0 {
        *budget -= 1;
        let gl: Vec<f64> = model.gradient(&w).iter().map(|g| g - lam).collect();
        let stationary: Vec<f64> = f
            .iter()
            .zip(&gl)
            .map(|(x, g)| (x + g).clamp(0.0, cap))
            .collect();
        let residual = max_abs_diff(&stationary, &f);
        if residual <= tol {
            return (f, true);
        }
        let newton = newton_box(model, &f, &w, &gl, cap);
        let mut next = newton
            .as_ref()
            .and_then(|dir| try_step(model, &f, &w, &gl, dir, lam, 1.0, cap))
            .map(|(cand, _)| cand);
        if next.is_none() {
            if let Some((cand, t)) = try_step(model, &f, &w, &gl, &gl, lam, alpha, cap) {
                alpha = (t * 2.0).min(1e6);
                next = Some(cand);
            }
        }
        match next {
            Some(cand) => {
                w = model.wealth(&cand);
                f = cand;
            }
            None => return (f, residual <= STALL_RESIDUAL),
        }
    }
    (f, false)
}

/// Armijo backtracking along `clip(f + t * dir)`. Returns the point and step length.
#[allow(clippy::too_many_arguments)]
fn try_step(
    model: &Model<'_>,
    f: &[f64],
    w: &[f64],
    gl: &[f64],
    dir: &[f64],
    lam: f64,
    t0: f64,
    cap: f64,
) -> Option<(Vec<f64>, f64)> {
    let mut t = t0;
    for _ in 0..200 {
        let cand: Vec<f64> = f
            .iter()
            .zip(dir)
            .map(|(x, d)| (x + t * d).clamp(0.0, cap))
            .collect();
        let d: Vec<f64> = cand.iter().zip(f).map(|(c, x)| c - x).collect();
        if d.iter().all(|&x| x == 0.0) {
            return None;
        }
        let gd: f64 = d.iter().zip(gl).map(|(x, g)| x * g).sum();
        let sum_d: f64 = d.iter().sum();
        if let Some(delta) = model.change(w, &d) {
            if delta - lam * sum_d >= 1e-4 * gd {
                return Some((cand, t));
            }
        }
        t *= 0.5;
    }
    None
}

/// Newton direction on the coordinates that are not held at a bound by the
/// gradient `gl`. `None` if the system is singular or the direction is not ascent.
fn newton_box(model: &Model<'_>, f: &[f64], w: &[f64], gl: &[f64], cap: f64) -> Option<Vec<f64>> {
    let k = model.k;
    let m = model.neg_hessian(w);
    let free: Vec<usize> = (0..k)
        .filter(|&i| !((f[i] <= 0.0 && gl[i] <= 0.0) || (f[i] >= cap && gl[i] >= 0.0)))
        .collect();
    let mut d = vec![0.0; k];
    if free.is_empty() {
        return None;
    }
    let n = free.len();
    let mut a = vec![vec![0.0; n]; n];
    let mut rhs = vec![0.0; n];
    let max_diag = free.iter().map(|&i| m[i][i]).fold(0.0_f64, f64::max);
    let ridge = 1e-12 * (1.0 + max_diag);
    for (ai, &i) in free.iter().enumerate() {
        for (aj, &j) in free.iter().enumerate() {
            a[ai][aj] = m[i][j];
        }
        a[ai][ai] += ridge;
        rhs[ai] = gl[i];
    }
    let x = solve_linear(a, rhs)?;
    for (ai, &i) in free.iter().enumerate() {
        d[i] = x[ai];
    }
    let ascent: f64 = d.iter().zip(gl).map(|(x, g)| x * g).sum();
    if d.iter().all(|x| x.is_finite()) && ascent > 0.0 {
        Some(d)
    } else {
        None
    }
}

/// Handles the sum cap by bisection on the multiplier `lam`: the sum of the
/// box maximiser `f(lam)` decreases in `lam`. Returns `(fractions, converged, steps)`.
fn optimise(
    model: &Model<'_>,
    cap: f64,
    total: f64,
    tol: f64,
    max_sweeps: usize,
) -> (Vec<f64>, bool, usize) {
    let mut budget = max_sweeps;
    let zero = vec![0.0; model.k];
    let (f0, mut converged) = box_solve(model, 0.0, cap, tol, &mut budget, &zero);
    if f0.iter().sum::<f64>() <= total {
        return (f0, converged, max_sweeps - budget);
    }
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut best;
    loop {
        let (fh, c) = box_solve(model, hi, cap, tol, &mut budget, &zero);
        converged &= c;
        if fh.iter().sum::<f64>() <= total {
            best = fh;
            break;
        }
        lo = hi;
        hi *= 2.0;
        if hi > 1e12 {
            return (fh, false, max_sweeps - budget);
        }
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let (fm, c) = box_solve(model, mid, cap, tol, &mut budget, &best);
        converged &= c;
        if fm.iter().sum::<f64>() > total {
            lo = mid;
        } else {
            hi = mid;
            best = fm;
        }
    }
    (best, converged, max_sweeps - budget)
}

/// Clamps each fraction to `cap`, then scales the vector so its sum stays
/// strictly below `total`, leaving a margin for summation rounding.
fn enforce_caps(mut f: Vec<f64>, cap: f64, total: f64) -> Vec<f64> {
    for x in &mut f {
        *x = x.clamp(0.0, cap);
    }
    let sum: f64 = f.iter().sum();
    let limit = total * (1.0 - 1e-12);
    if sum > limit {
        let c = limit / sum;
        for x in &mut f {
            *x *= c;
        }
    }
    f
}

/// Gaussian elimination with partial pivoting. `None` if the matrix is singular.
fn solve_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        let pivot_abs = a[pivot][col].abs();
        if pivot_abs.is_nan() || pivot_abs <= 1e-300 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..n {
            let factor = a[row][col] / a[col][col];
            for c in col..n {
                let v = a[col][c];
                a[row][c] -= factor * v;
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let tail: f64 = a[row][row + 1..]
            .iter()
            .zip(&x[row + 1..])
            .map(|(aij, xj)| aij * xj)
            .sum();
        x[row] = (b[row] - tail) / a[row][row];
    }
    Some(x)
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}
