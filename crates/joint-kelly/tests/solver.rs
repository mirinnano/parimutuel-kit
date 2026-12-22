use joint_kelly::{returns_from_bets, round_to_units, solve, solve_bets, Bet, Error, Options};

/// Linear congruential generator, so the random problems are reproducible.
struct Lcg(u64);

impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

fn uncapped() -> Options {
    Options {
        max_fraction_per_bet: 1.0,
        max_total_fraction: 1.0,
        kelly_multiplier: 1.0,
        ..Options::default()
    }
}

fn log_growth(probs: &[f64], returns: &[Vec<f64>], f: &[f64]) -> f64 {
    probs
        .iter()
        .enumerate()
        .map(|(s, &p)| {
            let wealth = 1.0 - f.iter().sum::<f64>()
                + returns[s].iter().zip(f).map(|(r, x)| r * x).sum::<f64>();
            p * wealth.ln()
        })
        .sum()
}

/// Checks the KKT conditions for `max F(f)` over the box and the sum cap,
/// using a gradient computed here rather than by the solver.
fn satisfies_kkt(probs: &[f64], returns: &[Vec<f64>], f: &[f64], cap: f64, total: f64) -> bool {
    let tol = 1e-6;
    let sum: f64 = f.iter().sum();
    let k = f.len();
    let mut grad = vec![0.0; k];
    for (s, row) in returns.iter().enumerate() {
        let wealth = 1.0 - sum + row.iter().zip(f).map(|(r, x)| r * x).sum::<f64>();
        for j in 0..k {
            grad[j] += probs[s] * (row[j] - 1.0) / wealth;
        }
    }
    // A multiplier lam >= 0 must satisfy every coordinate's condition.
    let mut lo = 0.0_f64;
    let mut hi = f64::INFINITY;
    for j in 0..k {
        if f[j] <= 1e-9 {
            lo = lo.max(grad[j] - tol);
        } else if f[j] >= cap - 1e-9 {
            hi = hi.min(grad[j] + tol);
        } else {
            lo = lo.max(grad[j] - tol);
            hi = hi.min(grad[j] + tol);
        }
    }
    if lo > hi + 1e-9 {
        return false;
    }
    // If the sum cap is slack, lam must be 0.
    if total - sum > 1e-7 {
        return lo <= 1e-9 && hi >= -1e-9;
    }
    true
}

#[test]
fn single_bet_matches_closed_form() {
    for &(p, o) in &[(0.3, 4.0), (0.5, 2.5), (0.12, 12.0), (0.05, 30.0)] {
        let probs = [p, 1.0 - p];
        let returns = vec![vec![o], vec![0.0]];
        let sol = solve(&probs, &returns, &uncapped()).unwrap();
        assert!(sol.converged);
        let closed = (p * o - 1.0) / (o - 1.0);
        assert!(
            (sol.fractions[0] - closed).abs() < 1e-9,
            "p={p} o={o}: got {} want {closed}",
            sol.fractions[0]
        );
    }
}

#[test]
fn no_edge_gives_zero() {
    let sol = solve(&[0.2, 0.8], &[vec![3.0], vec![0.0]], &uncapped()).unwrap();
    assert!(sol.converged);
    assert_eq!(sol.fractions, vec![0.0]);
    // Fair odds (p * o = 1) leave the optimum at the boundary.
    let fair = solve(&[0.25, 0.75], &[vec![4.0], vec![0.0]], &uncapped()).unwrap();
    assert_eq!(fair.fractions, vec![0.0]);
}

#[test]
fn mutually_exclusive_bets_match_grid() {
    let probs = [0.30, 0.25, 0.20, 0.25];
    let bets = [
        Bet {
            gross_odds: 3.6,
            winning_outcomes: vec![0],
        },
        Bet {
            gross_odds: 4.2,
            winning_outcomes: vec![1],
        },
    ];
    let opts = Options {
        max_fraction_per_bet: 0.6,
        max_total_fraction: 0.8,
        kelly_multiplier: 1.0,
        ..Options::default()
    };
    let sol = solve_bets(&probs, &bets, &opts).unwrap();
    assert!(sol.converged);
    let returns = returns_from_bets(4, &bets).unwrap();
    let grid = 0.002;
    let steps = (0.6 / grid) as usize;
    let mut best = f64::NEG_INFINITY;
    let mut best_f = (0.0, 0.0);
    for i in 0..=steps {
        for j in 0..=steps {
            let f = [i as f64 * grid, j as f64 * grid];
            if f[0] + f[1] > 0.8 {
                continue;
            }
            let v = log_growth(&probs, &returns, &f);
            if v > best {
                best = v;
                best_f = (f[0], f[1]);
            }
        }
    }
    let solver_value = log_growth(&probs, &returns, &sol.fractions);
    assert!(
        solver_value >= best - 1e-12,
        "solver {solver_value} < grid {best}"
    );
    assert!(
        solver_value - best < 1e-5,
        "gap too large: {}",
        solver_value - best
    );
    assert!((sol.fractions[0] - best_f.0).abs() <= 2.0 * grid);
    assert!((sol.fractions[1] - best_f.1).abs() <= 2.0 * grid);
}

#[test]
fn overlapping_bets_match_grid() {
    // Outcomes are ordered (first, second) pairs of runners A, B, C.
    // 0=AB 1=BA 2=AC 3=CA 4=BC 5=CB
    let probs = [0.16, 0.12, 0.22, 0.10, 0.25, 0.15];
    let bets = [
        // Win A: A finishes first.
        Bet {
            gross_odds: 4.4,
            winning_outcomes: vec![0, 2],
        },
        // Quinella A-B: A and B fill the top two in either order.
        Bet {
            gross_odds: 9.0,
            winning_outcomes: vec![0, 1],
        },
    ];
    let opts = Options {
        max_fraction_per_bet: 0.5,
        max_total_fraction: 0.6,
        kelly_multiplier: 1.0,
        ..Options::default()
    };
    let sol = solve_bets(&probs, &bets, &opts).unwrap();
    assert!(sol.converged);
    let returns = returns_from_bets(6, &bets).unwrap();
    let grid = 0.002;
    let steps = (0.5 / grid) as usize;
    let mut best = f64::NEG_INFINITY;
    for i in 0..=steps {
        for j in 0..=steps {
            let f = [i as f64 * grid, j as f64 * grid];
            if f[0] + f[1] > 0.6 {
                continue;
            }
            best = best.max(log_growth(&probs, &returns, &f));
        }
    }
    let solver_value = log_growth(&probs, &returns, &sol.fractions);
    assert!(
        solver_value >= best - 1e-12,
        "solver {solver_value} < grid {best}"
    );
    assert!(
        solver_value - best < 1e-5,
        "gap too large: {}",
        solver_value - best
    );
}

#[test]
fn kkt_holds_on_random_problems() {
    let mut rng = Lcg(20260401);
    let mut with_stake = 0;
    let runs = 300;
    for _ in 0..runs {
        let outcomes = 3 + (rng.next_f64() * 6.0) as usize;
        let mut probs: Vec<f64> = (0..outcomes).map(|_| rng.range(0.02, 1.0)).collect();
        let total: f64 = probs.iter().sum();
        for p in &mut probs {
            *p /= total;
        }
        let bets_n = 1 + (rng.next_f64() * 4.0) as usize;
        let mut bets = Vec::new();
        for _ in 0..bets_n {
            let mut winners: Vec<usize> = (0..outcomes).filter(|_| rng.next_f64() < 0.3).collect();
            if winners.is_empty() {
                winners.push((rng.next_f64() * outcomes as f64) as usize % outcomes);
            }
            bets.push(Bet {
                gross_odds: rng.range(1.5, 40.0),
                winning_outcomes: winners,
            });
        }
        let opts = Options {
            max_fraction_per_bet: 0.3,
            max_total_fraction: 0.5,
            kelly_multiplier: 1.0,
            tolerance: 1e-11,
            max_sweeps: 200_000,
            ..Options::default()
        };
        let sol = solve_bets(&probs, &bets, &opts).unwrap();
        assert!(sol.converged, "did not converge after {} steps", sol.sweeps);
        let returns = returns_from_bets(outcomes, &bets).unwrap();
        assert!(
            satisfies_kkt(&probs, &returns, &sol.fractions, 0.3, 0.5),
            "KKT violated: probs={probs:?} f={:?}",
            sol.fractions
        );
        if sol.fractions.iter().any(|&x| x > 1e-6) {
            with_stake += 1;
        }
    }
    assert!(
        with_stake >= 20,
        "too few problems with a non-zero stake: {with_stake}"
    );
}

#[test]
fn caps_hold_on_random_problems() {
    let mut rng = Lcg(7);
    for _ in 0..200 {
        let outcomes = 2 + (rng.next_f64() * 8.0) as usize;
        let mut probs: Vec<f64> = (0..outcomes).map(|_| rng.range(0.01, 1.0)).collect();
        let total: f64 = probs.iter().sum();
        for p in &mut probs {
            *p /= total;
        }
        let returns: Vec<Vec<f64>> = (0..outcomes)
            .map(|_| {
                (0..3)
                    .map(|_| {
                        if rng.next_f64() < 0.4 {
                            rng.range(1.0, 80.0)
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        let opts = Options {
            max_fraction_per_bet: 0.07,
            max_total_fraction: 0.11,
            kelly_multiplier: 0.9,
            ..Options::default()
        };
        let sol = solve(&probs, &returns, &opts).unwrap();
        for &f in &sol.fractions {
            assert!((0.0..=0.07 * 0.9).contains(&f), "per-bet cap broken: {f}");
        }
        let sum: f64 = sol.fractions.iter().sum();
        assert!(sum <= 0.11 * 0.9, "total cap broken: {sum}");
    }
}

#[test]
fn multiplier_scales_result() {
    let probs = [0.4, 0.6];
    let returns = vec![vec![3.0], vec![0.0]];
    let full = solve(&probs, &returns, &uncapped()).unwrap().fractions[0];
    let half_opts = Options {
        kelly_multiplier: 0.5,
        ..uncapped()
    };
    let half = solve(&probs, &returns, &half_opts).unwrap().fractions[0];
    assert!((half - 0.5 * full).abs() < 1e-12);
}

#[test]
fn invalid_input_returns_errors() {
    let o = Options::default();
    assert_eq!(solve(&[], &[], &o), Err(Error::Empty));
    assert!(matches!(
        solve(&[0.5, 0.5], &[vec![2.0]], &o),
        Err(Error::LengthMismatch { .. })
    ));
    assert!(matches!(
        solve(&[0.5, f64::NAN], &[vec![2.0], vec![0.0]], &o),
        Err(Error::NonFinite(_))
    ));
    assert!(matches!(
        solve(&[0.7, 0.7], &[vec![2.0], vec![0.0]], &o),
        Err(Error::ProbabilitySum(_))
    ));
    assert!(matches!(
        solve(&[1.2, -0.2], &[vec![2.0], vec![0.0]], &o),
        Err(Error::Negative(_))
    ));
    assert!(matches!(
        solve(&[0.5, 0.5], &[vec![2.0, 1.0], vec![0.0]], &o),
        Err(Error::LengthMismatch { .. })
    ));
    assert!(matches!(
        solve(&[0.5, 0.5], &[vec![f64::INFINITY], vec![0.0]], &o),
        Err(Error::NonFinite(_))
    ));
    let bad = Options {
        max_total_fraction: 0.0,
        ..o
    };
    assert!(matches!(
        solve(&[0.5, 0.5], &[vec![2.0], vec![0.0]], &bad),
        Err(Error::InvalidOption(_))
    ));
    let bad = Options { max_sweeps: 0, ..o };
    assert!(matches!(
        solve(&[0.5, 0.5], &[vec![2.0], vec![0.0]], &bad),
        Err(Error::InvalidOption(_))
    ));
    let bad = Options {
        kelly_multiplier: 1.5,
        ..o
    };
    assert!(matches!(
        solve(&[0.5, 0.5], &[vec![2.0], vec![0.0]], &bad),
        Err(Error::InvalidOption(_))
    ));

    let bets = [Bet {
        gross_odds: 3.0,
        winning_outcomes: vec![5],
    }];
    assert!(matches!(
        solve_bets(&[0.5, 0.5], &bets, &o),
        Err(Error::OutcomeOutOfRange { bet: 0, outcome: 5 })
    ));
    let bets = [Bet {
        gross_odds: 3.0,
        winning_outcomes: vec![1, 1],
    }];
    assert!(matches!(
        solve_bets(&[0.5, 0.5], &bets, &o),
        Err(Error::DuplicateOutcome { .. })
    ));
    let bets = [Bet {
        gross_odds: -1.0,
        winning_outcomes: vec![0],
    }];
    assert!(matches!(
        solve_bets(&[0.5, 0.5], &bets, &o),
        Err(Error::Negative(_))
    ));
    assert_eq!(solve_bets(&[0.5, 0.5], &[], &o), Err(Error::Empty));
}

#[test]
fn rounding_gives_whole_units_within_cap() {
    let f = [0.0337, 0.0412, 0.0199];
    let units = round_to_units(&f, 100_000.0, 100.0, 0.10).unwrap();
    assert_eq!(units, round_to_units(&f, 100_000.0, 100.0, 0.10).unwrap());
    assert_eq!(units, vec![33, 41, 19]);

    let big = [0.4, 0.4, 0.4];
    for max_total in [0.05, 0.1, 0.123, 0.3, 1.0] {
        let u = round_to_units(&big, 77_777.0, 100.0, max_total).unwrap();
        let sum: u64 = u.iter().sum();
        assert!(
            sum as f64 * 100.0 <= max_total * 77_777.0 + 1e-7,
            "over cap at {max_total}"
        );
    }
    assert_eq!(
        round_to_units(&[0.1], 1_000.0, 10.0, 0.1).unwrap(),
        vec![10]
    );

    assert!(round_to_units(&[-0.1], 1.0, 1.0, 0.5).is_err());
    assert!(round_to_units(&[0.1], 1.0, 0.0, 0.5).is_err());
    assert!(round_to_units(&[f64::NAN], 1.0, 1.0, 0.5).is_err());
    assert!(round_to_units(&[0.1], 1.0, 1.0, 1.5).is_err());
    assert!(round_to_units(&[0.1], 1e300, 1.0, 0.5).is_err());
}
