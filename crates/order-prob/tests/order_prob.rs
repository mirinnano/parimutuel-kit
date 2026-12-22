use order_prob::{
    break_even_probability, expected_value, implied_power, implied_proportional, pool_odds,
    symmetric_ipf, Error, Harville,
};

/// Linear congruential generator, so random inputs are reproducible.
struct Lcg(u64);

impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn random_win(rng: &mut Lcg, n: usize) -> Vec<f64> {
    let raw: Vec<f64> = (0..n).map(|_| 0.05 + rng.next_f64()).collect();
    let total: f64 = raw.iter().sum();
    raw.iter().map(|x| x / total).collect()
}

/// Every ordering of `0..n`, with the chain-rule probability computed directly.
fn enumerate_orders(win: &[f64]) -> Vec<(Vec<usize>, f64)> {
    fn rec(win: &[f64], used: &mut Vec<usize>, prob: f64, out: &mut Vec<(Vec<usize>, f64)>) {
        if used.len() == win.len() {
            out.push((used.clone(), prob));
            return;
        }
        let taken: f64 = used.iter().map(|&i| win[i]).sum();
        for i in 0..win.len() {
            if used.contains(&i) {
                continue;
            }
            let step = win[i] / (1.0 - taken);
            used.push(i);
            rec(win, used, prob * step, out);
            used.pop();
        }
    }
    let mut out = Vec::new();
    rec(win, &mut Vec::new(), 1.0, &mut out);
    out
}

#[test]
fn harville_sums_hold_for_several_field_sizes() {
    let mut rng = Lcg(11);
    for n in [3usize, 4, 6, 9, 14] {
        let win = random_win(&mut rng, n);
        let h = Harville::new(&win).unwrap();
        let mut pairs = 0.0;
        let mut ordered = 0.0;
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    ordered += h.exact_pair(i, j).unwrap();
                }
            }
        }
        for i in 0..n {
            for j in i + 1..n {
                pairs += h.unordered_pair(i, j).unwrap();
            }
        }
        assert!((ordered - 1.0).abs() < 1e-12, "n={n} exact pairs {ordered}");
        assert!((pairs - 1.0).abs() < 1e-12, "n={n} unordered pairs {pairs}");

        let mut trios = 0.0;
        let mut wide = 0.0;
        let mut top3 = 0.0;
        for i in 0..n {
            top3 += h.top3(i).unwrap();
            for j in i + 1..n {
                wide += h.wide(i, j).unwrap();
                for k in j + 1..n {
                    trios += h.unordered_trio(i, j, k).unwrap();
                }
            }
        }
        assert!((trios - 1.0).abs() < 1e-12, "n={n} unordered trios {trios}");
        assert!((wide - 3.0).abs() < 1e-12, "n={n} wide {wide}");
        assert!((top3 - 3.0).abs() < 1e-12, "n={n} top3 {top3}");
    }
}

#[test]
fn harville_matches_enumeration_for_five_runners() {
    let win = [0.32, 0.25, 0.2, 0.13, 0.10];
    let h = Harville::new(&win).unwrap();
    let orders = enumerate_orders(&win);
    assert_eq!(orders.len(), 120);
    let total: f64 = orders.iter().map(|(_, p)| p).sum();
    assert!((total - 1.0).abs() < 1e-12);

    for i in 0..5 {
        for j in 0..5 {
            if i == j {
                continue;
            }
            let want: f64 = orders
                .iter()
                .filter(|(o, _)| o[0] == i && o[1] == j)
                .map(|(_, p)| p)
                .sum();
            assert!(
                (h.exact_pair(i, j).unwrap() - want).abs() < 1e-12,
                "exact_pair({i},{j})"
            );
        }
    }
    for (order, p) in &orders {
        let got = h.exact_trio(order[0], order[1], order[2]).unwrap();
        let want: f64 = orders
            .iter()
            .filter(|(o, _)| o[0] == order[0] && o[1] == order[1] && o[2] == order[2])
            .map(|(_, q)| q)
            .sum();
        assert!((got - want).abs() < 1e-12);
        assert!(got >= *p - 1e-15);
    }
    for a in 0..5 {
        let want_top3: f64 = orders
            .iter()
            .filter(|(o, _)| o[..3].contains(&a))
            .map(|(_, p)| p)
            .sum();
        assert!((h.top3(a).unwrap() - want_top3).abs() < 1e-12, "top3({a})");
    }
    for a in 0..5 {
        for b in a + 1..5 {
            let want_wide: f64 = orders
                .iter()
                .filter(|(o, _)| o[..3].contains(&a) && o[..3].contains(&b))
                .map(|(_, p)| p)
                .sum();
            assert!(
                (h.wide(a, b).unwrap() - want_wide).abs() < 1e-12,
                "wide({a},{b})"
            );
            let want_pair: f64 = orders
                .iter()
                .filter(|(o, _)| o[..2].contains(&a) && o[..2].contains(&b))
                .map(|(_, p)| p)
                .sum();
            assert!((h.unordered_pair(a, b).unwrap() - want_pair).abs() < 1e-12);
        }
    }
    let want_trio: f64 = orders
        .iter()
        .filter(|(o, _)| o[..3].contains(&0) && o[..3].contains(&2) && o[..3].contains(&4))
        .map(|(_, p)| p)
        .sum();
    assert!((h.unordered_trio(0, 2, 4).unwrap() - want_trio).abs() < 1e-12);
}

#[test]
fn unit_exponents_equal_plain_harville() {
    let mut rng = Lcg(5);
    let win = random_win(&mut rng, 7);
    let plain = Harville::new(&win).unwrap();
    let explicit = Harville::with_exponents(&win, 1.0, 1.0).unwrap();
    for i in 0..7 {
        for j in 0..7 {
            if i != j {
                assert_eq!(
                    plain.exact_pair(i, j).unwrap(),
                    explicit.exact_pair(i, j).unwrap()
                );
            }
        }
    }
    assert_eq!(plain.top3(2).unwrap(), explicit.top3(2).unwrap());
}

#[test]
fn exponents_keep_the_sums() {
    let mut rng = Lcg(9);
    let win = random_win(&mut rng, 6);
    let h = Harville::with_exponents(&win, 0.7, 1.3).unwrap();
    let mut ordered = 0.0;
    for i in 0..6 {
        for j in 0..6 {
            if i != j {
                ordered += h.exact_pair(i, j).unwrap();
            }
        }
    }
    assert!((ordered - 1.0).abs() < 1e-12);
    let mut trios = 0.0;
    for i in 0..6 {
        for j in 0..6 {
            for k in 0..6 {
                if i != j && j != k && i != k {
                    trios += h.exact_trio(i, j, k).unwrap();
                }
            }
        }
    }
    assert!((trios - 1.0).abs() < 1e-12, "trios {trios}");
}

#[test]
fn power_method_sums_to_one_and_keeps_order() {
    let odds = [1.8, 3.5, 4.0, 9.0, 25.0, 60.0];
    let p = implied_power(&odds).unwrap();
    assert!((p.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    for w in p.probabilities.windows(2) {
        assert!(w[0] > w[1]);
    }
    let raw: f64 = odds.iter().map(|o| (1.0 / o).powf(p.exponent)).sum();
    assert!((raw - 1.0).abs() < 1e-9);
    assert!(p.exponent > 1.0);
    let prop = implied_proportional(&odds).unwrap();
    assert!((prop.overround - p.overround).abs() < 1e-15);
    // Favourites gain and longshots lose relative to proportional normalisation.
    assert!(p.probabilities[0] > prop.probabilities[0]);
    assert!(p.probabilities[5] < prop.probabilities[5]);
}

#[test]
fn proportional_sums_to_one_and_reports_overround() {
    let odds = [2.0, 3.0, 4.0];
    let imp = implied_proportional(&odds).unwrap();
    assert!((imp.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!((imp.overround - (0.5 + 1.0 / 3.0 + 0.25)).abs() < 1e-12);
}

#[test]
fn symmetric_ipf_keeps_marginals_on_random_matrices() {
    let mut rng = Lcg(31);
    for n in [3usize, 4, 5, 8] {
        for _ in 0..50 {
            let mut m = vec![vec![0.0; n]; n];
            let mut total = 0.0;
            for i in 0..n {
                for j in i + 1..n {
                    let v = 0.01 + rng.next_f64();
                    m[i][j] = v;
                    m[j][i] = v;
                    total += 2.0 * v;
                }
            }
            for row in &mut m {
                for v in row.iter_mut() {
                    *v /= total;
                }
            }
            let fit = symmetric_ipf(&m).unwrap();
            assert!(
                fit.converged,
                "n={n} did not converge in {} rounds",
                fit.iterations
            );
            for (i, (row, fitted_row)) in m.iter().zip(&fit.fitted).enumerate() {
                let want: f64 = row.iter().sum();
                let got: f64 = fitted_row.iter().sum();
                assert!((got - want).abs() < 1e-9, "n={n} row {i}: {got} vs {want}");
            }
            let total_fit: f64 = fit.fitted.iter().flatten().sum();
            assert!((total_fit - 1.0).abs() < 1e-12);
            for (i, row) in fit.log_ratio.iter().enumerate() {
                for (j, lr) in row.iter().enumerate() {
                    if let Some(lr) = lr {
                        assert!((lr - (m[i][j] / fit.fitted[i][j]).ln()).abs() < 1e-12);
                    }
                }
            }
        }
    }
}

#[test]
fn value_helpers_and_pool_odds() {
    assert!((expected_value(0.3, 4.0).unwrap() - 0.2).abs() < 1e-12);
    assert!((break_even_probability(4.0).unwrap() - 0.25).abs() < 1e-12);
    assert!((pool_odds(0.2, 0.2).unwrap() - 4.0).abs() < 1e-12);
    // Betting at the pool's own probabilities loses exactly the takeout.
    for share in [0.05, 0.3, 0.8] {
        let odds = pool_odds(share, 0.2).unwrap();
        assert!((expected_value(share, odds).unwrap() + 0.2).abs() < 1e-12);
    }
    // Odds of a whole pool give back the shares and the takeout.
    let shares = [0.5, 0.3, 0.2];
    let odds: Vec<f64> = shares
        .iter()
        .map(|&s| pool_odds(s, 0.25).unwrap())
        .collect();
    let implied = implied_proportional(&odds).unwrap();
    assert!((1.0 - 1.0 / implied.overround - 0.25).abs() < 1e-12);
    for (p, s) in implied.probabilities.iter().zip(shares) {
        assert!((p - s).abs() < 1e-12);
    }
}

#[test]
fn odds_of_one_are_accepted() {
    assert_eq!(expected_value(0.9, 1.0).unwrap(), 0.9 - 1.0);
    assert!(implied_proportional(&[1.0, 8.0]).is_ok());
    assert!(matches!(
        implied_power(&[1.0, 8.0]),
        Err(Error::Degenerate(_))
    ));
}

#[test]
fn two_runners_work_where_they_make_sense() {
    let h = Harville::new(&[0.6, 0.4]).unwrap();
    assert!((h.exact_pair(0, 1).unwrap() - 0.6 * 0.4 / 0.4).abs() < 1e-12);
    assert!((h.exact_pair(1, 0).unwrap() - 0.4 * 0.6 / 0.6).abs() < 1e-12);
    assert!((h.unordered_pair(0, 1).unwrap() - 1.0).abs() < 1e-12);
    assert!(matches!(
        h.top3(0),
        Err(Error::TooFewRunners { required: 3, .. })
    ));
    assert!(matches!(
        h.wide(0, 1),
        Err(Error::TooFewRunners { required: 3, .. })
    ));
    assert!(matches!(
        h.unordered_trio(0, 1, 0),
        Err(Error::RepeatedIndex)
    ));
    assert!(implied_proportional(&[2.0]).is_err());
}

#[test]
fn invalid_input_returns_errors() {
    assert!(matches!(
        Harville::new(&[0.5]),
        Err(Error::TooFewRunners { .. })
    ));
    assert!(matches!(
        Harville::new(&[0.5, 0.6]),
        Err(Error::ProbabilitySum(_))
    ));
    assert!(matches!(
        Harville::new(&[1.5, -0.5]),
        Err(Error::OutOfRange(_))
    ));
    assert!(matches!(
        Harville::new(&[f64::NAN, 1.0]),
        Err(Error::NonFinite(_))
    ));
    assert!(matches!(
        Harville::with_exponents(&[0.5, 0.5], 0.0, 1.0),
        Err(Error::OutOfRange(_))
    ));
    assert!(matches!(
        Harville::with_exponents(&[0.5, 0.5], 1.0, -2.0),
        Err(Error::OutOfRange(_))
    ));
    let h = Harville::new(&[0.5, 0.3, 0.2]).unwrap();
    assert!(matches!(
        h.exact_pair(0, 3),
        Err(Error::IndexOutOfRange {
            index: 3,
            runners: 3
        })
    ));
    assert!(matches!(h.exact_pair(1, 1), Err(Error::RepeatedIndex)));
    let degenerate = Harville::new(&[1.0, 0.0, 0.0]).unwrap();
    assert!(matches!(
        degenerate.exact_pair(0, 1),
        Err(Error::Degenerate(_))
    ));

    assert!(matches!(
        implied_proportional(&[]),
        Err(Error::TooFewRunners { .. })
    ));
    assert!(matches!(
        implied_proportional(&[2.0, 0.9]),
        Err(Error::OutOfRange(_))
    ));
    assert!(matches!(
        implied_power(&[2.0, f64::INFINITY]),
        Err(Error::NonFinite(_))
    ));
    assert!(matches!(
        break_even_probability(0.9),
        Err(Error::OutOfRange(_))
    ));
    assert!(matches!(
        expected_value(1.2, 3.0),
        Err(Error::OutOfRange(_))
    ));
    assert!(matches!(pool_odds(0.0, 0.2), Err(Error::Degenerate(_))));
    assert!(matches!(pool_odds(0.5, 1.0), Err(Error::OutOfRange(_))));

    assert!(matches!(
        symmetric_ipf(&[vec![0.0, 1.0]]),
        Err(Error::TooFewRunners { .. })
    ));
    assert!(matches!(
        symmetric_ipf(&[vec![0.1, 0.5], vec![0.5, 0.0]]),
        Err(Error::OutOfRange(_))
    ));
    assert!(matches!(
        symmetric_ipf(&[vec![0.0, 0.6], vec![0.4, 0.0]]),
        Err(Error::NotSymmetric(0, 1))
    ));
    assert!(matches!(
        symmetric_ipf(&[vec![0.0, 0.6], vec![0.6, 0.0]]),
        Err(Error::ProbabilitySum(_))
    ));
    assert!(matches!(
        symmetric_ipf(&[vec![0.0, 0.5], vec![0.5, 0.0], vec![0.0, 0.0]]),
        Err(Error::LengthMismatch { .. })
    ));
}
