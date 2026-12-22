use joint_kelly::{round_to_units, solve_bets, Bet, Options};

#[test]
fn readme_example() {
    // Outcomes: 0 = A wins, 1 = B wins, 2 = C wins.
    let probs = [0.5, 0.3, 0.2];
    let bets = [
        Bet {
            gross_odds: 2.4,
            winning_outcomes: vec![0],
        },
        Bet {
            gross_odds: 4.0,
            winning_outcomes: vec![0, 1],
        },
    ];
    let options = Options {
        max_fraction_per_bet: 0.5,
        max_total_fraction: 0.5,
        kelly_multiplier: 0.5,
        ..Options::default()
    };
    let sol = solve_bets(&probs, &bets, &options).unwrap();
    assert!(sol.converged);
    assert!(sol.fractions[0].abs() < 1e-9);
    assert!((sol.fractions[1] - 0.25).abs() < 1e-9);
    let units = round_to_units(&sol.fractions, 100_000.0, 100.0, 0.25).unwrap();
    assert_eq!(units, vec![0, 250]);
}
