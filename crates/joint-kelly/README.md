# joint-kelly

Stake fractions for several bets on one event whose outcomes overlap, such as a win bet on A and a quinella on A-B. The crate maximises expected log growth `E[ln(1 - Σf + Σ R f)]` under a cap per bet and a cap on the total.

## Example

```rust
use joint_kelly::{round_to_units, solve_bets, Bet, Options};

// Outcomes: 0 = A wins, 1 = B wins, 2 = C wins.
let probs = [0.5, 0.3, 0.2];
let bets = [
    Bet { gross_odds: 2.4, winning_outcomes: vec![0] },
    Bet { gross_odds: 4.0, winning_outcomes: vec![0, 1] },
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
```

The win bet on A has positive value on its own. The optimiser still gives it zero, because the quinella already pays in the outcome where A wins, and the quinella's gradient is higher. The example is checked by `tests/readme.rs`.

## Interface

- `solve_bets(probabilities, bets, options)` takes a list of `Bet { gross_odds, winning_outcomes }`. `gross_odds` is the total return per unit staked, stake included.
- `solve(probabilities, returns, options)` takes the return matrix `returns[outcome][bet]` directly.
- `Options` holds the caps, the Kelly multiplier, the tolerance and the sweep limit. The defaults are examples, not recommendations.
- `Solution` holds `fractions` (after the multiplier), `expected_log_growth`, `converged` and `sweeps`.
- `round_to_units(fractions, bankroll, unit, max_total)` converts fractions into whole units. The total never exceeds `max_total * bankroll`, up to a 1e-9 unit tolerance for values that are an integer in exact arithmetic.
- Invalid input returns `Error`. Nothing panics on user input.

## Limits

The maths does not create an edge. Kelly staking assumes the probabilities are right. With wrong probabilities it loses money.

The solver is a projected Newton method on the per-bet box, with bisection on the multiplier of the total cap. `converged` is false if the sweep limit is reached first. On ill-conditioned problems rounding can stop the solver before `tolerance`; a gradient residual of up to 1e-7 is then accepted. Fractions below 1e-12 are reported as 0.

The crate handles one event. It does not model dependence between events.
