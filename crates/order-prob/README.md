# order-prob

Probabilities from decimal odds, Harville order probabilities, a symmetric product fit to a pair probability matrix, and small helpers for expected value and pool odds.

## Example

```rust
use order_prob::{implied_proportional, Harville};

let odds = [2.0, 3.0, 4.0, 8.0];
let implied = implied_proportional(&odds).unwrap();
assert!((implied.overround - 1.208333).abs() < 1e-6);

let harville = Harville::new(&implied.probabilities).unwrap();
assert!((harville.exact_pair(0, 1).unwrap() - 0.194726).abs() < 1e-6);
assert!((harville.top3(0).unwrap() - 0.925754).abs() < 1e-6);
assert!((harville.wide(0, 1).unwrap() - 0.774210).abs() < 1e-6);
```

The example is checked by `tests/readme.rs`.

## Interface

- `implied_proportional(odds)` returns `Implied { probabilities, overround }`. `overround` is the sum of `1 / odds`.
- `implied_power(odds)` solves `Σ (1 / odds)^k = 1` for `k` and returns `PowerImplied { probabilities, overround, exponent }`. With an overround above 1, `k > 1`, so favourites gain and longshots lose probability compared with proportional normalisation.
- `Harville::new(win)` and `Harville::with_exponents(win, second, third)`: `exact_pair`, `exact_trio`, `unordered_pair`, `unordered_trio`, `wide` and `top3`. The exponents apply to the second and third stage weights. `1.0` gives the classic model.
- `symmetric_ipf(pairs)` fits `a_i * a_j / Z` to a symmetric zero-diagonal matrix with entries summing to 1. It keeps the row sums, and returns `PairFit` with the factors, the fitted matrix and `ln(observed / fitted)` per pair.
- `expected_value(p, odds)` and `break_even_probability(odds)` take the odds as shown on the board. `pool_odds(share, takeout)` gives the odds a pool pays on a runner holding `share` of it.
- Invalid input returns `Error`. Nothing panics on user input.

## Limits

These functions do not create an edge. They convert probabilities into numbers, and the result is only as good as the probabilities put in.

Harville is known to be biased for second and third places. The exponents are a way to adjust for that, not a fitted correction. Use them only with your own validation.

`wide` and `top3` need at least three runners. Pair and order functions need two.

The symmetric fit matches the row sums when `converged` is true. It is not guaranteed to converge for every input, so check the flag.
