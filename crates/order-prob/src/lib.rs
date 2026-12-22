//! Probabilities and values for odds-based wagering.
//!
//! - Implied probabilities from decimal odds, by proportional or power normalisation.
//! - Harville order probabilities, with optional exponents on the second and third places.
//! - A symmetric product fit to a pair probability matrix.
//! - Expected value, break-even probability and the odds a pool pays.
//!
//! These functions turn probabilities into numbers. They do not create an edge.
//! Harville is known to be biased for second and third places.
//!
//! ```
//! use order_prob::{implied_proportional, Harville};
//!
//! let implied = implied_proportional(&[2.0, 3.0, 4.0]).unwrap();
//! assert!((implied.overround - 1.08333).abs() < 1e-4);
//! assert!((implied.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
//!
//! let harville = Harville::new(&[0.5, 0.3, 0.2]).unwrap();
//! assert!((harville.exact_pair(0, 1).unwrap() - 0.3).abs() < 1e-12);
//! ```

#![forbid(unsafe_code)]

mod error;
mod harville;
mod implied;
mod ipf;
mod value;

pub use error::Error;
pub use harville::Harville;
pub use implied::{implied_power, implied_proportional, Implied, PowerImplied};
pub use ipf::{symmetric_ipf, PairFit};
pub use value::{break_even_probability, expected_value, pool_odds};
