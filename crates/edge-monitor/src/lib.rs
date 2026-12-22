#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub mod calibrate;
pub mod feed;
mod rules;
mod score;

use std::fmt;

pub use calibrate::{calibrate_returns, calibrate_scores, Calibration};
pub use feed::{is_frozen, FrozenWindow};
pub use rules::{Monitor, RollingMean, RollingReturn, RuleState, Severity, Status};
pub use score::log_score_diff;

/// Input validation errors. No function in this crate panics on bad input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Error {
    LengthMismatch {
        model: usize,
        market: usize,
    },
    TooFewOutcomes {
        len: usize,
    },
    WinnerOutOfRange {
        winner: usize,
        len: usize,
    },
    /// Negative or non-finite probability.
    InvalidProbability {
        index: usize,
        value: f64,
    },
    /// Sum of the probabilities is zero or not finite.
    InvalidTotal {
        side: Side,
    },
    /// The winner has probability zero after normalisation.
    ZeroWinnerProbability {
        side: Side,
    },
    NonFiniteValue,
    InvalidParameter {
        name: &'static str,
        reason: &'static str,
    },
    /// Fewer ids in both snapshots than `min_shared`.
    TooFewShared {
        shared: usize,
        required: usize,
    },
    NoBlocks,
    EmptyBlock {
        index: usize,
    },
}

/// Which side of a comparison an error refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Model,
    Market,
}

impl fmt::Display for Side {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Side::Model => write!(f, "model"),
            Side::Market => write!(f, "market"),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::LengthMismatch { model, market } => write!(
                f,
                "probability lengths differ (model {model}, market {market})"
            ),
            Error::TooFewOutcomes { len } => write!(f, "at least 2 outcomes are needed, got {len}"),
            Error::WinnerOutOfRange { winner, len } => write!(
                f,
                "winner index {winner} is out of range for {len} outcomes"
            ),
            Error::InvalidProbability { index, value } => {
                write!(f, "invalid probability at index {index}: {value}")
            }
            Error::InvalidTotal { side } => write!(
                f,
                "the {side} probabilities do not sum to a positive finite value"
            ),
            Error::ZeroWinnerProbability { side } => {
                write!(f, "the {side} probability of the winner is zero")
            }
            Error::NonFiniteValue => write!(f, "value is not finite"),
            Error::InvalidParameter { name, reason } => {
                write!(f, "invalid parameter {name}: {reason}")
            }
            Error::TooFewShared { shared, required } => write!(
                f,
                "only {shared} ids in both snapshots, {required} required"
            ),
            Error::NoBlocks => write!(f, "no history blocks given"),
            Error::EmptyBlock { index } => write!(f, "history block {index} is empty"),
        }
    }
}

impl std::error::Error for Error {}
