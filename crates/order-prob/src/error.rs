use std::fmt;

/// Errors for invalid input. No function panics on user input.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// Fewer runners than the function needs.
    TooFewRunners { required: usize, found: usize },
    /// Two inputs that must match in length do not.
    LengthMismatch { expected: usize, found: usize },
    /// A value is NaN or infinite. The payload names the input.
    NonFinite(&'static str),
    /// A value is outside its valid range. The payload states the rule.
    OutOfRange(&'static str),
    /// Probabilities do not sum to 1 within 1e-9.
    ProbabilitySum(f64),
    /// A runner index is not below the number of runners.
    IndexOutOfRange { index: usize, runners: usize },
    /// Two positions in one call name the same runner.
    RepeatedIndex,
    /// A pair matrix is not symmetric. Holds the first offending `(row, column)`.
    NotSymmetric(usize, usize),
    /// A conditional denominator is zero, so the probability is undefined.
    Degenerate(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::TooFewRunners { required, found } => {
                write!(f, "need at least {required} runners, got {found}")
            }
            Error::LengthMismatch { expected, found } => {
                write!(f, "length mismatch: expected {expected}, found {found}")
            }
            Error::NonFinite(what) => write!(f, "{what} is not finite"),
            Error::OutOfRange(rule) => write!(f, "out of range: {rule}"),
            Error::ProbabilitySum(s) => write!(f, "probabilities sum to {s}, not 1"),
            Error::IndexOutOfRange { index, runners } => {
                write!(
                    f,
                    "runner index {index} is out of range for {runners} runners"
                )
            }
            Error::RepeatedIndex => write!(f, "runner indices must be distinct"),
            Error::NotSymmetric(i, j) => write!(f, "matrix is not symmetric at ({i}, {j})"),
            Error::Degenerate(what) => write!(f, "{what} is undefined"),
        }
    }
}

impl std::error::Error for Error {}
