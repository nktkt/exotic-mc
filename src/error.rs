use thiserror::Error;

#[derive(Debug, Error)]
pub enum McError {
    #[error("Invalid parameter: {field} = {value} -- {reason}")]
    InvalidParameter {
        field: &'static str,
        value: String,
        reason: &'static str,
    },
    #[error("Numerical instability: {0}")]
    NumericalInstability(String),
    #[error("Convergence failure: {0}")]
    ConvergenceFailure(String),
    #[error("Dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },
}

pub type McResult<T> = Result<T, McError>;
