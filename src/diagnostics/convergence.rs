use crate::error::{McError, McResult};

/// Result of convergence diagnostics analysis.
#[derive(Debug, Clone)]
pub struct ConvergenceDiagnostics {
    /// Mean estimate at each batch checkpoint
    pub cumulative_estimates: Vec<f64>,
    /// Standard error at each batch checkpoint
    pub cumulative_std_errors: Vec<f64>,
    /// Sample sizes at each checkpoint
    pub sample_sizes: Vec<usize>,
    /// Overall standard error
    pub overall_std_error: f64,
    /// Empirical convergence rate (slope of log(SE) vs log(N))
    pub convergence_rate: f64,
}

/// Kahan compensated summation accumulator.
struct KahanSum {
    sum: f64,
    compensation: f64,
}

impl KahanSum {
    fn new() -> Self {
        Self {
            sum: 0.0,
            compensation: 0.0,
        }
    }

    fn add(&mut self, value: f64) {
        let y = value - self.compensation;
        let t = self.sum + y;
        self.compensation = (t - self.sum) - y;
        self.sum = t;
    }

    fn value(&self) -> f64 {
        self.sum
    }
}

/// Analyze convergence of Monte Carlo estimates using batch analysis.
///
/// `payoffs` contains the (discounted) payoff for each path.
/// `n_checkpoints` is the number of points at which to evaluate convergence.
pub fn analyze_convergence(
    payoffs: &[f64],
    n_checkpoints: usize,
) -> McResult<ConvergenceDiagnostics> {
    let n = payoffs.len();
    if n < 2 {
        return Err(McError::InvalidParameter {
            field: "payoffs.len()",
            value: n.to_string(),
            reason: "need at least 2 samples for convergence analysis",
        });
    }
    let n_checkpoints = n_checkpoints.max(2).min(n);

    let mut cumulative_estimates = Vec::with_capacity(n_checkpoints);
    let mut cumulative_std_errors = Vec::with_capacity(n_checkpoints);
    let mut sample_sizes = Vec::with_capacity(n_checkpoints);

    // Compute cumulative mean and variance at each checkpoint
    let mut sum = KahanSum::new();
    let mut sum_sq = KahanSum::new();
    let mut next_checkpoint = 0usize;

    for (i, &payoff) in payoffs.iter().enumerate() {
        sum.add(payoff);
        sum_sq.add(payoff * payoff);

        let count = i + 1;
        let checkpoint_idx =
            ((count as f64 / n as f64) * n_checkpoints as f64).ceil() as usize;

        if checkpoint_idx > next_checkpoint && count >= 2 {
            next_checkpoint = checkpoint_idx;
            let mean = sum.value() / count as f64;
            let variance =
                (sum_sq.value() / count as f64 - mean * mean).max(0.0);
            let std_error = (variance / count as f64).sqrt();

            cumulative_estimates.push(mean);
            cumulative_std_errors.push(std_error);
            sample_sizes.push(count);
        }
    }

    // Ensure final point is included
    let final_mean = sum.value() / n as f64;
    let final_variance =
        (sum_sq.value() / n as f64 - final_mean * final_mean).max(0.0);
    let overall_std_error = (final_variance / n as f64).sqrt();

    if cumulative_estimates.is_empty()
        || *sample_sizes.last().unwrap() != n
    {
        cumulative_estimates.push(final_mean);
        cumulative_std_errors.push(overall_std_error);
        sample_sizes.push(n);
    }

    // Estimate convergence rate via log-log regression of SE vs N
    let convergence_rate = estimate_convergence_rate(&sample_sizes, &cumulative_std_errors);

    Ok(ConvergenceDiagnostics {
        cumulative_estimates,
        cumulative_std_errors,
        sample_sizes,
        overall_std_error,
        convergence_rate,
    })
}

/// Fit log(SE) = rate * log(N) + const via simple linear regression.
/// For standard MC, rate should be ~-0.5; for quasi-MC, can approach -1.0.
fn estimate_convergence_rate(sizes: &[usize], std_errors: &[f64]) -> f64 {
    // Filter out zero or near-zero standard errors
    let pairs: Vec<(f64, f64)> = sizes
        .iter()
        .zip(std_errors.iter())
        .filter(|(_, &se)| se > 1e-15)
        .map(|(&n, &se)| ((n as f64).ln(), se.ln()))
        .collect();

    if pairs.len() < 2 {
        return -0.5; // default assumption
    }

    let n = pairs.len() as f64;
    let sum_x: f64 = pairs.iter().map(|(x, _)| x).sum();
    let sum_y: f64 = pairs.iter().map(|(_, y)| y).sum();
    let sum_xy: f64 = pairs.iter().map(|(x, y)| x * y).sum();
    let sum_xx: f64 = pairs.iter().map(|(x, _)| x * x).sum();

    let denom = n * sum_xx - sum_x * sum_x;
    if denom.abs() < 1e-15 {
        return -0.5;
    }

    (n * sum_xy - sum_x * sum_y) / denom
}
