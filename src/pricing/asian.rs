use std::time::Instant;

use rayon::prelude::*;

use crate::error::{McError, McResult};
use crate::paths::gbm::{generate_paths, GbmParams};
use crate::pricing::{create_rng, KahanSum, PricingResult, SimulationConfig};

/// Type of averaging for Asian options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AverageType {
    Arithmetic,
    Geometric,
}

/// Strike type for Asian options.
#[derive(Debug, Clone, Copy)]
pub enum AsianStrikeType {
    Fixed(f64),
    Floating,
}

/// Parameters for Asian option pricing.
#[derive(Debug, Clone)]
pub struct AsianOptionParams {
    pub average_type: AverageType,
    pub strike_type: AsianStrikeType,
    pub is_call: bool,
    /// Step indices at which to monitor (1-based). If empty, all steps are used.
    pub monitoring_indices: Vec<usize>,
}

/// Price an Asian option via Monte Carlo.
pub fn price_asian(
    gbm: &GbmParams,
    asian: &AsianOptionParams,
    config: &SimulationConfig,
) -> McResult<PricingResult> {
    validate_params(gbm, asian, config)?;

    let start = Instant::now();
    let n_paths = config.n_paths;
    let discount = (-gbm.r * gbm.t).exp();

    let n_threads = if config.n_threads > 0 {
        config.n_threads
    } else {
        rayon::current_num_threads()
    };

    let paths_per_thread = n_paths / n_threads;
    let remainder = n_paths % n_threads;

    // Parallel computation: each thread computes partial sums
    let thread_results: Vec<McResult<(f64, f64, usize)>> = (0..n_threads)
        .into_par_iter()
        .map(|tid| {
            let local_n = paths_per_thread + if tid < remainder { 1 } else { 0 };
            if local_n == 0 {
                return Ok((0.0, 0.0, 0));
            }

            let mut rng = create_rng(config, tid as u64 * 1000);
            let n_steps = gbm.n_steps;

            // Pre-allocate path buffer (reuse across paths)
            let mut path_buf = vec![vec![0.0_f64; n_steps + 1]; 1];
            let mut sum = KahanSum::new();
            let mut sum_sq = KahanSum::new();

            let monitoring: Vec<usize> = if asian.monitoring_indices.is_empty() {
                (1..=n_steps).collect()
            } else {
                asian.monitoring_indices.clone()
            };

            for _ in 0..local_n {
                generate_paths(gbm, rng.as_mut(), &mut path_buf)?;
                let path = &path_buf[0];

                let payoff = compute_payoff(path, &monitoring, asian, gbm);
                let discounted = discount * payoff;

                sum.add(discounted);
                sum_sq.add(discounted * discounted);
            }

            Ok((sum.value(), sum_sq.value(), local_n))
        })
        .collect();

    // Aggregate results
    let mut total_sum = KahanSum::new();
    let mut total_sum_sq = KahanSum::new();
    let mut total_n = 0usize;

    for result in thread_results {
        let (s, sq, n) = result?;
        total_sum.add(s);
        total_sum_sq.add(sq);
        total_n += n;
    }

    let mean = total_sum.value() / total_n as f64;
    let variance = (total_sum_sq.value() / total_n as f64 - mean * mean).max(0.0);
    let std_error = (variance / total_n as f64).sqrt();
    let ci_lower = mean - 1.96 * std_error;
    let ci_upper = mean + 1.96 * std_error;
    let elapsed = start.elapsed().as_millis() as u64;

    Ok(PricingResult {
        price: mean,
        std_error,
        ci_lower,
        ci_upper,
        n_paths: total_n,
        elapsed_ms: elapsed,
    })
}

/// Compute the payoff for a single path.
fn compute_payoff(
    path: &[f64],
    monitoring_indices: &[usize],
    asian: &AsianOptionParams,
    _gbm: &GbmParams,
) -> f64 {
    let m = monitoring_indices.len() as f64;
    let s_t = *path.last().unwrap();

    let average = match asian.average_type {
        AverageType::Arithmetic => {
            let sum: f64 = monitoring_indices.iter().map(|&i| path[i]).sum();
            sum / m
        }
        AverageType::Geometric => {
            let log_sum: f64 = monitoring_indices
                .iter()
                .map(|&i| path[i].ln())
                .sum();
            (log_sum / m).exp()
        }
    };

    let intrinsic = match asian.strike_type {
        AsianStrikeType::Fixed(k) => {
            if asian.is_call {
                average - k
            } else {
                k - average
            }
        }
        AsianStrikeType::Floating => {
            if asian.is_call {
                s_t - average
            } else {
                average - s_t
            }
        }
    };

    intrinsic.max(0.0)
}

/// Analytical price for geometric Asian option (Kemna-Vorst, fixed-strike).
pub fn geometric_asian_analytical(gbm: &GbmParams, strike: f64, is_call: bool) -> McResult<f64> {
    if strike <= 0.0 {
        return Err(McError::InvalidParameter {
            field: "strike",
            value: strike.to_string(),
            reason: "strike must be positive",
        });
    }

    let n = gbm.n_steps as f64;
    let dt = gbm.dt();
    let r = gbm.r;
    let q = gbm.q;
    let sigma = gbm.sigma;

    // Adjusted parameters for geometric average
    let sigma_g = sigma * ((2.0 * n + 1.0) / (6.0 * (n + 1.0))).sqrt();
    let mu_g = 0.5 * sigma_g * sigma_g
        + (r - q - 0.5 * sigma * sigma) * (n + 1.0) / (2.0 * n);

    let t = gbm.t;
    let d1 = ((gbm.s0 / strike).ln() + (mu_g + 0.5 * sigma_g * sigma_g) * t)
        / (sigma_g * t.sqrt());
    let d2 = d1 - sigma_g * t.sqrt();

    use statrs::distribution::{ContinuousCDF, Normal};
    let norm = Normal::new(0.0, 1.0).unwrap();

    let price = if is_call {
        (-r * t).exp()
            * (gbm.s0 * (mu_g * t).exp() * norm.cdf(d1) - strike * norm.cdf(d2))
    } else {
        (-r * t).exp()
            * (strike * norm.cdf(-d2) - gbm.s0 * (mu_g * t).exp() * norm.cdf(-d1))
    };

    // Adjust for discrete monitoring
    let _ = dt; // discrete monitoring adjustment is embedded in n
    Ok(price.max(0.0))
}

fn validate_params(
    _gbm: &GbmParams,
    asian: &AsianOptionParams,
    config: &SimulationConfig,
) -> McResult<()> {
    if config.n_paths == 0 {
        return Err(McError::InvalidParameter {
            field: "n_paths",
            value: "0".to_string(),
            reason: "need at least 1 path",
        });
    }
    if config.use_antithetic && config.n_paths % 2 != 0 {
        return Err(McError::InvalidParameter {
            field: "n_paths",
            value: config.n_paths.to_string(),
            reason: "n_paths must be even when using antithetic variates",
        });
    }
    if let AsianStrikeType::Fixed(k) = asian.strike_type {
        if k <= 0.0 {
            return Err(McError::InvalidParameter {
                field: "strike",
                value: k.to_string(),
                reason: "strike must be positive",
            });
        }
    }
    Ok(())
}

/// Price Asian option and collect all payoffs for diagnostics.
pub fn price_asian_with_payoffs(
    gbm: &GbmParams,
    asian: &AsianOptionParams,
    config: &SimulationConfig,
) -> McResult<(PricingResult, Vec<f64>)> {
    validate_params(gbm, asian, config)?;

    let start = Instant::now();
    let n_paths = config.n_paths;
    let discount = (-gbm.r * gbm.t).exp();
    let n_steps = gbm.n_steps;

    let monitoring: Vec<usize> = if asian.monitoring_indices.is_empty() {
        (1..=n_steps).collect()
    } else {
        asian.monitoring_indices.clone()
    };

    let mut rng = create_rng(config, 0);
    let mut path_buf = vec![vec![0.0_f64; n_steps + 1]; 1];
    let mut payoffs = Vec::with_capacity(n_paths);

    for _ in 0..n_paths {
        generate_paths(gbm, rng.as_mut(), &mut path_buf)?;
        let payoff = compute_payoff(&path_buf[0], &monitoring, asian, gbm);
        payoffs.push(discount * payoff);
    }

    let mut sum = KahanSum::new();
    let mut sum_sq = KahanSum::new();
    for &p in &payoffs {
        sum.add(p);
        sum_sq.add(p * p);
    }

    let mean = sum.value() / n_paths as f64;
    let variance = (sum_sq.value() / n_paths as f64 - mean * mean).max(0.0);
    let std_error = (variance / n_paths as f64).sqrt();
    let elapsed = start.elapsed().as_millis() as u64;

    let result = PricingResult {
        price: mean,
        std_error,
        ci_lower: mean - 1.96 * std_error,
        ci_upper: mean + 1.96 * std_error,
        n_paths,
        elapsed_ms: elapsed,
    };

    Ok((result, payoffs))
}
