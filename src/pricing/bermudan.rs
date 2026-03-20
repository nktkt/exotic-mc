use std::time::Instant;

use nalgebra::{DMatrix, DVector};

use crate::error::{McError, McResult};
use crate::paths::gbm::GbmParams;
use crate::pricing::{create_rng, KahanSum, PricingResult, SimulationConfig};

/// Parameters for Bermudan option pricing.
#[derive(Debug, Clone)]
pub struct BermudanOptionParams {
    pub strike: f64,
    pub is_call: bool,
    /// Exercise dates as fractions of T (e.g., [0.25, 0.5, 0.75, 1.0] for quarterly).
    pub exercise_times: Vec<f64>,
}

/// Result including early exercise boundary information.
#[derive(Debug, Clone)]
pub struct BermudanResult {
    pub pricing: PricingResult,
    /// Critical spot prices at each exercise date (exercise if S < boundary for puts).
    pub exercise_boundary: Vec<f64>,
}

/// Price a Bermudan option using the Longstaff-Schwartz LSM algorithm.
pub fn price_bermudan(
    gbm: &GbmParams,
    bermudan: &BermudanOptionParams,
    config: &SimulationConfig,
) -> McResult<BermudanResult> {
    validate_params(gbm, bermudan, config)?;

    let start = Instant::now();
    let n_paths = config.n_paths;
    // Convert exercise times to step indices
    let exercise_steps: Vec<usize> = bermudan
        .exercise_times
        .iter()
        .map(|&t| ((t / gbm.t) * gbm.n_steps as f64).round() as usize)
        .collect();

    // Forward pass: generate all paths and store spot values at exercise dates
    let spot_matrix = generate_spot_matrix(gbm, &exercise_steps, n_paths, config)?;

    // Backward pass: Longstaff-Schwartz
    let (exercise_values, exercise_boundary) =
        longstaff_schwartz(&spot_matrix, gbm, bermudan, &exercise_steps)?;

    // Compute price: average of discounted exercise payoffs
    let mut sum = KahanSum::new();
    let mut sum_sq = KahanSum::new();

    for &val in &exercise_values {
        sum.add(val);
        sum_sq.add(val * val);
    }

    let mean = sum.value() / n_paths as f64;
    let variance = (sum_sq.value() / n_paths as f64 - mean * mean).max(0.0);
    let std_error = (variance / n_paths as f64).sqrt();
    let elapsed = start.elapsed().as_millis() as u64;

    Ok(BermudanResult {
        pricing: PricingResult {
            price: mean,
            std_error,
            ci_lower: mean - 1.96 * std_error,
            ci_upper: mean + 1.96 * std_error,
            n_paths,
            elapsed_ms: elapsed,
        },
        exercise_boundary,
    })
}

/// Generate spot values at exercise dates for all paths.
/// Returns matrix of shape [n_paths][n_exercise_dates].
fn generate_spot_matrix(
    gbm: &GbmParams,
    exercise_steps: &[usize],
    n_paths: usize,
    config: &SimulationConfig,
) -> McResult<Vec<Vec<f64>>> {
    let n_steps = gbm.n_steps;
    let dt = gbm.dt();
    let drift = (gbm.r - gbm.q - 0.5 * gbm.sigma * gbm.sigma) * dt;
    let diffusion = gbm.sigma * dt.sqrt();

    let mut rng = create_rng(config, 0);
    let mut spot_matrix = Vec::with_capacity(n_paths);
    let mut normals = vec![0.0_f64; n_steps];

    for _ in 0..n_paths {
        rng.fill_normal(&mut normals);

        let mut s = gbm.s0;
        let mut exercise_spots = Vec::with_capacity(exercise_steps.len());
        let mut ex_idx = 0;

        for step in 1..=n_steps {
            let exponent = (drift + diffusion * normals[step - 1]).clamp(-500.0, 500.0);
            s *= exponent.exp();

            if ex_idx < exercise_steps.len() && exercise_steps[ex_idx] == step {
                exercise_spots.push(s);
                ex_idx += 1;
            }
        }

        // Fill remaining if any exercise steps were beyond n_steps
        while exercise_spots.len() < exercise_steps.len() {
            exercise_spots.push(s);
        }

        spot_matrix.push(exercise_spots);
    }

    Ok(spot_matrix)
}

/// Longstaff-Schwartz backward induction.
/// Returns (discounted exercise values per path, exercise boundary at each date).
fn longstaff_schwartz(
    spot_matrix: &[Vec<f64>],
    gbm: &GbmParams,
    bermudan: &BermudanOptionParams,
    exercise_steps: &[usize],
) -> McResult<(Vec<f64>, Vec<f64>)> {
    let n_paths = spot_matrix.len();
    let n_exercise = bermudan.exercise_times.len();
    let dt = gbm.dt();
    let k = bermudan.strike;

    // Intrinsic value function
    let intrinsic = |s: f64| -> f64 {
        if bermudan.is_call {
            (s - k).max(0.0)
        } else {
            (k - s).max(0.0)
        }
    };

    // cashflow[i] = discounted value of the optimal exercise from path i
    // exercise_time[i] = step index at which path i exercises (or last step)
    let mut cashflow: Vec<f64> = spot_matrix
        .iter()
        .map(|spots| intrinsic(spots[n_exercise - 1]))
        .collect();
    let mut exercise_step: Vec<usize> = vec![exercise_steps[n_exercise - 1]; n_paths];

    let mut exercise_boundary = vec![0.0_f64; n_exercise];

    // Set boundary at maturity
    exercise_boundary[n_exercise - 1] = k; // At maturity, exercise boundary is strike

    // Backward induction
    for ex in (0..n_exercise - 1).rev() {
        let current_step = exercise_steps[ex];
        let steps_forward = exercise_step.clone(); // step at which path currently exercises

        // Identify in-the-money paths
        let mut itm_indices: Vec<usize> = Vec::new();
        let mut itm_spots: Vec<f64> = Vec::new();
        let mut itm_continuation: Vec<f64> = Vec::new();

        for i in 0..n_paths {
            let s = spot_matrix[i][ex];
            let iv = intrinsic(s);
            if iv > 0.0 {
                itm_indices.push(i);
                itm_spots.push(s);

                // Continuation value: discounted cashflow from future exercise
                let steps_to_exercise = steps_forward[i] - current_step;
                let disc = (-gbm.r * steps_to_exercise as f64 * dt).exp();
                itm_continuation.push(cashflow[i] * disc);
            }
        }

        if itm_indices.len() < 4 {
            // Too few ITM paths for regression; skip this exercise date
            continue;
        }

        // Normalize spots for regression stability
        let spot_mean: f64 = itm_spots.iter().sum::<f64>() / itm_spots.len() as f64;
        let spot_std: f64 = {
            let var: f64 = itm_spots
                .iter()
                .map(|&s| (s - spot_mean).powi(2))
                .sum::<f64>()
                / itm_spots.len() as f64;
            var.sqrt().max(1e-10)
        };

        let normalized: Vec<f64> = itm_spots
            .iter()
            .map(|&s| (s - spot_mean) / spot_std)
            .collect();

        // Build design matrix: [1, x, x^2] where x = (S - mean) / std
        let n_itm = itm_indices.len();
        let n_basis = 3;
        let design = DMatrix::from_fn(n_itm, n_basis, |row, col| match col {
            0 => 1.0,
            1 => normalized[row],
            2 => normalized[row] * normalized[row],
            _ => 0.0,
        });

        let target = DVector::from_vec(itm_continuation.clone());

        // Solve via SVD for numerical stability
        let svd = design.clone().svd(true, true);
        let beta = match svd.solve(&target, 1e-10) {
            Ok(b) => b,
            Err(_) => continue, // Skip this exercise date if regression fails
        };

        // Predicted continuation values
        let predicted = &design * &beta;

        // Exercise decision: compare intrinsic vs predicted continuation
        let mut boundary_spots: Vec<f64> = Vec::new();

        for (j, &i) in itm_indices.iter().enumerate() {
            let s = spot_matrix[i][ex];
            let iv = intrinsic(s);
            let cont = predicted[j];

            if iv >= cont {
                // Exercise early
                cashflow[i] = iv;
                exercise_step[i] = current_step;
                boundary_spots.push(s);
            }
        }

        // Exercise boundary: the critical spot level
        if !boundary_spots.is_empty() {
            if bermudan.is_call {
                // For calls, exercise when S is high enough
                exercise_boundary[ex] = boundary_spots
                    .iter()
                    .cloned()
                    .fold(f64::INFINITY, f64::min);
            } else {
                // For puts, exercise when S is low enough
                exercise_boundary[ex] = boundary_spots
                    .iter()
                    .cloned()
                    .fold(f64::NEG_INFINITY, f64::max);
            }
        }
    }

    // Discount all cashflows back to time 0
    let discounted_values: Vec<f64> = (0..n_paths)
        .map(|i| {
            let steps_from_zero = exercise_step[i];
            let disc = (-gbm.r * steps_from_zero as f64 * dt).exp();
            cashflow[i] * disc
        })
        .collect();

    Ok((discounted_values, exercise_boundary))
}

fn validate_params(
    gbm: &GbmParams,
    bermudan: &BermudanOptionParams,
    config: &SimulationConfig,
) -> McResult<()> {
    if config.n_paths == 0 {
        return Err(McError::InvalidParameter {
            field: "n_paths",
            value: "0".to_string(),
            reason: "need at least 1 path",
        });
    }
    if bermudan.strike <= 0.0 {
        return Err(McError::InvalidParameter {
            field: "strike",
            value: bermudan.strike.to_string(),
            reason: "strike must be positive",
        });
    }
    if bermudan.exercise_times.is_empty() {
        return Err(McError::InvalidParameter {
            field: "exercise_times",
            value: "[]".to_string(),
            reason: "must have at least one exercise date",
        });
    }
    for &t in &bermudan.exercise_times {
        if t <= 0.0 || t > gbm.t {
            return Err(McError::InvalidParameter {
                field: "exercise_time",
                value: t.to_string(),
                reason: "exercise time must be in (0, T]",
            });
        }
    }
    Ok(())
}

/// European put price via Black-Scholes (for comparison).
pub fn european_put_bs(gbm: &GbmParams, strike: f64) -> f64 {
    use statrs::distribution::{ContinuousCDF, Normal};
    let norm = Normal::new(0.0, 1.0).unwrap();

    let d1 = ((gbm.s0 / strike).ln()
        + (gbm.r - gbm.q + 0.5 * gbm.sigma * gbm.sigma) * gbm.t)
        / (gbm.sigma * gbm.t.sqrt());
    let d2 = d1 - gbm.sigma * gbm.t.sqrt();

    strike * (-gbm.r * gbm.t).exp() * norm.cdf(-d2)
        - gbm.s0 * (-gbm.q * gbm.t).exp() * norm.cdf(-d1)
}
