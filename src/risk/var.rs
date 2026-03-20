use std::time::Instant;

use rayon::prelude::*;

use crate::error::{McError, McResult};
use crate::paths::gbm::GbmParams;
use crate::pricing::create_rng;
use crate::pricing::SimulationConfig;

/// Parameters for Value-at-Risk calculation.
#[derive(Debug, Clone)]
pub struct VarParams {
    pub confidence_level: f64,
    pub holding_period_days: f64,
    pub n_scenarios: usize,
}

/// Result of VaR calculation.
#[derive(Debug, Clone)]
pub struct VarResult {
    pub var: f64,
    pub cvar: f64,
    pub n_scenarios: usize,
    pub elapsed_ms: u64,
}

impl std::fmt::Display for VarResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "VaR({:.0}%): {:.4} | CVaR: {:.4} | Scenarios: {} | Time: {}ms",
            self.n_scenarios,
            self.var,
            self.cvar,
            self.n_scenarios,
            self.elapsed_ms
        )
    }
}

/// Compute Value-at-Risk for a position via Monte Carlo scenario simulation.
///
/// `current_price` is the current mark-to-market value of the position.
/// `reprice_fn` takes a new spot price and returns the new position value.
/// `gbm` provides the underlying dynamics for scenario generation.
pub fn compute_var<F>(
    current_price: f64,
    reprice_fn: F,
    gbm: &GbmParams,
    var_params: &VarParams,
    config: &SimulationConfig,
) -> McResult<VarResult>
where
    F: Fn(f64) -> McResult<f64> + Send + Sync,
{
    validate_var_params(var_params)?;

    let start = Instant::now();

    // Simulate future spot prices over the holding period
    let holding_t = var_params.holding_period_days / 252.0; // business days
    let drift = (gbm.r - gbm.q - 0.5 * gbm.sigma * gbm.sigma) * holding_t;
    let diffusion = gbm.sigma * holding_t.sqrt();

    let n_scenarios = var_params.n_scenarios;

    // Generate scenarios in parallel
    let n_threads = if config.n_threads > 0 {
        config.n_threads
    } else {
        rayon::current_num_threads()
    };

    let scenarios_per_thread = n_scenarios / n_threads;
    let remainder = n_scenarios % n_threads;

    let pnl_chunks: Vec<McResult<Vec<f64>>> = (0..n_threads)
        .into_par_iter()
        .map(|tid| {
            let local_n = scenarios_per_thread + if tid < remainder { 1 } else { 0 };
            let mut rng = create_rng(config, tid as u64 * 7919);
            let mut normal_buf = vec![0.0_f64; 1];
            let mut pnls = Vec::with_capacity(local_n);

            for _ in 0..local_n {
                rng.fill_normal(&mut normal_buf);
                let z = normal_buf[0];
                let future_spot = gbm.s0 * (drift + diffusion * z).exp();
                let future_price = reprice_fn(future_spot)?;
                let pnl = future_price - current_price;
                pnls.push(pnl);
            }

            Ok(pnls)
        })
        .collect();

    // Flatten P&L
    let mut all_pnl = Vec::with_capacity(n_scenarios);
    for chunk in pnl_chunks {
        all_pnl.extend(chunk?);
    }

    // Sort P&L (ascending: worst losses first)
    all_pnl.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    // VaR: negative of the alpha-quantile
    let alpha = 1.0 - var_params.confidence_level;
    let var_index = ((alpha * all_pnl.len() as f64).floor() as usize).min(all_pnl.len() - 1);
    let var = -all_pnl[var_index];

    // CVaR (Expected Shortfall): mean of losses exceeding VaR
    let tail = &all_pnl[..=var_index];
    let cvar = if tail.is_empty() {
        var
    } else {
        let sum: f64 = tail.iter().sum();
        -(sum / tail.len() as f64)
    };

    let elapsed = start.elapsed().as_millis() as u64;

    Ok(VarResult {
        var,
        cvar,
        n_scenarios: all_pnl.len(),
        elapsed_ms: elapsed,
    })
}

fn validate_var_params(params: &VarParams) -> McResult<()> {
    if params.confidence_level <= 0.0 || params.confidence_level >= 1.0 {
        return Err(McError::InvalidParameter {
            field: "confidence_level",
            value: params.confidence_level.to_string(),
            reason: "confidence level must be in (0, 1)",
        });
    }
    if params.holding_period_days <= 0.0 {
        return Err(McError::InvalidParameter {
            field: "holding_period_days",
            value: params.holding_period_days.to_string(),
            reason: "holding period must be positive",
        });
    }
    if params.n_scenarios < 100 {
        return Err(McError::InvalidParameter {
            field: "n_scenarios",
            value: params.n_scenarios.to_string(),
            reason: "need at least 100 scenarios for meaningful VaR",
        });
    }
    Ok(())
}
