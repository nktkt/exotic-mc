use crate::error::{McError, McResult};
use crate::rng::McRng;

/// Parameters for Geometric Brownian Motion.
#[derive(Debug, Clone)]
pub struct GbmParams {
    pub s0: f64,
    pub r: f64,
    pub q: f64,
    pub sigma: f64,
    pub t: f64,
    pub n_steps: usize,
}

impl GbmParams {
    pub fn new(s0: f64, r: f64, q: f64, sigma: f64, t: f64, n_steps: usize) -> McResult<Self> {
        if s0 <= 0.0 {
            return Err(McError::InvalidParameter {
                field: "s0",
                value: s0.to_string(),
                reason: "spot price must be positive",
            });
        }
        if sigma <= 0.0 {
            return Err(McError::InvalidParameter {
                field: "sigma",
                value: sigma.to_string(),
                reason: "volatility must be positive",
            });
        }
        if t <= 0.0 {
            return Err(McError::InvalidParameter {
                field: "t",
                value: t.to_string(),
                reason: "time to maturity must be positive",
            });
        }
        if n_steps == 0 {
            return Err(McError::InvalidParameter {
                field: "n_steps",
                value: n_steps.to_string(),
                reason: "number of steps must be at least 1",
            });
        }
        Ok(Self {
            s0,
            r,
            q,
            sigma,
            t,
            n_steps,
        })
    }

    pub fn dt(&self) -> f64 {
        self.t / self.n_steps as f64
    }
}

/// Generate GBM paths using exact log-normal discretization.
///
/// `paths` should be pre-allocated with shape [n_paths][n_steps+1].
/// Each path starts at s0.
pub fn generate_paths(
    params: &GbmParams,
    rng: &mut dyn McRng,
    paths: &mut [Vec<f64>],
) -> McResult<()> {
    let dt = params.dt();
    let drift = (params.r - params.q - 0.5 * params.sigma * params.sigma) * dt;
    let diffusion = params.sigma * dt.sqrt();

    let n_steps = params.n_steps;
    let mut normals = vec![0.0_f64; n_steps];

    for path in paths.iter_mut() {
        if path.len() != n_steps + 1 {
            return Err(McError::DimensionMismatch {
                expected: n_steps + 1,
                got: path.len(),
            });
        }
        path[0] = params.s0;

        rng.fill_normal(&mut normals);

        for i in 0..n_steps {
            let exponent = drift + diffusion * normals[i];
            // Cap exponent to prevent overflow/underflow
            let exponent_capped = exponent.clamp(-500.0, 500.0);
            path[i + 1] = path[i] * exponent_capped.exp();

            if !path[i + 1].is_finite() {
                return Err(McError::NumericalInstability(format!(
                    "Non-finite spot price at step {}: {}",
                    i + 1,
                    path[i + 1]
                )));
            }
        }
    }

    Ok(())
}

/// Generate a single GBM path, returning only values at specified time indices.
/// `time_indices` are 0-based step indices into the full path.
pub fn generate_path_at_times(
    params: &GbmParams,
    rng: &mut dyn McRng,
    time_indices: &[usize],
    out: &mut [f64],
) -> McResult<()> {
    if out.len() != time_indices.len() {
        return Err(McError::DimensionMismatch {
            expected: time_indices.len(),
            got: out.len(),
        });
    }

    let dt = params.dt();
    let drift = (params.r - params.q - 0.5 * params.sigma * params.sigma) * dt;
    let diffusion = params.sigma * dt.sqrt();

    let n_steps = params.n_steps;
    let mut normals = vec![0.0_f64; n_steps];
    rng.fill_normal(&mut normals);

    let mut s = params.s0;
    let mut idx = 0;

    for i in 0..n_steps {
        let exponent = (drift + diffusion * normals[i]).clamp(-500.0, 500.0);
        s *= exponent.exp();

        if !s.is_finite() {
            return Err(McError::NumericalInstability(format!(
                "Non-finite spot price at step {}",
                i + 1
            )));
        }

        // Check if this step is one of the requested time indices (1-based step = i+1)
        if idx < time_indices.len() && time_indices[idx] == i + 1 {
            out[idx] = s;
            idx += 1;
        }
    }

    Ok(())
}
