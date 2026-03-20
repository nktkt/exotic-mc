pub mod asian;
pub mod bermudan;

/// Result from a Monte Carlo pricing run.
#[derive(Debug, Clone)]
pub struct PricingResult {
    pub price: f64,
    pub std_error: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub n_paths: usize,
    pub elapsed_ms: u64,
}

impl std::fmt::Display for PricingResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Price: {:.6} | SE: {:.6} | 95% CI: [{:.6}, {:.6}] | Paths: {} | Time: {}ms",
            self.price, self.std_error, self.ci_lower, self.ci_upper, self.n_paths, self.elapsed_ms
        )
    }
}

/// Configuration for Monte Carlo simulations.
#[derive(Debug, Clone)]
pub struct SimulationConfig {
    pub n_paths: usize,
    pub use_antithetic: bool,
    pub use_sobol: bool,
    pub seed: u64,
    pub n_threads: usize, // 0 = use rayon default
}

impl Default for SimulationConfig {
    fn default() -> Self {
        Self {
            n_paths: 100_000,
            use_antithetic: true,
            use_sobol: false,
            seed: 42,
            n_threads: 0,
        }
    }
}

/// Kahan compensated summation for numerical stability.
pub(crate) struct KahanSum {
    sum: f64,
    compensation: f64,
}

impl KahanSum {
    pub fn new() -> Self {
        Self {
            sum: 0.0,
            compensation: 0.0,
        }
    }

    pub fn add(&mut self, value: f64) {
        let y = value - self.compensation;
        let t = self.sum + y;
        self.compensation = (t - self.sum) - y;
        self.sum = t;
    }

    pub fn value(&self) -> f64 {
        self.sum
    }
}

/// Create an RNG based on simulation config.
pub(crate) fn create_rng(config: &SimulationConfig, seed_offset: u64) -> Box<dyn crate::rng::McRng> {
    use crate::rng::pseudo::PseudoRng;
    use crate::rng::sobol::SobolRng;
    use crate::variance_reduction::antithetic::AntitheticRng;

    let base_seed = config.seed.wrapping_add(seed_offset);
    let rng: Box<dyn crate::rng::McRng> = if config.use_sobol {
        Box::new(SobolRng::new(base_seed))
    } else {
        Box::new(PseudoRng::new(base_seed))
    };

    if config.use_antithetic {
        Box::new(AntitheticRng::new(rng))
    } else {
        rng
    }
}
