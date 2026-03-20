pub mod pseudo;
pub mod sobol;

/// Trait abstracting over pseudo-random and quasi-random number generators.
pub trait McRng: Send {
    /// Fill a slice with standard-normal draws (mean=0, variance=1).
    fn fill_normal(&mut self, out: &mut [f64]);

    /// Fill a slice with uniform [0,1) draws.
    fn fill_uniform(&mut self, out: &mut [f64]);

    /// Create a new independent RNG with a different seed offset (for parallel splitting).
    fn fork(&self, seed_offset: u64) -> Box<dyn McRng>;
}
