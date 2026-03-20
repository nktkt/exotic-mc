use statrs::distribution::{ContinuousCDF, Normal};

use super::McRng;

const EPSILON: f64 = 1e-10;

pub struct SobolRng {
    index: u32,
    dimension: u32,
    seed: u32,
    normal_dist: Normal,
}

impl SobolRng {
    pub fn new(seed: u64) -> Self {
        Self {
            index: 0,
            dimension: 0,
            seed: seed as u32,
            normal_dist: Normal::new(0.0, 1.0).unwrap(),
        }
    }

    fn next_uniform(&mut self) -> f64 {
        let val = sobol_burley::sample(self.index, self.dimension, self.seed);
        self.dimension += 1;
        // Reset dimension and advance index when we exceed Sobol dimensions
        if self.dimension >= 1024 {
            self.dimension = 0;
            self.index += 1;
        }
        val as f64
    }

    fn advance_index(&mut self) {
        if self.dimension > 0 {
            self.dimension = 0;
            self.index += 1;
        }
    }
}

impl McRng for SobolRng {
    fn fill_normal(&mut self, out: &mut [f64]) {
        for v in out.iter_mut() {
            let u = self.next_uniform();
            // Clamp to avoid infinities at boundaries of inverse normal CDF
            let u_clamped = u.clamp(EPSILON, 1.0 - EPSILON);
            *v = self.normal_dist.inverse_cdf(u_clamped);
        }
        self.advance_index();
    }

    fn fill_uniform(&mut self, out: &mut [f64]) {
        for v in out.iter_mut() {
            *v = self.next_uniform();
        }
        self.advance_index();
    }

    fn fork(&self, seed_offset: u64) -> Box<dyn McRng> {
        Box::new(SobolRng::new(
            (self.seed as u64).wrapping_add(seed_offset.wrapping_mul(2654435761)),
        ))
    }
}
