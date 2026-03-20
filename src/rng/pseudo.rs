use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal, Uniform};

use super::McRng;

pub struct PseudoRng {
    rng: StdRng,
    base_seed: u64,
}

impl PseudoRng {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            base_seed: seed,
        }
    }
}

impl McRng for PseudoRng {
    fn fill_normal(&mut self, out: &mut [f64]) {
        for v in out.iter_mut() {
            *v = StandardNormal.sample(&mut self.rng);
        }
    }

    fn fill_uniform(&mut self, out: &mut [f64]) {
        let dist = Uniform::new(0.0_f64, 1.0_f64);
        for v in out.iter_mut() {
            *v = dist.sample(&mut self.rng);
        }
    }

    fn fork(&self, seed_offset: u64) -> Box<dyn McRng> {
        Box::new(PseudoRng::new(self.base_seed.wrapping_add(seed_offset)))
    }
}
