use crate::rng::McRng;

/// Antithetic variates wrapper. For each batch of normal draws Z,
/// alternately returns Z and -Z.
pub struct AntitheticRng {
    inner: Box<dyn McRng>,
    buffer: Vec<f64>,
    phase: bool, // false = original, true = antithetic (negated)
}

impl AntitheticRng {
    pub fn new(inner: Box<dyn McRng>) -> Self {
        Self {
            inner,
            buffer: Vec::new(),
            phase: false,
        }
    }
}

impl McRng for AntitheticRng {
    fn fill_normal(&mut self, out: &mut [f64]) {
        if !self.phase {
            // Original phase: generate fresh draws and cache
            self.inner.fill_normal(out);
            self.buffer.clear();
            self.buffer.extend_from_slice(out);
            self.phase = true;
        } else {
            // Antithetic phase: return negated cached values
            let len = out.len().min(self.buffer.len());
            for i in 0..len {
                out[i] = -self.buffer[i];
            }
            // If out is longer than buffer (shouldn't happen with consistent usage),
            // fill remaining with fresh negated draws
            if out.len() > self.buffer.len() {
                let extra = &mut out[self.buffer.len()..];
                self.inner.fill_normal(extra);
                for v in extra.iter_mut() {
                    *v = -*v;
                }
            }
            self.phase = false;
        }
    }

    fn fill_uniform(&mut self, out: &mut [f64]) {
        // Antithetic for uniforms: return 1-U
        if !self.phase {
            self.inner.fill_uniform(out);
            self.buffer.clear();
            self.buffer.extend_from_slice(out);
            self.phase = true;
        } else {
            let len = out.len().min(self.buffer.len());
            for i in 0..len {
                out[i] = 1.0 - self.buffer[i];
            }
            self.phase = false;
        }
    }

    fn fork(&self, seed_offset: u64) -> Box<dyn McRng> {
        Box::new(AntitheticRng::new(self.inner.fork(seed_offset)))
    }
}
