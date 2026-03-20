# exotic-mc

Production-grade Monte Carlo simulator for path-dependent exotic options pricing, built in Rust.

## Features

- **Asian Options** — Arithmetic & geometric average, fixed & floating strike, with Kemna-Vorst analytical validation
- **Bermudan Options** — Longstaff-Schwartz Least Squares Monte Carlo (LSM) with early exercise boundary detection
- **Value-at-Risk** — Full-revaluation MC VaR and CVaR (Expected Shortfall) with scenario-based repricing
- **Sobol Quasi-Random Numbers** — Owen-scrambled Sobol sequences via inverse normal CDF transform for faster convergence
- **Antithetic Variates** — Variance reduction through paired (Z, −Z) path generation, composable with Sobol
- **Convergence Diagnostics** — Batch analysis, cumulative standard error tracking, empirical convergence rate estimation
- **Parallel Execution** — Coarse-grained path-level parallelism via [rayon](https://github.com/rayon-rs/rayon) with independent RNG forks per thread

## Architecture

```
src/
├── rng/                      # Random number generation
│   ├── pseudo.rs             #   Mersenne Twister (StdRng) wrapper
│   └── sobol.rs              #   Owen-scrambled Sobol + inverse normal CDF
├── paths/
│   └── gbm.rs                # Geometric Brownian Motion (exact log-normal discretization)
├── variance_reduction/
│   └── antithetic.rs         # Antithetic variates decorator
├── pricing/
│   ├── asian.rs              # Asian options (arithmetic/geometric, fixed/floating)
│   └── bermudan.rs           # Bermudan options (Longstaff-Schwartz LSM)
├── risk/
│   └── var.rs                # Value-at-Risk / CVaR
├── diagnostics/
│   └── convergence.rs        # Convergence analysis and batch diagnostics
├── error.rs                  # Unified error types
├── lib.rs                    # Public API
└── main.rs                   # Demonstration driver
```

## Numerical Stability

| Concern | Mitigation |
|---|---|
| Summation of many payoffs | Kahan compensated summation |
| Inverse normal CDF at boundaries | Uniform draws clamped to [1e-10, 1−1e-10] |
| GBM overflow in `exp()` | Exponent capped at ±500 |
| LSM regression conditioning | Regressors normalized (z-score), solved via SVD |
| Non-finite spot prices | Checked at every step, returns `McError` |

## Quick Start

```bash
# Build and run the demo (all 5 demonstrations)
cargo run --release
```

### Sample Output

```
1. Asian Option (Arithmetic Average, Fixed-Strike Call)
   Pseudo-random:       Price: 5.783047 | SE: 0.025262
   Sobol + Antithetic:  Price: 5.786971 | SE: 0.025353

2. Geometric Asian - MC vs Analytical Validation
   MC Price:         5.573643 (SE: 0.017276)
   Analytical Price: 5.545213
   Difference:       1.65 std errors ✓

3. Bermudan Put (Longstaff-Schwartz)
   Bermudan Put:     5.981845
   European Put BS:  5.573526
   Early Exercise Premium: 7.33%

4. Value-at-Risk (99%, 10-day)
   VaR:  3.8406 | CVaR: 4.1162

5. Convergence: Pseudo-random vs Sobol
   N=1,000   → SE: 0.2527 (Pseudo) vs 0.2611 (Sobol)
   N=200,000 → SE: 0.0178 (Pseudo) vs 0.0179 (Sobol)
```

## Library Usage

```rust
use exotic_mc::paths::gbm::GbmParams;
use exotic_mc::pricing::asian::*;
use exotic_mc::pricing::SimulationConfig;

fn main() -> Result<(), exotic_mc::error::McError> {
    let gbm = GbmParams::new(
        100.0,  // spot
        0.05,   // risk-free rate
        0.0,    // dividend yield
        0.20,   // volatility
        1.0,    // T (years)
        252,    // time steps
    )?;

    let asian = AsianOptionParams {
        average_type: AverageType::Arithmetic,
        strike_type: AsianStrikeType::Fixed(100.0),
        is_call: true,
        monitoring_indices: vec![],  // all steps
    };

    let config = SimulationConfig {
        n_paths: 100_000,
        use_antithetic: true,
        use_sobol: true,
        seed: 42,
        n_threads: 0,  // auto-detect
    };

    let result = price_asian(&gbm, &asian, &config)?;
    println!("{}", result);
    Ok(())
}
```

## Key Algorithms

### Longstaff-Schwartz LSM (Bermudan Options)

1. **Forward pass**: Generate GBM paths, store spot values at exercise dates
2. **Backward induction**: At each exercise date, regress discounted continuation values on polynomial basis {1, S, S²} using SVD least-squares
3. **Exercise decision**: Compare intrinsic value vs predicted continuation
4. **Pricing**: Average discounted optimal exercise payoffs

### Quasi-Monte Carlo (Sobol)

Uses `sobol_burley` for Owen-scrambled Sobol sequences. Each parallel thread receives a distinct scrambling seed, maintaining low-discrepancy properties within each thread while ensuring independence across threads.

### VaR / CVaR

Full-revaluation approach: simulate future spot prices over the holding period, reprice the exotic option at each scenario, compute P&L distribution, and extract quantile (VaR) and tail mean (CVaR).

## Dependencies

| Crate | Purpose |
|---|---|
| `rayon` | Data parallelism |
| `sobol_burley` | Owen-scrambled Sobol sequences |
| `nalgebra` | SVD-based least-squares regression (LSM) |
| `statrs` | Normal distribution CDF / inverse CDF |
| `rand` / `rand_distr` | Pseudo-random number generation |
| `thiserror` | Error type derivation |

## License

MIT
