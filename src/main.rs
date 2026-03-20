use exotic_mc::diagnostics::convergence::analyze_convergence;
use exotic_mc::error::McResult;
use exotic_mc::paths::gbm::GbmParams;
use exotic_mc::pricing::asian::{
    geometric_asian_analytical, price_asian, price_asian_with_payoffs, AsianOptionParams,
    AsianStrikeType, AverageType,
};
use exotic_mc::pricing::bermudan::{
    european_put_bs, price_bermudan, BermudanOptionParams,
};
use exotic_mc::pricing::SimulationConfig;
use exotic_mc::risk::var::{compute_var, VarParams};

fn main() -> McResult<()> {
    println!("============================================================");
    println!("  Exotic Options Monte Carlo Pricer");
    println!("  Asian (Arithmetic/Geometric) + Bermudan (LSM) + VaR");
    println!("============================================================\n");

    demo_asian_options()?;
    demo_geometric_validation()?;
    demo_bermudan_option()?;
    demo_var()?;
    demo_convergence()?;

    println!("\nAll demonstrations completed successfully.");
    Ok(())
}

fn demo_asian_options() -> McResult<()> {
    println!("------------------------------------------------------------");
    println!("  1. Asian Option (Arithmetic Average, Fixed-Strike Call)");
    println!("------------------------------------------------------------");

    let gbm = GbmParams::new(100.0, 0.05, 0.0, 0.20, 1.0, 252)?;

    let asian = AsianOptionParams {
        average_type: AverageType::Arithmetic,
        strike_type: AsianStrikeType::Fixed(100.0),
        is_call: true,
        monitoring_indices: vec![], // all steps
    };

    // Pseudorandom
    let config_pseudo = SimulationConfig {
        n_paths: 100_000,
        use_antithetic: false,
        use_sobol: false,
        seed: 42,
        n_threads: 0,
    };
    let result = price_asian(&gbm, &asian, &config_pseudo)?;
    println!("  Pseudo-random:               {}", result);

    // Sobol
    let config_sobol = SimulationConfig {
        n_paths: 100_000,
        use_antithetic: false,
        use_sobol: true,
        seed: 42,
        n_threads: 0,
    };
    let result = price_asian(&gbm, &asian, &config_sobol)?;
    println!("  Sobol QMC:                   {}", result);

    // Pseudo + Antithetic
    let config_anti = SimulationConfig {
        n_paths: 100_000,
        use_antithetic: true,
        use_sobol: false,
        seed: 42,
        n_threads: 0,
    };
    let result = price_asian(&gbm, &asian, &config_anti)?;
    println!("  Pseudo + Antithetic:         {}", result);

    // Sobol + Antithetic
    let config_both = SimulationConfig {
        n_paths: 100_000,
        use_antithetic: true,
        use_sobol: true,
        seed: 42,
        n_threads: 0,
    };
    let result = price_asian(&gbm, &asian, &config_both)?;
    println!("  Sobol + Antithetic:          {}", result);

    println!();
    Ok(())
}

fn demo_geometric_validation() -> McResult<()> {
    println!("------------------------------------------------------------");
    println!("  2. Geometric Asian - MC vs Analytical Validation");
    println!("------------------------------------------------------------");

    let gbm = GbmParams::new(100.0, 0.05, 0.0, 0.20, 1.0, 252)?;

    let asian_geo = AsianOptionParams {
        average_type: AverageType::Geometric,
        strike_type: AsianStrikeType::Fixed(100.0),
        is_call: true,
        monitoring_indices: vec![],
    };

    let config = SimulationConfig {
        n_paths: 200_000,
        use_antithetic: true,
        use_sobol: false,
        seed: 42,
        n_threads: 0,
    };

    let mc_result = price_asian(&gbm, &asian_geo, &config)?;
    let analytical = geometric_asian_analytical(&gbm, 100.0, true)?;

    println!("  MC Price:         {:.6} (SE: {:.6})", mc_result.price, mc_result.std_error);
    println!("  Analytical Price: {:.6}", analytical);
    println!(
        "  Difference:       {:.6} ({:.2} std errors)",
        (mc_result.price - analytical).abs(),
        (mc_result.price - analytical).abs() / mc_result.std_error
    );
    println!();
    Ok(())
}

fn demo_bermudan_option() -> McResult<()> {
    println!("------------------------------------------------------------");
    println!("  3. Bermudan Put Option (Longstaff-Schwartz LSM)");
    println!("------------------------------------------------------------");

    let gbm = GbmParams::new(100.0, 0.05, 0.0, 0.20, 1.0, 50)?;

    // Monthly exercise dates
    let exercise_times: Vec<f64> = (1..=12).map(|i| i as f64 / 12.0).collect();

    let bermudan = BermudanOptionParams {
        strike: 100.0,
        is_call: false,
        exercise_times,
    };

    let config = SimulationConfig {
        n_paths: 100_000,
        use_antithetic: false,
        use_sobol: false,
        seed: 42,
        n_threads: 0,
    };

    let result = price_bermudan(&gbm, &bermudan, &config)?;
    let european = european_put_bs(&gbm, 100.0);

    println!("  Bermudan Put:     {}", result.pricing);
    println!("  European Put BS:  {:.6}", european);
    println!(
        "  Early Exercise Premium: {:.6} ({:.2}%)",
        result.pricing.price - european,
        (result.pricing.price - european) / european * 100.0
    );

    println!("  Exercise Boundary (monthly):");
    let months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    for (i, &boundary) in result.exercise_boundary.iter().enumerate() {
        if boundary > 0.0 && boundary < f64::INFINITY {
            let label = if i < months.len() { months[i] } else { "???" };
            println!("    {}: S* = {:.2}", label, boundary);
        }
    }
    println!();
    Ok(())
}

fn demo_var() -> McResult<()> {
    println!("------------------------------------------------------------");
    println!("  4. Value-at-Risk (99%, 10-day) for Asian Call Position");
    println!("------------------------------------------------------------");

    let gbm = GbmParams::new(100.0, 0.05, 0.0, 0.20, 1.0, 252)?;

    let asian = AsianOptionParams {
        average_type: AverageType::Arithmetic,
        strike_type: AsianStrikeType::Fixed(100.0),
        is_call: true,
        monitoring_indices: vec![],
    };

    // First, get current price
    let config_price = SimulationConfig {
        n_paths: 50_000,
        use_antithetic: true,
        use_sobol: false,
        seed: 42,
        n_threads: 0,
    };
    let current = price_asian(&gbm, &asian, &config_price)?;
    println!("  Current Asian Call Price: {:.4}", current.price);

    // Reprice function: given new spot, compute option price with reduced paths
    let reprice = |new_spot: f64| -> McResult<f64> {
        let new_gbm = GbmParams::new(new_spot, 0.05, 0.0, 0.20, 1.0, 252)?;
        let config_inner = SimulationConfig {
            n_paths: 5_000,
            use_antithetic: true,
            use_sobol: false,
            seed: 123,
            n_threads: 1,
        };
        let result = price_asian(&new_gbm, &asian, &config_inner)?;
        Ok(result.price)
    };

    let var_params = VarParams {
        confidence_level: 0.99,
        holding_period_days: 10.0,
        n_scenarios: 5_000,
    };

    let var_config = SimulationConfig {
        n_paths: 5_000,
        use_antithetic: false,
        use_sobol: false,
        seed: 99,
        n_threads: 0,
    };

    let var_result = compute_var(current.price, reprice, &gbm, &var_params, &var_config)?;
    println!("  99% 10-day VaR:  {:.4}", var_result.var);
    println!("  99% 10-day CVaR: {:.4}", var_result.cvar);
    println!("  Scenarios: {} | Time: {}ms", var_result.n_scenarios, var_result.elapsed_ms);
    println!();
    Ok(())
}

fn demo_convergence() -> McResult<()> {
    println!("------------------------------------------------------------");
    println!("  5. Convergence Analysis: Pseudo-random vs Sobol");
    println!("------------------------------------------------------------");

    let gbm = GbmParams::new(100.0, 0.05, 0.0, 0.20, 1.0, 252)?;
    let asian = AsianOptionParams {
        average_type: AverageType::Arithmetic,
        strike_type: AsianStrikeType::Fixed(100.0),
        is_call: true,
        monitoring_indices: vec![],
    };

    println!(
        "  {:>10} | {:>12} {:>10} | {:>12} {:>10}",
        "N", "Pseudo Price", "SE", "Sobol Price", "SE"
    );
    println!("  {:-<10}-+-{:-<12}-{:-<10}-+-{:-<12}-{:-<10}", "", "", "", "", "");

    let sizes = [1_000, 5_000, 10_000, 50_000, 100_000, 200_000];

    for &n in &sizes {
        let config_pseudo = SimulationConfig {
            n_paths: n,
            use_antithetic: false,
            use_sobol: false,
            seed: 42,
            n_threads: 0,
        };
        let config_sobol = SimulationConfig {
            n_paths: n,
            use_antithetic: false,
            use_sobol: true,
            seed: 42,
            n_threads: 0,
        };

        let r_pseudo = price_asian(&gbm, &asian, &config_pseudo)?;
        let r_sobol = price_asian(&gbm, &asian, &config_sobol)?;

        println!(
            "  {:>10} | {:>12.6} {:>10.6} | {:>12.6} {:>10.6}",
            n, r_pseudo.price, r_pseudo.std_error, r_sobol.price, r_sobol.std_error
        );
    }

    // Detailed convergence diagnostics for pseudo-random
    println!("\n  Convergence Diagnostics (Pseudo-random, N=200,000):");
    let config_diag = SimulationConfig {
        n_paths: 200_000,
        use_antithetic: false,
        use_sobol: false,
        seed: 42,
        n_threads: 1, // single-threaded for consistent payoff ordering
    };
    let (_, payoffs) = price_asian_with_payoffs(&gbm, &asian, &config_diag)?;
    let diag = analyze_convergence(&payoffs, 20)?;

    println!(
        "    Overall SE: {:.6} | Convergence Rate: {:.3} (theoretical: -0.500)",
        diag.overall_std_error, diag.convergence_rate
    );
    println!("    Convergence curve (selected checkpoints):");
    let show_indices: Vec<usize> = (0..diag.sample_sizes.len())
        .filter(|&i| i % 4 == 0 || i == diag.sample_sizes.len() - 1)
        .collect();
    for &i in &show_indices {
        println!(
            "      N={:>8}: Mean={:.6}, SE={:.6}",
            diag.sample_sizes[i], diag.cumulative_estimates[i], diag.cumulative_std_errors[i]
        );
    }

    println!();
    Ok(())
}
