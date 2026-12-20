# API Reference

## Protocols & Presets

::: xai_dmri_opt.protocols
    options:
      members:
        - Protocol
        - connectome2_protocol
        - prisma_protocol
        - get_preset_protocol
        - list_presets

## Signal Simulation & Noise Models

::: xai_dmri_opt.simulation
    options:
      members:
        - SimulatedDataset
        - get_default_parameter_limits
        - load_empirical_sigma
        - sample_parameters
        - simulate_signals
        - add_noise
        - simulate_dataset
        - normalize_parameters
        - denormalize_parameters

## XAI (SHAP-RFE) Optimization

::: xai_dmri_opt.xai
    options:
      members:
        - XAIOptimizationConfig
        - XAIOptimizationResult
        - optimize_protocol_xai
        - compute_rmse
        - resolve_xgb_device

## FIM (D-Optimality) Optimization

::: xai_dmri_opt.fim
    options:
      members:
        - FIMOptimizationConfig
        - FIMOptimizationResult
        - optimize_protocol_fim
        - compute_shell_fims
        - detect_elbow

## Plotting & Visualization

::: xai_dmri_opt.plotting
    options:
      members:
        - plot_protocol_ranking
        - plot_optimization_curve
        - interactive_protocol_slider
