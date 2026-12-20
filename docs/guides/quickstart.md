# Quickstart & CLI Guide

## Built-in Scanner Presets

`xai_dmri_opt` ships with two validated presets:

- **`connectome2`** (`c2`): 15-shell Connectome 2.0 protocol ($b \in [1, 12.5]$ ms/$\mu\text{m}^2$, $\Delta \in [12, 45]$ ms, $\delta = 5$ ms, 500 total directions).
- **`prisma`**: 16-shell Siemens 3T Prisma protocol ($b \in [1, 5]$ ms/$\mu\text{m}^2$, $\Delta \in [28.3, 65]$ ms, $\delta = 16.5$ ms, 320 total directions).

```bash
xai-dmri presets
```

## Using Custom Protocols (CSV or JSON)

You can optimize any custom multi-shell, multi-$\Delta$ (and even multi-$\delta$) protocol by supplying a `.csv` or `.json` file.

=== "CSV format"
    ```csv
    b,big_delta,small_delta,nb_directions
    1.0,15.0,5.0,20
    2.5,15.0,5.0,30
    5.0,30.0,8.0,32
    10.0,45.0,8.0,44
    ```
    Load in Python with `Protocol.from_csv("my_protocol.csv")` or pass `--protocol-file my_protocol.csv` to the CLI.

=== "JSON format"
    ```json
    {
      "name": "Custom 3T",
      "b": [1.0, 2.5, 5.0, 10.0],
      "big_delta": [15.0, 15.0, 30.0, 45.0],
      "small_delta": 5.0,
      "nb_directions": [20, 30, 32, 44]
    }
    ```
    Load in Python with `Protocol.from_json("my_protocol.json")` or pass `--protocol-file my_protocol.json` to the CLI.

## CLI Workflows

### SHAP-RFE Optimization

```bash
xai-dmri xai \
  --preset connectome2 \
  --model Smex \
  --noise gaussian \
  --num-samples 100000 \
  --shap-samples 20000 \
  --device auto \
  --n-keep 8 \
  --output-dir results/c2_smex_xai
```

To optimize a clinical magnitude-reconstructed Prisma protocol with Rician noise and a custom scalar noise level ($\sigma = 0.025$):

```bash
xai-dmri xai \
  --preset prisma \
  --model Smex \
  --noise rician \
  --sigma 0.025 \
  --num-samples 100000 \
  --n-keep 8 \
  --output-dir results/prisma_smex_rician
```

### FIM D-Optimality Optimization

```bash
xai-dmri fim \
  --preset connectome2 \
  --model Nexi \
  --num-samples 100000 \
  --n-keep 8 \
  --output-dir results/c2_nexi_fim
```

Each CLI run writes four outputs into `--output-dir`:

- `*_results.json`: full curve, shell ranks, elbow recommendation, and per-shell summary table.
- `*_top_<k>_protocol.json`: reduced protocol ready to reload with `Protocol.from_json(...)`.
- `*_protocol_ranking.png`: ranked $(b, \Delta)$ bubble diagram.
- `*_rmse_curve.png` or `*_det_curve.png`: accuracy / information trade-off curve with detected elbow.

## Parameter Weighting in SHAP-RFE

If a study prioritizes exchange time $t_{\text{ex}}$ over diffusivities, pass `parameter_weights` to `XAIOptimizationConfig`:

```python
from xai_dmri_opt import XAIOptimizationConfig, connectome2_protocol, optimize_protocol_xai

cfg = XAIOptimizationConfig(
    num_samples=100_000,
    parameter_weights=(2.0, 1.0, 1.0, 1.0),  # double weight on t_ex
)
res = optimize_protocol_xai(connectome2_protocol(), model_name="Smex", config=cfg)
```

## Interactive Notebook Slider

If you install the optional `[notebook]` extra (`pip install "xai-dmri-protocol-optimization[notebook]"`), you can inspect every reduced subset interactively inside Jupyter:

```python
from xai_dmri_opt import interactive_protocol_slider

interactive_protocol_slider(res)
```
