# Full-Field Young's Modulus Identification for Graded Materials

Code, trained U-Net weights, numerical benchmarks, and experimental DIC datasets for full-field Young's modulus identification of functionally graded materials under uniaxial tension.

## Directory Structure

```text
.
├── README.md                          Project overview and usage
├── LICENSE                            MIT License
├── requirements.txt                   Python dependencies
├── algorithm/
│   ├── config.py                      Central parameters
│   ├── fgm_asm/                       2D plane-stress IGFE forward/adjoint solver and 1D bar solver
│   ├── igfe_unet/                     U-Net model, MSE loss, dataset generator, training, and evaluation
│   ├── geometry/                      Dogbone specimen STL builder and region schematic plotting
│   ├── lib/                           Calibration, DIC preprocessing, workflow orchestration, and figure export
│   ├── script/                        Command-line entry points
│   └── results/
│       ├── network_training/          Trained U-Net checkpoints (fixed_clean, fixed_noisy, equiv_clean, equiv_noisy)
│       ├── network_evaluation/        Validation ECDF, test/ASM comparison, modulus-range extrapolation, timing
│       └── dic_experiment/            DIC results (monotonic, central_minimum, central_maximum, extensometer_comparison)
└── experiment/
    ├── README.md                      Experimental data overview
    ├── 3D_print/                      Dogbone STL/3MF models and seven-region infill modifiers
    ├── calibration_monotonic/         Uniform-infill tensile calibration (monotonic batch)
    ├── calibration_central_minimum/   Uniform-infill tensile calibration (central minimum batch)
    ├── calibration_central_maximum/   Uniform-infill tensile calibration (central maximum batch)
    └── dic/                           DIC measurements (monotonic, central_minimum, central_maximum)
```

## Installation

```bash
pip install -r requirements.txt
```

## Entry Points

Run all commands from the repository root (`code/`).

| Script (`algorithm/script/`) | Function |
|---|---|
| `run_network.py` | Syntax check, mesh inspection, U-Net training, evaluation, modulus-range test, and figure replotting |
| `network_01_generate_data.py` | Synthetic FE dataset planning, generation, and verification |
| `network_02_predict_dic.py` | U-Net modulus prediction on prepared DIC data and replotting |
| `material_01_fit.py` / `material_01_plot.py` | Uniform-infill tensile calibration and plotting |
| `dic2d_01_prepare.py` / `dic2d_01_plot_inputs.py` | DIC frame preparation, input plotting, and extensometer comparison |
| `dic2d_02_forward_calibrated.py` / `dic2d_02_plot_forward.py` | Layerwise calibration forward check and experimental input figure assembly |
| `dic2d_03_inverse.py` / `dic2d_03_plot_inverse.py` | 2D adjoint inversion (L-curve scan) and replotting |
| `dic2d_04_compare.py` / `dic2d_04_plot_comparison.py` | 1D/2D experimental comparison and curve replotting |
| `bar1d_displacement_01_inverse.py` / `bar1d_displacement_01_plot_inverse.py` | 1D bar inversion and fixed-grid comparison |
| `geometry_01_generate.py` / `geometry_02_plot.py` | Dogbone STL generation and schematic plotting |

## Usage

```bash
# Syntax check, mesh inspection, and dataset plan (Table 1)
python -B algorithm/script/run_network.py --syntax-only
python -B algorithm/script/run_network.py --network-mesh --length-mm 110 --width-mm 20
python -B algorithm/script/network_01_generate_data.py --plan-only

# Generate and verify synthetic dataset
python -B algorithm/script/network_01_generate_data.py --output algorithm/data
python -B algorithm/script/network_01_generate_data.py --verify --output algorithm/data

# Train Equiv-Noisy U-Net
python -B algorithm/script/run_network.py --network-train --dataset-root algorithm/data \
  --modulus-scale apparent --train-noise-levels 0 2 4 6 8 10 \
  --output algorithm/results/network_training/equiv_noisy

# Replot validation and test comparisons (Figs. 3-10)
python -B algorithm/script/run_network.py --replot-evaluation \
  algorithm/results/network_evaluation/validation \
  algorithm/results/network_evaluation/test_adjoint_comparison

# Modulus and load range extrapolation (Fig. 11)
python -B algorithm/script/run_network.py \
  --modulus-range algorithm/results/network_training/equiv_noisy/model.pt \
  --output algorithm/results/network_evaluation/modulus_range_reproduction
python -B algorithm/script/run_network.py \
  --replot-modulus-range algorithm/results/network_evaluation/modulus_range_extrapolation

# Extensometer vs. DIC comparison (Fig. 12)
python -B algorithm/script/dic2d_01_plot_inputs.py --extensometer-calibration

# Uniform-infill calibration
python -B algorithm/script/material_01_fit.py
python -B algorithm/script/material_01_plot.py --input experiment/calibration_monotonic/results/fit

# Experimental inputs figure (e.g., Fig. 13)
python -B algorithm/script/dic2d_02_plot_forward.py --experimental-inputs \
  --input algorithm/results/dic_experiment/monotonic/prepared \
  --calibration experiment/calibration_monotonic/results/fit/group_summary.csv \
  --roi-prediction algorithm/results/dic_experiment/monotonic/network_prediction/equiv_noisy

# 1D bar vs. 2D ASM comparison (Figs. 19-20)
python -B algorithm/script/bar1d_displacement_01_inverse.py \
  --fixed-asm algorithm/results/dic_experiment/monotonic/comparison \
  --output algorithm/results/dic_experiment/monotonic/comparison_bar1d_fullpoint --plot-only
python -B algorithm/script/bar1d_displacement_01_inverse.py --observations centerline \
  --fixed-asm algorithm/results/dic_experiment/monotonic/comparison \
  --output algorithm/results/dic_experiment/monotonic/comparison_bar1d_centerline --plot-only
```

## License

Released under the [MIT License](LICENSE). Portions of `algorithm/igfe_unet/` are adapted from FE-GIN under the MIT License.
