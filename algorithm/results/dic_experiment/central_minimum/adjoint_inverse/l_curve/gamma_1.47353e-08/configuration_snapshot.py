"""Central configuration for dataset generation, U-Net training/evaluation, and DIC experiments."""
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALGORITHM_ROOT = PROJECT_ROOT / 'algorithm'
EXPERIMENT_ROOT = PROJECT_ROOT / 'experiment'
RESULTS_ROOT = ALGORITHM_ROOT / 'results'

# Extensometer vs. DIC preliminary verification (Fig. 12).
DIC_EXTENSOMETER = dict(
    fps=5.0,
    gauge_mm=50.0,
    cases={
        'monotonic': ('monotonic/calibration', -2.30, 'printed'),
    },
)

dic_export_selection = dict(
    root=EXPERIMENT_ROOT / 'dic',
    dataset='maximum_load_force_covered',
    fps=5.0,
    force_filename='force.xlsb',
    displacement_filename='disp.csv',
    clock_offsets_s={
        'monotonic/1': (-2.35, -2.55, -2.15),
        'central_minimum/2': (-2.68, -2.88, -2.48),
        'central_maximum/1': (-7.55, -7.75, -7.35),
    },
    camera_entry_seeds_s={},
    machine_entry_seeds_s={},
    export_match_tolerance_mm=0.0005,
    frame_count=1,
    delay_s=6.0,
    minimum_settle_s=4.0,
    latest_after_entry_s=9.0,
    maximum_hold_slope_ratio=0.25,
    maximum_force_gap_s=0.1,
    maximum_force_peak_deviation=0.03,
)

dic_adjoint_acquisitions = dict(
    calibration=EXPERIMENT_ROOT / 'calibration_monotonic' / 'results' / 'fit' / 'group_summary.csv',
    calibration_by_specimen={
        'central_minimum': EXPERIMENT_ROOT / 'calibration_central_minimum' / 'results' / 'fit' / 'group_summary.csv',
        'central_maximum': EXPERIMENT_ROOT / 'calibration_central_maximum' / 'results' / 'fit' / 'group_summary.csv',
    },
    measured_load_section_widths_mm={},
    infill_by_specimen={
        'central_minimum': (100, 90, 70, 60, 70, 90, 100),
        'central_maximum': (70, 80, 90, 100, 90, 80, 70),
        'monotonic': (100, 90, 80, 70, 60, 50, 40),
    },
    reference_coordinate_tolerance_mm=0.00100000001,
)

# Default DIC case placeholders (overridden per specimen during preparation).
DATASET_ID = 'dic_specimen'
DATASET_NAME = 'dic_specimen'
CASE_ID = DATASET_ID
DIC_DIRECTORY = EXPERIMENT_ROOT / 'dic' / 'monotonic' / '1'
FRAME_RANGE = (1, 1)
FORCE_FILE = DIC_DIRECTORY / 'force.xlsb'
TIMING_FILE = DIC_DIRECTORY / 'disp.csv'
PLATFORMS = {'observation_1': dict(folder=str(DIC_DIRECTORY), stages=FRAME_RANGE, run=1, force_N=0.0)}
FIT_CASES, PREDICT_CASES = ('observation_1',), ()
INPUTS_CONFIGURED = True
DATA_MODE, DATA_PROVENANCE = 'dic', 'experimental_dic'
DIC_UNIT, DIC_COORDINATE_STATE = 'mm', 'deformed'
DISPLACEMENT_REFERENCE = 'initial_reference_image'
FORCE_REFERENCE = 'force_increment_from_record_start'
FORCE_REFERENCE_NOTE = ''
FORCE_ASSUMED = False
FORCE_PAIRING_CSV = DIC_DIRECTORY / 'force_pairing.csv'

# Physical domain and plane-stress parameters.
DOMAIN_SOURCE = 'dic_reference_bounds'
GEO_L, GEO_H = 110.0, 20.0
THICKNESS, LOAD_SECTION_WIDTH = 3.2, 20.0
LOAD_SECTION_WIDTH_SOURCE = 'dic_reference_bounds'
INTERNAL_SIDE_BOUNDARY = 'traction_free_approximation'
REGISTRATION = dict(
    mode='assumed_center',
    matrix=[[0.0, 1.0], [1.0, 0.0]],
    cloud_center_fem_mm=[GEO_L / 2, GEO_H / 2],
    note='Reference coordinates [X-DX, Y-DY] aligned to specimen loading (x) and width (y) axes.',
)
MESH_SOURCE = 'configured_grid'
NEL_X, NEL_Y = 111, 19
PRIMARY_NU, NU_VALUES = 0.30, (0.30,)
DISPLACEMENT_COMPONENT_WEIGHTS = (1.0, 1.0)
OUTSIDE_POINT_POLICY = 'reject'

# Adjoint H1 solver and 1D bar comparison settings.
REGULARIZATION_MODE = 'gradient'
GAMMA_SCAN_POINTS = 50
GAMMA_CANDIDATES = tuple(np.logspace(-12, -4, GAMMA_SCAN_POINTS))
DIC_GAMMA_CANDIDATES_BY_ACQUISITION = dict.fromkeys(
    ('central_minimum',),
    tuple(np.geomspace(5e-10, 5e-8, GAMMA_SCAN_POINTS)),
)
MAX_ITER, MAX_FUN = 1500, 12000
FTOL, GTOL = 1e-12, 1e-8
BAR1D_ELEMENTS, BAR1D_REMOVE_ROTATION = 50, True
BAR1D_OBSERVATION_MODE = 'fullpoint'
BAR1D_GAMMA_CANDIDATES = GAMMA_CANDIDATES
BAR1D_CALIBRATION_OVERLAY = None

# Independent tensile calibration settings.
CALIBRATION_ID = 'calibration_monotonic'
CALIBRATION_ROOT = EXPERIMENT_ROOT / 'calibration_monotonic'
CALIBRATION_INPUT_MODE = 'folders'
CALIBRATION_GEOMETRY = CALIBRATION_ROOT / 'geometry.xlsx'
CALIBRATION_MANIFEST = CALIBRATION_ROOT / 'specimens.csv'
CALIBRATION_OUTPUT = CALIBRATION_ROOT / 'results'
CALIBRATION_CSV = CALIBRATION_OUTPUT / 'fit' / 'group_summary.csv'
CALIBRATION_BATCH = '1023'
CALIBRATION_METHOD = 'individual_window_joint_3pct_monotone'
CALIBRATION_COMPARISON_ENABLED = False
CALIBRATION_BASELINE_POINTS = 10
CALIBRATION_MAX_DEVIATION, CALIBRATION_TIME_LIMIT = 0.03, 40.0
CALIBRATION_SETTINGS = dict(
    search_start_fraction=0.05, search_end_fraction=0.80,
    grid_step_fraction=0.025, minimum_width_fraction=0.10, minimum_points=60,
    minimum_r2=0.995, maximum_half_slope_difference=0.05, minimum_positive_strain_steps=0.90,
)
CALIBRATION_TREND_METHOD = 'natural_cubic'
MATERIAL_X_SIGN = -1
REGION_INFILL_PERCENT = ()
REGION_BOUNDARIES_X = ()
REGION_BOUNDARIES_CENTERED_X = ()
REGION_BOUNDARIES_MANUFACTURING_X = (-40.0, -24.0, -8.0, 8.0, 24.0, 40.0)

# Dogbone specimen geometry and seven printed regions.
SPECIMEN_GEOMETRY = dict(
    total_length=220.0, grip_width=40.0, gauge_width=20.0,
    parallel_length=150.0, grip_length=25.0, thickness=3.2,
)
SPECIMEN_INFILL_PERCENT = (40, 50, 60, 70, 80, 90, 100)
SPECIMEN_REGION_LENGTHS_MM = (35.0, 16.0, 16.0, 16.0, 16.0, 16.0, 35.0)
SPECIMEN_MODIFIER_OVERLAP_MM = 0.1
SPECIMEN_ROI_SCHEMATIC_MM = (-56.0, 56.0, -11.0, 11.0)

# Fully convolutional U-Net architecture and mesh discretization rule.
NETWORK = dict(config_type='mix', filters_list=[2, 32, 64, 128], kernel_size=3, use_batch_norm=True)
NETWORK_MESH = dict(
    density_x=1.0, density_y=1.0, min_nodes=20,
    pooling_stages=len(NETWORK['filters_list']) - 2,
)
RANDOM_SEED = 20261109

# Synthetic dataset generation (Table 1).
DATASET_GENERATION = dict(
    output_root=ALGORITHM_ROOT / 'data', source_count=20000, mixed_count=20000,
    seed=20261113, family_ratios=dict(exp=0.6, bil=0.1, grf=0.3),
    split_ratios=dict(train=0.7, val=0.2, test=0.1), aspect_ratio=(4.0, 8.0),
    thickness_mm=3.2, nu=PRIMARY_NU, reference_force_N=1.0, max_principal_strain=0.008,
    grf_relative_length=(0.8, 1.2), grf_sigma_g=1.0, max_attempts=25,
    storage_dtype='float32', batch_size=16, physics_cache_rtol=1e-3,
    normalization_length_mm=100.0, normalization_force_N=300.0,
    groups=(
        dict(name='g1', width_mm=(16.0, 19.0), fraction=0.375, materials=dict(
            exp=dict(gradient=(-0.45, 0.45), modulus_MPa=(800.0, 2200.0), force_N=(100.0, 300.0)),
            bil=dict(gradient=(-0.25, 0.60), modulus_MPa=(1200.0, 3000.0), force_N=(200.0, 400.0)),
            grf=dict(modulus_MPa=(1800.0, 3500.0), force_N=(150.0, 500.0)))),
        dict(name='g2', width_mm=(19.0, 23.0), fraction=0.5, materials=dict(
            exp=dict(gradient=(-0.40, 0.40), modulus_MPa=(1200.0, 3000.0), force_N=(150.0, 500.0)),
            bil=dict(gradient=(-0.15, 0.40), modulus_MPa=(1800.0, 3500.0), force_N=(100.0, 300.0)),
            grf=dict(modulus_MPa=(800.0, 2200.0), force_N=(200.0, 400.0)))),
        dict(name='g3', width_mm=(23.0, 24.0), fraction=0.125, materials=dict(
            exp=dict(gradient=(-0.30, 0.30), modulus_MPa=(1800.0, 3500.0), force_N=(200.0, 400.0)),
            bil=dict(gradient=(-0.25, 0.75), modulus_MPa=(800.0, 2200.0), force_N=(150.0, 500.0)),
            grf=dict(modulus_MPa=(1200.0, 3000.0), force_N=(100.0, 300.0)))),
    ),
)

# Data loading, training, and evaluation settings.
NETWORK_DATA = dict(
    dataset_root=DATASET_GENERATION['output_root'], batch_size=16,
    seed=RANDOM_SEED, num_workers=0, pin_memory=False, verify_hashes=True,
    tensor_dtype='float32', noise_percent=0.0,
    train_noise_levels=(0.0, 2.0, 4.0, 6.0, 8.0, 10.0), loading_mode='resident',
)

NETWORK_TRAIN = dict(
    device='auto', method='MSE', modulus_scale='apparent', min_axial_strain=1e-6,
    learning_rate=3e-4, epochs=2000, lr_patience=10, stop_patience=25, cpu_threads=1,
    output=RESULTS_ROOT / 'network_training' / 'equiv_noisy',
)

NETWORK_EVALUATION = dict(
    split='test', checkpoints={}, noise_levels=(0.0, 2.0, 4.0, 6.0, 8.0, 10.0),
    seed=RANDOM_SEED, sample_ids=(), field_sample_ids=(), forward_check=False, warmup=1,
    include_apparent_reference=False, include_adjoint=False,
    adjoint_gamma=None, adjoint_gamma_source='',
    adjoint_max_iter=500, adjoint_max_fun=5000, adjoint_ftol=1e-12, adjoint_gtol=1e-8,
    output=RESULTS_ROOT / 'network_evaluation' / 'test_adjoint_comparison',
)

# Out-of-range modulus and tensile load evaluation (Section 3.3, Fig. 11).
NETWORK_MODULUS_RANGE = dict(
    length_mm=110.0, width_mm=20.0, equality_rtol=1e-8,
    materials=dict(
        bil=dict(Ex=1.14, Ey=0.94),
        exp=dict(Ex=float(np.exp(-0.25)), Ey=float(np.exp(0.27))),
        grf=dict(grf_E_min=1600.0, grf_E_max=1880.0, grf_sigma_g=1.0, grf_ell=20.0, grf_seed=20261202),
        grf_alternative=dict(grf_E_min=1150.0, grf_E_max=2200.0, grf_sigma_g=1.0, grf_ell=22.0, grf_seed=20261217),
    ),
    cases=(
        ('bil_baseline', 'bil', 2000.0, 280.0),
        ('exp_baseline', 'exp', 2000.0, 280.0),
        ('grf_baseline', 'grf', 2000.0, 280.0),
        ('exp_high_10x', 'exp', 20000.0, 4200.0),
        ('grf_low_10x', 'grf', 200.0, 14.0),
        ('exp_high_100x', 'exp', 200000.0, 56000.0),
        ('grf_low_100x', 'grf', 20.0, 1.12),
        ('bil_in_range', 'bil', 2500.0, 290.0),
        ('exp_high', 'exp', 30000.0, 5600.0),
        ('grf_low', 'grf', 150.0, 12.0),
        ('grf_low_alternative', 'grf_alternative', 150.0, 12.0),
    ),
    figure_cases=('bil_in_range', 'exp_high', 'grf_low_alternative'),
    output=RESULTS_ROOT / 'network_evaluation' / 'modulus_range_extrapolation',
)

NETWORK_EXPERIMENT = dict(
    prepared=None, checkpoint=None, observation='observation_1',
    training_manifest=None, output=None, forward_check=True, adjoint=None,
    matched_adjoint=False, adjoint_gamma=None, adjoint_gamma_source='',
    adjoint_max_iter=500, adjoint_max_fun=5000, adjoint_ftol=1e-12,
    adjoint_gtol=1e-8, warmup=1,
)

# Publication figure export and styling.
FIGURE_DPI = 1200
FIGURE_FORMATS = ('png', 'pdf')
FIELD_COLORMAPS = dict(value='viridis', absolute_error='Blues', signed_residual='RdBu_r')
FIELD_COLORBAR = dict(fraction=0.046, pad=0.02, tick_count=5, width=0.046, gap=0.02)
FIGURE_STYLE = {
    'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.cal': 'cmsy10',
    'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 11,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8,
}
NETWORK_PLOT_STYLE = {
    'axes.labelsize': 17, 'axes.titlesize': 20,
    'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 11,
}
NETWORK_ECDF_TICKS_PERCENT = (0, 5, 10, 15, 20)
NETWORK_SCALING_NOISE_ECDF_TICKS_PERCENT = (0, 10, 20, 30, 40, 50)
NETWORK_SCALING_NOISE_METHODS = (
    'fixed_clean', 'fixed_noisy',
    'equiv_clean', 'equiv_noisy',
)
NETWORK_ERROR_FIELD_MAX_PERCENT = 20.0
NETWORK_SCALING_NOISE_PLOT_STYLES = {
    'fixed_clean': dict(label='Fixed–Clean', color='#8494A3', linestyle='-', marker=None, linewidth=1.36, zorder=2),
    'fixed_noisy': dict(label='Fixed–Noisy', color='#245575', linestyle='-', marker=None, linewidth=1.56, zorder=3),
    'equiv_clean': dict(label='Equiv–Clean', color='#089787', linestyle='-', marker=None, linewidth=1.42, zorder=4),
    'equiv_noisy': dict(label='Equiv–Noisy', color='#D43F17', linestyle='-', marker=None, linewidth=1.80, zorder=5),
}
METHOD_COLORS = {'A': '#284B63', 'reference': '#777777'}
NETWORK_COMPARISON_STYLES = {
    'MSE': dict(label='MSE', color='#E41A1C', linestyle='-', marker='o'),
    'Apparent Modulus': dict(label='Constant Eeq', color='#555555', linestyle='--', marker='x'),
    'A': dict(label='ASM Calibration', color=METHOD_COLORS['A'], linestyle='-.'),
}
DIMENSION_COLORS = dict(bar1d='#E41A1C', plane2d='#377EB8')
EXPERIMENT_COMPARISON_STYLES = dict(
    reference_linestyles=dict(calibration='-', continuous='-.'),
    reference_linewidths=dict(calibration=2.0, continuous=1.3),
    regional_legend_handlelength=2.8,
    regional_legend_anchor=(0.0, 1.0),
    regional_legend_columns=1,
    bar1d=dict(ls='--', linewidth=1.5, zorder=3),
    plane2d=dict(ls='-', linewidth=1.5, zorder=2.5),
    calibration=dict(color='#4DAF4A', ls='-', linewidth=1.5, zorder=2),
    continuous=dict(color='#7F3C8D', ls='-.', linewidth=1.1, zorder=1),
    dic=dict(color='#4DAF4A', ls='-', linewidth=1.1, marker='o',
             markersize=2.8, markeredgewidth=0.8, markerfacecolor='white', zorder=4),
)
EXPERIMENT_FIGURE_CANVAS = dict(
    inputs_pt=(644, 504), inputs_specimen_height_pt=220, inputs_calibration_width_fraction=0.46,
    forward_width_in=8.0, forward_row_height_in=1.0, forward_margin_in=0.5,
    residual_in=(5.2, 3.75), asm_in=(8.0, 2.95),
    comparison_experiment_in=(9.0, 6.0),
    comparison_column_in=2.75, comparison_extra_width_in=0.75,
    comparison_width_limits_in=(6.75, 15.5),
    comparison_row_in=(0.92, 1.0), comparison_margin_in=(0.48, 0.5),
)
EXPERIMENT_COMPARISON_LABELS = dict(
    dic='DIC Measurement',
    bar1d_inversion='1D Bar Inversion',
    plane2d_inversion='ASM Calibration',
    bar1d_prediction='1D Bar Prediction',
    plane2d_prediction='ASM Prediction',
    calibration='Layerwise Calibration',
    continuous='Gradient Reference',
)
CALIBRATION_PLOT_COLORS = dict(specimens='#56B4E9', mean='#377EB8', trend='#FF7F00', fit='#377EB8')
SPECIMEN_REGION_COLORS = ('#66629A', '#5B7BA1', '#5192A2', '#49A79F', '#52BD96', '#7AD07F', '#B1DE5C')
OUTPUT_WORKFLOW_NAMES = dict(dic2d='dic_experiment', geometry='specimen_figures')
CASE_OUTPUT = RESULTS_ROOT / 'dic2d' / DATASET_ID
RUN_NAME = DATASET_ID
