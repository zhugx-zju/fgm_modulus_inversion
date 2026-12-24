"""Redraw the saved layerwise forward calculation or assemble the experimental input figure."""

if __package__:
    from . import _bootstrap
else:
    import _bootstrap

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from lib.dic_case_workflow import load_prepared_observations
from lib.dic_preprocessing import plot_layerwise_forward_displacement
from lib.experiment_data import file_sha256
from lib.results_io import compose_experimental_inputs
from script.dic2d_02_forward_calibrated import main as _compute_main


def _paired_metadata(directory, provenance, workflow, status):
    path = directory/'run_metadata.json'
    record = json.loads(path.read_text(encoding='utf-8'))
    if (record['workflow'] != workflow or record['status'] != status or
            any(record[k] != provenance[k] for k in ('prepared_metadata_sha256', 'prepared_fields_sha256'))):
        raise ValueError(f'{directory} must contain a completed {workflow} result for the specified preparation')
    return record, path


def _native_forward(source, cfg, arrays, metadata, provenance, observation, nu):
    _, record_path = _paired_metadata(source, provenance, 'dic_calibrated_forward', 'computed')
    case = observation or (next(iter(cfg.PLATFORMS)) if len(cfg.PLATFORMS) == 1 else None)
    nu = nu if nu is not None else (cfg.NU_VALUES[0] if len(cfg.NU_VALUES) == 1 else None)
    if case not in cfg.PLATFORMS or nu not in cfg.NU_VALUES:
        raise ValueError('Specify the saved --observation and --nu for multi-condition preparations')
    directory = source/f'nu_{nu:.2f}'
    array_path = directory/'fields.npz'
    table_path = directory/case/'point_fields.csv'
    with np.load(array_path, allow_pickle=False) as values:
        predicted = values[f'{case}_prediction'].reshape(-1, 2)
    xy = arrays[f'{case}_coordinates']
    observed = arrays[f'{case}_observed'].reshape(-1, 2)
    points = pd.read_csv(table_path)
    np.testing.assert_allclose(points[['x_mm', 'y_mm']], xy, atol=1e-12, rtol=0)
    np.testing.assert_allclose(points[['dic_ux_mm', 'dic_uy_mm']], observed, atol=1e-12, rtol=0)
    np.testing.assert_allclose(points[['forward_ux_mm', 'forward_uy_mm']], predicted, atol=1e-12, rtol=0)
    scales = points[['dic_deformation_rms_ux_mm', 'dic_deformation_rms_uy_mm']].to_numpy()
    np.testing.assert_allclose(scales, np.broadcast_to(scales[0], scales.shape), rtol=0, atol=0)
    np.testing.assert_allclose(points[['forward_relative_error_ux_percent', 'forward_relative_error_uy_percent']],
                               100*(predicted-observed)/scales[0], rtol=1e-9, atol=1e-10)
    tolerance = metadata['platforms'][case].get('reference_coordinate_tolerance_mm', 1e-5)
    sources = (record_path, array_path, table_path)
    return (xy, observed, predicted, scales[0], arrays.get(f'{case}_grid_ids')), tolerance, sources


def _roi_forward(source, provenance, calibration_hash):
    record, record_path = _paired_metadata(source, provenance, 'dic_network_roi_diagnostic', 'completed')
    if record['calibration_reference']['calibration_source_sha256'] != calibration_hash:
        raise ValueError('The ROI forward calculation and calibration curve must use the same calibration')
    inputs_path, fields_path, metrics_path = (source/name for name in ('input.npz', 'fields.npz', 'comparison.csv'))
    with np.load(inputs_path, allow_pickle=False) as inputs, np.load(fields_path, allow_pickle=False) as fields:
        xy, observed = inputs['coordinates'], inputs['displacement_observed']
        np.testing.assert_array_equal(xy, fields['coordinates'])
        np.testing.assert_array_equal(observed, fields['displacement_observed'])
        ny, nx = inputs['valid_mask'].shape
        if not np.all(inputs['valid_mask']):
            raise ValueError('This frozen ROI forward result requires a complete rectangular grid')
        grid_ids = np.column_stack(tuple(axis.ravel() for axis in np.indices((ny, nx))))
        predicted = fields['displacement_calibrated_aligned']
        network = fields['displacement_pred_aligned']
    weights = np.ones((ny, nx))
    weights[[0, -1], :] *= .5
    weights[:, [0, -1]] *= .5
    rms = np.sqrt(np.average(np.stack((network-observed, predicted-observed))**2,
                             axis=1, weights=weights.ravel()))
    metrics = pd.read_csv(metrics_path)
    calibrated = metrics.method == 'calibrated'
    order = [metrics[~calibrated].index.item(), metrics[calibrated].index.item()]
    metrics = metrics.loc[order]
    np.testing.assert_allclose(1e3*rms[:, 0], metrics.axial_RMS_um, rtol=1e-9)
    percentages = metrics[['axial_relative_error_percent', 'transverse_relative_error_percent']].to_numpy()
    scales = 100*rms/percentages
    np.testing.assert_allclose(scales[0], scales[1], rtol=1e-9)
    return (xy, observed, predicted, scales[1], grid_ids), 1e-5, (record_path, inputs_path, fields_path, metrics_path)


def _assemble(args):
    from geometry.plot_specimen import plot_specimen

    prepared = args.input.resolve()
    cfg, arrays, metadata, provenance = load_prepared_observations(prepared)
    calibration = args.calibration.resolve()
    calibration_hash = metadata['calibration_source_sha256']
    if file_sha256(calibration) != calibration_hash:
        raise ValueError('Supply the group_summary.csv used by the frozen preparation')
    calibration_pdf = calibration.with_name('infill_modulus_mean_sd.pdf')
    if not calibration_pdf.is_file():
        raise FileNotFoundError(calibration_pdf)

    forward = args.forward_source or prepared.parent/'forward_calibrated'
    if args.roi_prediction:
        fields, tolerance, sources = _roi_forward(args.roi_prediction, provenance, calibration_hash)
        default_output = args.roi_prediction/'figures'
    else:
        fields, tolerance, sources = _native_forward(
            forward, cfg, arrays, metadata, provenance, args.observation, args.nu)
        default_output = forward/'figures'
    output = (args.output or default_output).resolve()

    layer_order = list(cfg.REGION_INFILL_PERCENT)
    colors = dict(zip(cfg.SPECIMEN_INFILL_PERCENT, cfg.SPECIMEN_REGION_COLORS))
    cfg.SPECIMEN_INFILL_PERCENT = layer_order
    cfg.SPECIMEN_REGION_COLORS = [colors[infill] for infill in layer_order]
    source_paths = (prepared/'run_metadata.json', prepared/'fields.npz', calibration, calibration_pdf, *sources)
    checksums = {str(p.resolve()): file_sha256(p) for p in source_paths}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        workspace = Path(directory)
        plot_specimen(cfg, workspace/'specimen')
        specimen = workspace/'specimen'/'graded_specimen_regions_and_dimensions.pdf'
        displacement_pdf, residual_pdf = plot_layerwise_forward_displacement(
            workspace/'forward', *fields, affine_tolerance_mm=tolerance)
        stem = workspace/'experimental_inputs'
        compose_experimental_inputs(specimen, calibration_pdf, residual_pdf, stem)
        if any(file_sha256(Path(path)) != digest for path, digest in checksums.items()):
            raise RuntimeError('An experimental figure source changed during rendering')
        for figure_stem in (stem, displacement_pdf.with_suffix('')):
            for extension in ('.pdf', '.png'):
                figure = figure_stem.with_suffix(extension)
                figure.replace(output/figure.name)
    (output/'experimental_inputs_sources.json').write_text(json.dumps(dict(
        case_id=metadata['case_id'], fem_x_infill_percent=layer_order,
        manufacturing_infill_percent=layer_order[::metadata['material_registration']['manufacturing_x_fem_coefficient']],
        forward_source='frozen_roi_prediction' if args.roi_prediction else 'frozen_stage_2',
        input_figure_panel_c='Layerwise forward relative residuals',
        full_forward_figure=displacement_pdf.name,
        displacement_rms_scale_mm=fields[3].tolist(), source_sha256=checksums,
        command=sys.argv,
    ), indent=2)+'\n', encoding='utf-8')
    print(output/'experimental_inputs.pdf')


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    if '--experimental-inputs' not in arguments:
        return _compute_main(['--plot-only', *arguments])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experimental-inputs', action='store_true')
    parser.add_argument('--input', type=Path, required=True, help='Prepared DIC directory')
    parser.add_argument('--calibration', type=Path, required=True, help='Hash-matched group_summary.csv')
    parser.add_argument('--output', type=Path, help='Directory for the experimental input figure')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--forward-source', type=Path, help='Saved forward check (defaults to sibling forward_calibrated)')
    source.add_argument('--roi-prediction', type=Path, help='Saved ROI diagnostic with layerwise forward fields')
    parser.add_argument('--observation', help='Observation identity in a multi-observation stage 2')
    parser.add_argument('--nu', type=float, help='Poisson ratio in a multi-ratio stage 2')
    parsed = parser.parse_args(arguments)
    if parsed.roi_prediction and (parsed.observation is not None or parsed.nu is not None):
        parser.error('--observation and --nu select only a stage 2 result')
    _assemble(parsed)


if __name__ == "__main__":
    main()
