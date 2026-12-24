"""Replot saved tensile calibration curves and modulus summary without refitting."""

if __package__:
    from . import _bootstrap
else:
    import _bootstrap

import argparse
import json
from pathlib import Path
from lib.config_utils import load_python_configuration
from lib.calibration_workflow import plot_calibration_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(_bootstrap.ALGORITHM_ROOT / 'config.py'))
    parser.add_argument('--input', type=Path, required=True, help='Calibration fit directory produced by material_01_fit.py')
    args = parser.parse_args()
    output = args.input.resolve()
    source = json.loads((output.parent/'run.json').read_text(encoding='utf-8'))
    cfg = load_python_configuration(args.config)
    cfg.CALIBRATION_ROOT = output.parent.parent
    cfg.RESULTS_ROOT = cfg.CALIBRATION_ROOT/'results'
    cfg.DATASET_ID = source['dataset_id']
    cfg.CALIBRATION_ID = cfg.DATASET_ID
    cfg.CALIBRATION_BATCH = source['configuration']['CALIBRATION_BATCH']
    from lib.run_layout import allocate_run, finalize_run
    from lib.experiment_data import file_sha256
    cfg, run = allocate_run(cfg, 'fits')
    destination = run/'figures'
    try:
        plot_calibration_results(output, cfg, output_dir=destination)
    except Exception as exc:
        finalize_run(run, 'failed', error=str(exc))
        raise
    finalize_run(run, 'computed', source_directory=output.resolve(),
        source_sha256={name: file_sha256(output/name) for name in ('fields.npz', 'fit_results.csv', 'group_summary.csv', 'run_metadata.json')},
        result_directory=destination)
    print('Calibration figures:', destination)


if __name__ == '__main__':
    main()
