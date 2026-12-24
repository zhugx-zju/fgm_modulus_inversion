"""Generate the manuscript's grid-grouped dimensional FE dataset on CPU."""
import _bootstrap
import argparse
import json
from pathlib import Path

from lib.config_utils import load_python_configuration
from igfe_unet.utils.utils_data import plan_dataset, generate_dataset, verify_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(_bootstrap.ALGORITHM_ROOT / 'config.py'))
    parser.add_argument('--output', type=Path, help='Explicit new/empty dataset directory')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan-only', action='store_true', help='Print parameter/grid counts without FE or output files')
    mode.add_argument('--verify', action='store_true', help='Verify an existing completed dataset without generating cases')
    parser.add_argument('--source-count', type=int, help='Cases per source family for a smaller run')
    parser.add_argument('--mixed-count', type=int, help='Total mixed cases for this run')
    args = parser.parse_args()
    if args.verify:
        if args.output is None or args.source_count is not None or args.mixed_count is not None:
            parser.error('--verify requires --output and does not accept count overrides')
        print(json.dumps(verify_dataset(args.output), indent=2))
        return
    cfg = load_python_configuration(args.config)
    plan = plan_dataset(cfg, source_count=args.source_count, mixed_count=args.mixed_count)
    if args.plan_only:
        print(json.dumps(plan['summary'], indent=2))
        return
    output = args.output or cfg.DATASET_GENERATION['output_root']
    record = generate_dataset(plan, output)
    print(json.dumps(verify_dataset(output), indent=2))
    print(f'Dataset: {Path(output).resolve()}')
    print(f'Elapsed: {record["elapsed_seconds"]:.2f} s')


if __name__ == '__main__':
    main()
