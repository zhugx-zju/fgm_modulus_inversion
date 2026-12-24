"""Automatic run names and explicit data/configuration/result correspondence."""
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

GENERATED_KEYS = {'CASE_OUTPUT', 'RUN_NAME', 'RUN_ID', 'CONFIG_HASH',
                  'CALIBRATION_OUTPUT', 'FRAME_SELECTION_OUTPUT'}

GENERATED_DIRECTORIES = frozenset({'results', 'data', '__pycache__', '.git', '.venv', '.pytest_cache'})


def active_source_files(root=None):
    """Return the bounded source inventory for checks and run snapshots."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    sources = []
    for directory, children, files in os.walk(root, followlinks=False):
        children[:] = sorted(name for name in children
            if name not in GENERATED_DIRECTORIES
            and not name.startswith('trained_models')
            and not (Path(directory)/name).is_symlink())
        sources.extend(Path(directory)/name for name in files if name.endswith('.py'))
    return sorted(sources)


def json_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if hasattr(value, 'tolist'):
        return value.tolist()
    return value


def configuration_values(cfg):
    return {k: json_value(v) for k, v in vars(cfg).items()
            if k.isupper() and k not in GENERATED_KEYS}


def configuration_hash(cfg):
    encoded = json.dumps(configuration_values(cfg), sort_keys=True,
                         ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def safe_id(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', str(value)):
        raise ValueError('Identifiers require 1–80 letters, digits, underscores or hyphens')
    return str(value)


def directory_name(value):
    """Use readable English components, excluding paths and Windows separators."""
    value = str(value)
    if (not value or not value.isascii() or value in {'.', '..'} or value != value.strip() or value.endswith('.') or
            re.search(r'[<>:"/\\|?*\x00-\x1f]', value)):
        raise ValueError(f'Expected a directory name, not a path: {value!r}')
    return value


def result_base(cfg, workflow):
    if workflow == 'fits':
        return Path(cfg.RESULTS_ROOT)
    names = getattr(cfg, 'OUTPUT_WORKFLOW_NAMES', {})
    dataset = getattr(cfg, 'DATASET_NAME', getattr(cfg, 'DATASET_ID', 'project'))
    return Path(cfg.RESULTS_ROOT)/directory_name(names.get(workflow, workflow))/directory_name(dataset)


def allocate_run(cfg, workflow):
    """Use the dataset directory directly; number additional numerical runs."""
    workflow = safe_id(workflow)
    dataset = safe_id(getattr(cfg, 'DATASET_ID', getattr(cfg, 'CASE_ID', 'project')))
    digest = configuration_hash(cfg)
    base = result_base(cfg, workflow)
    base.parent.mkdir(parents=True, exist_ok=True)
    output = base
    run_id = output.name
    output.mkdir(exist_ok=True)
    record = dict(schema_version=1, dataset_id=dataset, workflow=workflow,
                  config_sha256=digest, run_id=run_id, status='allocated',
                  created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                  configuration=configuration_values(cfg), output=str(output.resolve()))
    source_root = Path(__file__).resolve().parents[1]
    record['source_sha256'] = {p.relative_to(source_root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in active_source_files(source_root)}
    record['command'] = sys.argv
    record['python'] = sys.version
    try:
        record['git_revision'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source_root,
                                                        text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        record['git_revision'] = None
    try:
        record['git_dirty'] = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=source_root,
                                                         text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        record['git_dirty'] = None
    (output / 'run.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    (output / 'configuration_snapshot.json').write_text(
        json.dumps(record['configuration'], ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    resolved = SimpleNamespace(**vars(cfg))
    resolved.CASE_OUTPUT, resolved.RUN_ID, resolved.RUN_NAME = output, run_id, run_id
    resolved.CONFIG_HASH = digest
    return resolved, output


def find_prepared(cfg):
    digest = configuration_hash(cfg)
    base = result_base(cfg, 'dic2d')
    matches = []
    candidates = [base/'prepared'/'run_metadata.json']
    candidates.extend(base.parent.glob(f'{base.name}_run*/prepared/run_metadata.json'))
    for metadata in candidates:
        if not metadata.is_file():
            continue
        record = metadata.parent.parent/'run.json'
        if record.is_file() and json.loads(record.read_text(encoding='utf-8'))['config_sha256'] == digest:
            matches.append(metadata.parent)
    matches = sorted(set(matches))
    if len(matches) != 1:
        raise ValueError(f'Found {len(matches)} prepared runs for this data/configuration. '
                         'Use --input <run>/prepared, or run dic2d_01_prepare.py first.')
    return matches[0]


def finalize_run(output, status, **details):
    path = Path(output)/'run.json'
    record = json.loads(path.read_text(encoding='utf-8'))
    record.update(status=status, **json_value(details))
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def publish_stage(case_root, stage, output, summary):
    """Record stage paths and status without generating presentation reports."""
    case_root, output = Path(case_root), Path(output)
    path = case_root/'stages.json'
    catalog = json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(stages={})
    catalog['case_id'] = summary['case_id']
    catalog['stages'][stage] = dict(path=str(output.resolve()), status=summary['status'])
    path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    run_path = case_root/'run.json'
    if run_path.exists():
        run = json.loads(run_path.read_text(encoding='utf-8'))
        run['stages'], run['status'] = catalog['stages'], summary['status']
        run_path.write_text(json.dumps(run, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
