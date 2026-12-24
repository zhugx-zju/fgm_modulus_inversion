"""Generate a 220 mm dogbone and seven outline-matched infill modifier STLs."""

from pathlib import Path

from .stl_builders import (
    SmoothDogboneConfig,
    generate_edge_extended_dogbone_modifiers_stl,
    generate_smooth_dogbone_stl,
)


def specimen_definition(configuration):
    """One manufacturing definition shared by STL and manuscript drawings."""
    import numpy as np
    specimen = SmoothDogboneConfig(**configuration.SPECIMEN_GEOMETRY)
    infill = np.asarray(configuration.SPECIMEN_INFILL_PERCENT, dtype=float)
    lengths = np.asarray(configuration.SPECIMEN_REGION_LENGTHS_MM, dtype=float)
    if (infill.ndim != 1 or len(infill) < 2 or infill.shape != lengths.shape or
            not np.isfinite(infill).all() or np.any((infill <= 0) | (infill > 100)) or
            not np.isfinite(lengths).all() or np.any(lengths <= 0) or
            not np.isclose(lengths.sum(), specimen.parallel_length)):
        raise ValueError('Infill groups and positive region lengths must partition the parallel segment')
    boundaries = np.asarray(configuration.REGION_BOUNDARIES_MANUFACTURING_X, dtype=float)
    interfaces = -specimen.parallel_length/2+np.cumsum(lengths)[:-1]
    if boundaries.shape != interfaces.shape or not np.allclose(boundaries, interfaces, rtol=0, atol=1e-9):
        raise ValueError('Manufacturing interfaces must agree with configured region lengths')
    return specimen, infill, lengths


def main(config_path=None) -> None:
    from lib.config_utils import load_python_configuration
    from lib.run_layout import allocate_run
    cfg = load_python_configuration(str(config_path or Path(__file__).resolve().parents[1]/'config.py'))
    specimen, infill, lengths = specimen_definition(cfg)
    cfg.DATASET_ID = 'geometry_220mm'
    cfg.DATASET_NAME = 'graded_dogbone_220mm'
    cfg.RESULTS_ROOT = cfg.PROJECT_ROOT/'experiment'/'3D_print'/'generated'
    cfg, output = allocate_run(cfg, 'geometry')
    generate_smooth_dogbone_stl(
        output_dir=output,
        specimen_cfg=specimen,
        filename='dogbone.stl',
    )
    generate_edge_extended_dogbone_modifiers_stl(
        output_dir=output / 'infill_regions',
        specimen_cfg=specimen,
        x_partitions=len(infill),
        overlap=cfg.SPECIMEN_MODIFIER_OVERLAP_MM,
        parallel_region_lengths=tuple(lengths),
    )
    from lib.run_layout import finalize_run
    finalize_run(output, 'computed')


