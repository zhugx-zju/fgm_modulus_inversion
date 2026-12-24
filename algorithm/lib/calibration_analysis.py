"""Read measured specimen dimensions and tensile workbook blocks (mm/N)."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from openpyxl import load_workbook
from .tensile_calibration import Specimen, read_blocks

def read_geometry(path: Path) -> dict[str, tuple[float, float, float]]:
    workbook = load_workbook(path, read_only=True, data_only=False)
    try:
        sheet = workbook["试验记录"]
        dimensions = {}
        for row in sheet.iter_rows(min_row=6, max_row=40, values_only=True):
            infill, index, specimen_id, width, thickness, _, gauge = row[:7]
            if specimen_id is None:
                continue
            expected_id = f"{int(infill)}-{int(index)}"
            if str(specimen_id) != expected_id:
                raise ValueError(f"Geometry specimen ID mismatch: {specimen_id!r}")
            values = (float(width), float(thickness), float(gauge))
            if not all(math.isfinite(v) and v > 0 for v in values):
                raise ValueError(f"Invalid dimensions for {expected_id}: {values}")
            if expected_id in dimensions:
                raise ValueError(f"Duplicate geometry specimen ID: {expected_id}")
            dimensions[expected_id] = values
        if not dimensions:
            raise ValueError(f"No measured specimen dimensions in {path}")
        return dimensions
    finally:
        workbook.close()


def load_specimens(root: Path, geometry: dict[str, tuple[float, float, float]], *,
                   baseline_points: int = 10, infill_percent=None,
                   ignore_time_overlap_for=()) -> tuple[list[Specimen], list[dict]]:
    if not isinstance(baseline_points, int) or baseline_points < 1:
        raise ValueError('baseline_points must be a positive integer')
    specimens = []
    block_notes = []
    infills = (sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit())
               if infill_percent is None else infill_percent)
    for infill in infills:
        for path in sorted((root / str(infill)).glob("*.xlsb")):
            try:
                if path.stem.isdecimal():
                    file_infill, index = infill, int(path.stem)
                else:
                    file_infill, index = map(int, path.stem.split("_"))
            except ValueError as exc:
                raise ValueError(f"Unexpected specimen filename: {path.name}") from exc
            if file_infill != infill:
                raise ValueError(f"Filename and folder infill disagree: {path}")
            specimen_id = f"{infill}-{index}"
            if specimen_id not in geometry:
                raise ValueError(f"No dimensions recorded for {specimen_id}")
            overlap_audit = [] if specimen_id in ignore_time_overlap_for else None
            blocks = read_blocks(path, time_overlap_audit=overlap_audit)
            if not blocks:
                raise ValueError(f"No data blocks: {path}")
            excursions = []
            for block in blocks:
                if len(block) <= baseline_points:
                    excursions.append(float("-inf"))
                else:
                    baseline = float(np.median(block[:baseline_points, 1]))
                    excursions.append(float(np.max(block[:, 1] - baseline)))
            selected = int(np.argmax(excursions))
            if not math.isfinite(excursions[selected]) or excursions[selected] <= 0:
                raise ValueError(f"No positive loading block: {path}")
            block = blocks[selected]
            if any(record['first_removed_index'] < baseline_points or
                   record['removed_force_max_N'] >= np.max(blocks[record['block'] - 1][:, 1])
                   for record in overlap_audit or ()):
                raise ValueError(f"{path}: overlapping times affect the force baseline or peak")
            baseline = float(np.median(block[:baseline_points, 1]))
            peak_index = int(np.argmax(block[:, 1] - baseline))
            if peak_index <= baseline_points:
                raise ValueError(f"Peak too early to fit: {path}")
            width, thickness, gauge = geometry[specimen_id]
            specimens.append(
                Specimen(
                    specimen_id=specimen_id,
                    infill=infill,
                    width_mm=width,
                    thickness_mm=thickness,
                    gauge_mm=gauge,
                    source=str(path.relative_to(root)),
                    selected_block=selected + 1,
                    time_s=block[:, 0],
                    force_n=block[:, 1],
                    displacement_mm=block[:, 2],
                    extension_mm=block[:, 3],
                    baseline_force_n=baseline,
                    peak_index=peak_index,
                )
            )
            block_notes.append(
                {
                    "specimen": specimen_id,
                    "source": str(path.relative_to(root)),
                    "block_peak_load_excursions_n": excursions,
                    "selected_block": selected + 1,
                }
            )
            if overlap_audit:
                block_notes[-1]['discarded_time_overlaps'] = overlap_audit
    if len({s.specimen_id for s in specimens}) != len(specimens):
        raise ValueError("Duplicate specimen IDs")
    unknown_ids = set(ignore_time_overlap_for) - {s.specimen_id for s in specimens}
    if unknown_ids:
        raise ValueError(f"Unknown specimen IDs for time overlap exclusion: {sorted(unknown_ids)}")
    return specimens, block_notes
