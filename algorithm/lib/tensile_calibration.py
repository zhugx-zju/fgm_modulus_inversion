"""Shared tensile regression, candidate windows and channel reader (mm/N/MPa)."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Settings:
    search_start_fraction: float = 0.05
    search_end_fraction: float = 0.80
    grid_step_fraction: float = 0.025
    minimum_width_fraction: float = 0.15
    minimum_points: int = 60
    minimum_r2: float = 0.995
    maximum_half_slope_difference: float = 0.05
    minimum_positive_strain_steps: float = 0.90


@dataclass
class Specimen:
    specimen_id: str
    infill: int
    width_mm: float
    thickness_mm: float
    gauge_mm: float
    source: str
    selected_block: int
    time_s: np.ndarray
    force_n: np.ndarray
    displacement_mm: np.ndarray
    extension_mm: np.ndarray
    baseline_force_n: float
    peak_index: int

    @property
    def area_mm2(self) -> float:
        return self.width_mm * self.thickness_mm

    @property
    def stress_mpa(self) -> np.ndarray:
        return (self.force_n - self.baseline_force_n) / self.area_mm2

    @property
    def raw_strain(self) -> np.ndarray:
        return self.extension_mm / self.gauge_mm


@dataclass(frozen=True)
class Fit:
    specimen_id: str
    lower_stress_mpa: float
    upper_stress_mpa: float
    modulus_mpa: float
    intercept_mpa: float
    r2: float
    half_slope_difference: float
    positive_strain_steps: float
    point_count: int
    strain_zero: float
    strain_min: float
    strain_max: float
    force_min_n: float
    force_max_n: float
    accepted: bool


def read_blocks(path: Path, *, time_overlap_audit: list[dict] | None = None,
                require_extension: bool = True) -> list[np.ndarray]:
    frame = pd.read_excel(path, engine="pyxlsb", header=None)
    if frame.shape[1] % 4:
        raise ValueError(f"{path}: expected columns in time/force/displacement/extension blocks")
    blocks = []
    for start in range(0, frame.shape[1], 4):
        headers = tuple(str(value).split("_")[0] for value in frame.iloc[0, start : start + 4])
        if headers != ("时间", "力", "位移", "变形"):
            raise ValueError(f"{path}: unexpected channel order {headers}")
        block = frame.iloc[1:, start : start + 4].apply(pd.to_numeric, errors="coerce")
        required = [0, 1, 3] if require_extension else [0, 1, 2]
        block = block.dropna(subset=block.columns[required])
        values = block.to_numpy(dtype=float)
        if len(values) < 3:
            blocks.append(np.empty((0, 4)))
            continue
        time = values[:, 0]
        reversals = np.flatnonzero(np.diff(time) < 0)
        if reversals.size:
            if time_overlap_audit is None:
                raise ValueError(f"{path}: time decreases in block {start // 4 + 1}")
            intervals = [(float(time[i+1]), float(time[i])) for i in reversals]
            removed = np.zeros(len(values), dtype=bool)
            for lower, upper in intervals:
                removed |= (time >= lower) & (time <= upper)
            time_overlap_audit.append(dict(block=start // 4 + 1, intervals_s=intervals,
                removed_count=int(removed.sum()), first_removed_index=int(np.flatnonzero(removed)[0]),
                removed_force_min_N=float(values[removed, 1].min()),
                removed_force_max_N=float(values[removed, 1].max())))
            values = values[~removed]
            if len(values) < 3 or np.any(np.diff(values[:, 0]) < 0):
                raise ValueError(f"{path}: no valid block after discarding overlapping times")
        blocks.append(values)
    return blocks


def linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    sxx = float(np.dot(x - x_mean, x - x_mean))
    if sxx <= 0:
        return float("nan"), float("nan"), float("nan")
    slope = float(np.dot(x - x_mean, y - y_mean) / sxx)
    intercept = y_mean - slope * x_mean
    residual = y - (slope * x + intercept)
    syy = float(np.dot(y - y_mean, y - y_mean))
    r2 = 1 - float(np.dot(residual, residual)) / syy if syy > 0 else float("nan")
    return slope, intercept, r2


def evaluate_fit(specimen: Specimen, lower: float, upper: float, settings: Settings) -> Fit | None:
    stress = specimen.stress_mpa[: specimen.peak_index + 1]
    strain = specimen.raw_strain[: specimen.peak_index + 1]
    force = specimen.force_n[: specimen.peak_index + 1]
    indices = np.flatnonzero((stress >= lower) & (stress <= upper))
    if len(indices) < settings.minimum_points:
        return None
    x, y, f = strain[indices], stress[indices], force[indices]
    slope, intercept, r2 = linear_fit(x, y)
    if not math.isfinite(slope) or slope <= 0:
        return None
    midpoint = (lower + upper) / 2
    left = y <= midpoint
    right = y > midpoint
    if min(int(np.sum(left)), int(np.sum(right))) < settings.minimum_points // 4:
        return None
    first_slope, _, _ = linear_fit(x[left], y[left])
    last_slope, _, _ = linear_fit(x[right], y[right])
    half_difference = abs(first_slope - last_slope) / slope
    positive_steps = float(np.mean(np.diff(x) >= 0))
    strain_zero = -intercept / slope
    corrected_strain = x - strain_zero
    accepted = (
        r2 >= settings.minimum_r2
        and half_difference <= settings.maximum_half_slope_difference
        and positive_steps >= settings.minimum_positive_strain_steps
    )
    return Fit(
        specimen_id=specimen.specimen_id,
        lower_stress_mpa=lower,
        upper_stress_mpa=upper,
        modulus_mpa=slope,
        intercept_mpa=intercept,
        r2=r2,
        half_slope_difference=half_difference,
        positive_strain_steps=positive_steps,
        point_count=len(indices),
        strain_zero=strain_zero,
        strain_min=float(np.min(corrected_strain)),
        strain_max=float(np.max(corrected_strain)),
        force_min_n=float(np.min(f)),
        force_max_n=float(np.max(f)),
        accepted=accepted,
    )


def candidate_windows(group: list[Specimen], settings: Settings) -> list[tuple[float, float]]:
    minimum_peak = min(float(np.max(s.stress_mpa[: s.peak_index + 1])) for s in group)
    grid = np.arange(
        settings.search_start_fraction,
        settings.search_end_fraction + settings.grid_step_fraction / 2,
        settings.grid_step_fraction,
    )
    windows = [
        (float(lo * minimum_peak), float(hi * minimum_peak))
        for lo in grid
        for hi in grid
        if hi - lo >= settings.minimum_width_fraction - 1e-12
    ]
    return sorted(windows, key=lambda item: (-(item[1] - item[0]), item[0]))
