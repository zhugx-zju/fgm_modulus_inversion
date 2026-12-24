"""STL geometry builders for tensile specimen and modifier zones."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]
Tri = Tuple[int, int, int]
NamedMesh = Tuple[str, List[Vec3], List[Tri]]


@dataclass(frozen=True)
class ModifierConfig:
    gauge_length: float = 50.0
    gauge_width: float = 13.0
    thickness: float = 3.2
    overlap: float = 0.10


@dataclass(frozen=True)
class SmoothDogboneConfig:
    """Dimensions of a flat dogbone with tangent-continuous shoulders, in mm."""

    total_length: float
    grip_width: float
    gauge_width: float
    parallel_length: float
    grip_length: float
    thickness: float
    shoulder_segments: int = 32


def signed_area(poly: Sequence[Vec2]) -> float:
    area = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def cross2(a: Vec2, b: Vec2, c: Vec2) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def point_in_triangle(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool:
    c1 = cross2(a, b, p)
    c2 = cross2(b, c, p)
    c3 = cross2(c, a, p)
    has_neg = (c1 < 0.0) or (c2 < 0.0) or (c3 < 0.0)
    has_pos = (c1 > 0.0) or (c2 > 0.0) or (c3 > 0.0)
    return not (has_neg and has_pos)


def triangulate_polygon(poly: Sequence[Vec2]) -> List[Tri]:
    if len(poly) < 3:
        raise ValueError("Polygon needs at least 3 points.")

    points = list(poly)
    if signed_area(points) < 0:
        points.reverse()

    idx = list(range(len(points)))
    tris: List[Tri] = []
    guard = 0

    while len(idx) > 3:
        guard += 1
        if guard > 10_000:
            raise RuntimeError("Triangulation failed; check polygon validity.")

        ear_found = False
        m = len(idx)
        for i in range(m):
            i_prev = idx[(i - 1) % m]
            i_curr = idx[i]
            i_next = idx[(i + 1) % m]

            a = points[i_prev]
            b = points[i_curr]
            c = points[i_next]

            if cross2(a, b, c) <= 0:
                continue

            contains_point = False
            for j in idx:
                if j in (i_prev, i_curr, i_next):
                    continue
                if point_in_triangle(points[j], a, b, c):
                    contains_point = True
                    break
            if contains_point:
                continue

            tris.append((i_prev, i_curr, i_next))
            del idx[i]
            ear_found = True
            break

        if not ear_found:
            raise RuntimeError("No ear found; polygon may be self-intersecting.")

    tris.append((idx[0], idx[1], idx[2]))
    return tris


def build_extruded_mesh(poly: Sequence[Vec2], thickness: float) -> Tuple[List[Vec3], List[Tri]]:
    points = list(poly)
    if signed_area(points) < 0:
        points.reverse()

    n = len(points)
    bottom: List[Vec3] = [(x, y, 0.0) for (x, y) in points]
    top: List[Vec3] = [(x, y, thickness) for (x, y) in points]
    vertices = bottom + top

    faces: List[Tri] = []
    cap = triangulate_polygon(points)

    faces.extend((a + n, b + n, c + n) for (a, b, c) in cap)
    faces.extend((c, b, a) for (a, b, c) in cap)

    for i in range(n):
        j = (i + 1) % n
        i0, j0 = i, j
        i1, j1 = i + n, j + n
        faces.append((i0, j0, j1))
        faces.append((i0, j1, i1))

    return vertices, faces


def tri_normal(v1: Vec3, v2: Vec3, v3: Vec3) -> Vec3:
    ux, uy, uz = (v2[0] - v1[0], v2[1] - v1[1], v2[2] - v1[2])
    vx, vy, vz = (v3[0] - v1[0], v3[1] - v1[1], v3[2] - v1[2])
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    return (nx, ny, nz)


def write_ascii_stl(path: Path, name: str, vertices: Sequence[Vec3], faces: Iterable[Tri]) -> None:
    with path.open("w", encoding="ascii", newline="\n") as f:
        f.write(f"solid {name}\n")
        for a, b, c in faces:
            n = tri_normal(vertices[a], vertices[b], vertices[c])
            f.write(f"  facet normal {n[0]:.8g} {n[1]:.8g} {n[2]:.8g}\n")
            f.write("    outer loop\n")
            for i in (a, b, c):
                x, y, z = vertices[i]
                f.write(f"      vertex {x:.8g} {y:.8g} {z:.8g}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write(f"endsolid {name}\n")


def build_smooth_dogbone_polygon(cfg: SmoothDogboneConfig) -> List[Vec2]:
    """Return a symmetric outline with zero shoulder slope at both ends."""

    if min(
        cfg.total_length,
        cfg.grip_width,
        cfg.gauge_width,
        cfg.parallel_length,
        cfg.grip_length,
        cfg.thickness,
    ) <= 0:
        raise ValueError("All smooth-dogbone dimensions must be > 0 mm.")
    if cfg.grip_width <= cfg.gauge_width:
        raise ValueError("grip_width must exceed gauge_width.")
    if cfg.shoulder_segments < 2:
        raise ValueError("shoulder_segments must be >= 2.")

    shoulder_length = (cfg.total_length - cfg.parallel_length) / 2 - cfg.grip_length
    if shoulder_length <= 0:
        raise ValueError("Total length must leave positive shoulder length on both ends.")

    half_total = cfg.total_length / 2
    half_parallel = cfg.parallel_length / 2
    shoulder_end = half_total - cfg.grip_length
    half_grip = cfg.grip_width / 2
    half_gauge = cfg.gauge_width / 2

    def smoothstep(t: float) -> float:
        return t * t * t * (10 + t * (-15 + 6 * t))

    lower: List[Vec2] = [(-half_total, -half_grip), (-shoulder_end, -half_grip)]
    for i in range(1, cfg.shoulder_segments + 1):
        t = i / cfg.shoulder_segments
        x = -shoulder_end + t * shoulder_length
        half_width = half_grip + (half_gauge - half_grip) * smoothstep(t)
        lower.append((x, -half_width))

    lower.append((half_parallel, -half_gauge))
    for i in range(1, cfg.shoulder_segments + 1):
        t = i / cfg.shoulder_segments
        x = half_parallel + t * shoulder_length
        half_width = half_gauge + (half_grip - half_gauge) * smoothstep(t)
        lower.append((x, -half_width))
    lower.append((half_total, -half_grip))

    return lower + [(x, -y) for x, y in reversed(lower)]


def make_box_polygon(x_min: float, x_max: float, y_min: float, y_max: float) -> List[Vec2]:
    return [
        (x_min, y_min),
        (x_max, y_min),
        (x_max, y_max),
        (x_min, y_max),
    ]


def _clip_polygon_at_x(
    poly: Sequence[Vec2],
    x_boundary: float,
    keep_greater: bool,
    tolerance: float = 1e-10,
) -> List[Vec2]:
    """Clip a polygon by one vertical half-plane using Sutherland--Hodgman."""

    if not poly:
        return []

    def is_inside(point: Vec2) -> bool:
        if keep_greater:
            return point[0] >= x_boundary - tolerance
        return point[0] <= x_boundary + tolerance

    def intersection(start: Vec2, end: Vec2) -> Vec2:
        dx = end[0] - start[0]
        if abs(dx) <= tolerance:
            return (x_boundary, start[1])
        fraction = (x_boundary - start[0]) / dx
        return (x_boundary, start[1] + fraction * (end[1] - start[1]))

    clipped: List[Vec2] = []
    previous = poly[-1]
    previous_inside = is_inside(previous)
    for current in poly:
        current_inside = is_inside(current)
        if current_inside:
            if not previous_inside:
                clipped.append(intersection(previous, current))
            clipped.append(current)
        elif previous_inside:
            clipped.append(intersection(previous, current))
        previous = current
        previous_inside = current_inside

    deduplicated: List[Vec2] = []
    for point in clipped:
        if not deduplicated or math.dist(point, deduplicated[-1]) > tolerance:
            deduplicated.append(point)
    if len(deduplicated) > 1 and math.dist(deduplicated[0], deduplicated[-1]) <= tolerance:
        deduplicated.pop()
    return deduplicated


def clip_polygon_to_x_range(
    poly: Sequence[Vec2], x_min: float, x_max: float
) -> List[Vec2]:
    """Return the in-plane intersection of a polygon and ``x_min <= x <= x_max``."""

    if x_min >= x_max:
        raise ValueError("x_min must be smaller than x_max.")
    clipped = _clip_polygon_at_x(poly, x_min, keep_greater=True)
    clipped = _clip_polygon_at_x(clipped, x_max, keep_greater=False)
    if len(clipped) < 3 or abs(signed_area(clipped)) <= 1e-12:
        raise ValueError("The x range does not produce a finite polygonal region.")
    return clipped


def _build_modifier_box_mesh(
    cfg: ModifierConfig,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> Tuple[List[Vec3], List[Tri]]:
    z_thickness = cfg.thickness + 2.0 * cfg.overlap
    poly = make_box_polygon(x_min, x_max, y_min, y_max)
    vertices, faces = build_extruded_mesh(poly, z_thickness)
    shifted = [(x, y, z - cfg.overlap) for (x, y, z) in vertices]
    return shifted, faces


def build_edge_extended_dogbone_modifiers(
    specimen_cfg: SmoothDogboneConfig,
    x_partitions: int,
    overlap: float = 0.10,
    parallel_region_lengths: Sequence[float] | None = None,
) -> List[NamedMesh]:
    """Partition the parallel section and continue end densities into grips."""

    if x_partitions < 2:
        raise ValueError("x_partitions must be >= 2 for edge-extended modifiers.")
    if overlap < 0:
        raise ValueError("overlap must be >= 0 mm.")
    specimen_polygon = build_smooth_dogbone_polygon(specimen_cfg)

    lengths = (
        tuple(parallel_region_lengths)
        if parallel_region_lengths is not None
        else (specimen_cfg.parallel_length / x_partitions,) * x_partitions
    )
    if len(lengths) != x_partitions or any(length <= 0 for length in lengths):
        raise ValueError("parallel_region_lengths must contain one positive length per region.")
    if abs(sum(lengths) - specimen_cfg.parallel_length) > 1e-6:
        raise ValueError("parallel_region_lengths must sum to parallel_length.")

    half_total = specimen_cfg.total_length / 2
    half_parallel = specimen_cfg.parallel_length / 2
    meshes: List[NamedMesh] = []
    cursor = -half_parallel

    for i in range(x_partitions):
        parallel_left = cursor
        cursor += lengths[i]
        x0 = -half_total if i == 0 else parallel_left
        x1 = half_total if i == x_partitions - 1 else cursor
        region_polygon = clip_polygon_to_x_range(specimen_polygon, x0, x1)
        vertices, faces = build_extruded_mesh(
            region_polygon, specimen_cfg.thickness + 2.0 * overlap
        )
        vertices = [(x, y, z - overlap) for x, y, z in vertices]
        meshes.append((f"modifier_X{i + 1:02d}", vertices, faces))
    return meshes


def write_modifier_meshes(
    output_dir: Path,
    modifier_meshes: Sequence[NamedMesh],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, vertices, faces in modifier_meshes:
        write_ascii_stl(output_dir / f"{name}.stl", name, vertices, faces)


def generate_smooth_dogbone_stl(
    output_dir: Path,
    specimen_cfg: SmoothDogboneConfig,
    filename: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    specimen_poly = build_smooth_dogbone_polygon(specimen_cfg)
    vertices, faces = build_extruded_mesh(specimen_poly, specimen_cfg.thickness)
    write_ascii_stl(output_dir / filename, filename.removesuffix(".stl"), vertices, faces)


def generate_edge_extended_dogbone_modifiers_stl(
    output_dir: Path,
    specimen_cfg: SmoothDogboneConfig,
    x_partitions: int,
    overlap: float = 0.10,
    parallel_region_lengths: Sequence[float] | None = None,
) -> None:
    meshes = build_edge_extended_dogbone_modifiers(
        specimen_cfg,
        x_partitions=x_partitions,
        overlap=overlap,
        parallel_region_lengths=parallel_region_lengths,
    )
    write_modifier_meshes(output_dir, meshes)


