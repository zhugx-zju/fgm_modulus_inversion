"""Manufacturing geometry and schematic gradient/ROI, without reading DIC."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon, Rectangle
from .specimen import specimen_definition
from .stl_builders import build_smooth_dogbone_polygon
from lib.results_io import publication_style, save_figure


def plot_specimen(cfg, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    specimen, infill, lengths = specimen_definition(cfg)
    outline = build_smooth_dogbone_polygon(specimen)
    edges = np.r_[-specimen.parallel_length/2, -specimen.parallel_length/2+np.cumsum(lengths)]
    roi = np.asarray(cfg.SPECIMEN_ROI_SCHEMATIC_MM, dtype=float)
    if (roi.shape != (4,) or not np.isfinite(roi).all() or roi[0] >= edges[1] or
            roi[1] <= edges[-2] or roi[0] < edges[0] or roi[1] > edges[-1] or
            roi[2] >= roi[3]):
        raise ValueError('Schematic ROI must intersect all layers within the axial parallel bounds and have positive height')
    with publication_style(cfg):
        colors = cfg.SPECIMEN_REGION_COLORS
        if len(colors) != len(infill):
            raise ValueError('SPECIMEN_REGION_COLORS must assign one color per infill region')
        fig, ax = plt.subplots(figsize=(7.8, 3.1), layout='constrained')
        clip = Polygon(outline, closed=True, facecolor='none')
        ax.add_patch(clip)
        for i, density in enumerate(infill):
            left = -specimen.total_length/2 if i == 0 else edges[i]
            right = specimen.total_length/2 if i == len(infill)-1 else edges[i+1]
            patch = Rectangle((left, -specimen.grip_width/2), right-left, specimen.grip_width,
                              facecolor=colors[i])
            patch.set_clip_path(clip)
            ax.add_patch(patch)
            visible_left, visible_right = max(edges[i], roi[0]), min(edges[i+1], roi[1])
            brightness = np.dot(to_rgb(colors[i]), [.2126, .7152, .0722])
            ax.text((visible_left+visible_right)/2, 0, f'{density:g}%', ha='center', va='center',
                    color='#222222' if brightness >= .6 else 'white')
        ax.add_patch(Polygon(outline, closed=True, fill=False, edgecolor='#333333', lw=.8))
        ax.add_patch(Rectangle((roi[0], roi[2]), roi[1]-roi[0], roi[3]-roi[2],
                               fill=False, ec='#B33D32', lw=1.2, ls='--'))
        ax.annotate('ROI', xy=((roi[0]+roi[1])/2, roi[2]), xytext=(0, -27),
                    ha='center', arrowprops=dict(arrowstyle='-', lw=.8, color='#B33D32'))
        def dimension(start, end, label, text_offset=(0, 4)):
            ax.annotate('', xy=start, xytext=end, arrowprops=dict(arrowstyle='<->', lw=.8))
            ax.annotate(label, xy=((start[0]+end[0])/2, (start[1]+end[1])/2),
                        xytext=text_offset, textcoords='offset points', ha='center', va='bottom')
        half = specimen.total_length/2
        dimension((-half, -37), (half, -37), f'{specimen.total_length:g} mm')
        dimension((-specimen.parallel_length/2, 29), (specimen.parallel_length/2, 29),
                  f'{specimen.parallel_length:g} mm')
        width_position = -specimen.parallel_length/2+3
        dimension((width_position, -specimen.gauge_width/2), (width_position, specimen.gauge_width/2),
                  f'{specimen.gauge_width:g} mm', (-25, 0))
        dimension((-half-7, -specimen.grip_width/2), (-half-7, specimen.grip_width/2),
                  f'{specimen.grip_width:g} mm', (-16, 0))
        ax.text(half, -49, f'Thickness: {specimen.thickness:g} mm', ha='right')
        for x, y0, y1 in [(-half, -specimen.grip_width/2, -39), (half, -specimen.grip_width/2, -39),
                          (-specimen.parallel_length/2, specimen.gauge_width/2, 32),
                          (specimen.parallel_length/2, specimen.gauge_width/2, 32)]:
            ax.plot([x, x], [y0, y1], color='#777777', lw=.6)
        ax.set(xlim=(-half-25, half+5), ylim=(-53, 44), aspect='equal')
        ax.axis('off')
        save_figure(fig, output/'graded_specimen_regions_and_dimensions', cfg)
        plt.close(fig)
    records = [dict(infill_percent=float(d), x_left_mm=float(a), x_right_mm=float(b))
               for d, a, b in zip(infill, edges[:-1], edges[1:])]
    (output/'geometry_metadata.json').write_text(json.dumps(dict(
        geometry=cfg.SPECIMEN_GEOMETRY, regions=records, region_colors=list(colors), roi_schematic_mm=roi.tolist(),
        roi_use='Illustration only; numerical ROI comes from frozen DIC coordinates.',
        shoulder='Custom smooth transition, not a declared circular fillet.'), indent=2), encoding='utf-8')


def main(config_path=None):
    from lib.config_utils import load_python_configuration
    from lib.run_layout import allocate_run
    cfg = load_python_configuration(str(config_path or Path(__file__).resolve().parents[1]/'config.py'))
    cfg.DATASET_ID = 'geometry_220mm'
    cfg.DATASET_NAME = 'graded_dogbone_220mm'
    cfg, output = allocate_run(cfg, 'geometry')
    from lib.run_layout import finalize_run
    try:
        plot_specimen(cfg, output)
    except Exception as exc:
        finalize_run(output, 'failed', error=str(exc))
        raise
    finalize_run(output, 'computed')
    print(output)
