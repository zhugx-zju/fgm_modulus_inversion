"""Save mainline results, provenance, modulus maps and width profiles."""

import json
from pathlib import Path
import platform
import subprocess
import sys
from contextlib import contextmanager

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

from .experiment_data import file_sha256
from .run_layout import active_source_files, json_value


def figure_options(configuration=None):
    """Use current central export settings when replotting frozen numerical data."""
    if configuration is None:
        from .config_utils import load_python_configuration
        configuration = load_python_configuration(str(Path(__file__).resolve().parents[1]/'config.py'))
    values = configuration if isinstance(configuration, dict) else vars(configuration)
    from config import EXPERIMENT_COMPARISON_LABELS, EXPERIMENT_FIGURE_CANVAS
    return dict(dpi=int(values.get('FIGURE_DPI', 1200)),
                formats=tuple(values.get('FIGURE_FORMATS', ('png', 'pdf'))),
                style=values.get('FIGURE_STYLE', {}),
                network_style=values.get('NETWORK_PLOT_STYLE', {}),
                colormaps=values.get('FIELD_COLORMAPS', dict(value='viridis', absolute_error='Blues', signed_residual='RdBu_r')),
                colorbar=values.get('FIELD_COLORBAR', dict(fraction=.046, pad=.02, tick_count=5, width=.046, gap=.02)),
                calibration_colors=values.get('CALIBRATION_PLOT_COLORS',
                    dict(specimens='#56B4E9', mean='#377EB8', trend='#FF7F00', fit='#377EB8')),
                dimensions=values.get('DIMENSION_COLORS', dict(bar1d='#56B4E9', plane2d='#284B63')),
                comparison_styles=values.get('EXPERIMENT_COMPARISON_STYLES', {}),
                comparison_labels=values.get('EXPERIMENT_COMPARISON_LABELS', EXPERIMENT_COMPARISON_LABELS),
                experiment_canvas={**EXPERIMENT_FIGURE_CANVAS, **values.get('EXPERIMENT_FIGURE_CANVAS', {})},
                colors=values.get('METHOD_COLORS', {'A': '#284B63', 'reference': '#777777'}),
                network_comparison_styles=values.get('NETWORK_COMPARISON_STYLES', {}))


@contextmanager
def publication_style(configuration=None, *, network=False):
    """Consistent typography, ticks, and legend styling without global side effects."""
    options = figure_options(configuration)
    settings = {'font.family': 'serif',
                'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
                'mathtext.fontset': 'custom', 'mathtext.rm': 'serif',
                'mathtext.it': 'serif:italic', 'mathtext.bf': 'serif:bold',
                'mathtext.cal': 'cmsy10', 'mathtext.fallback': 'stix',
                'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 11,
                'axes.linewidth': .8, 'axes.grid': False,
                'xtick.direction': 'in', 'ytick.direction': 'in',
                'xtick.top': False, 'ytick.right': False,
                'xtick.labelsize': 9, 'ytick.labelsize': 9,
                'xtick.major.size': 3, 'ytick.major.size': 3,
                'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
                'lines.linewidth': 1.5, 'lines.markersize': 4,
                'legend.fontsize': 8, 'legend.frameon': True,
                'legend.facecolor': 'white', 'legend.edgecolor': 'black',
                'legend.framealpha': 1., 'legend.fancybox': False,
                'pdf.fonttype': 42}
    settings.update(options['style'])
    if network:
        settings.update(options['network_style'])
    with plt.rc_context(settings):
        yield options


def _apply_axis_style(ax):
    ax.tick_params(direction='in', which='both', top=False, right=False,
                   labelsize=plt.rcParams['xtick.labelsize'])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(.8)


def _add_panel_labels(axes_flat, x=-.16, y=1.08, fontsize=15,
                      fontweight='normal', fontstyle='normal'):
    for idx,ax in enumerate(axes_flat):
        ax.text(x,y,f'({chr(97+idx)})',transform=ax.transAxes,fontsize=fontsize,
                fontweight=fontweight,fontstyle=fontstyle,va='bottom',ha='left')


def _figure_legend_with_frame(fig, handles, labels, **kwargs):
    if not handles or not labels:
        return None
    base=dict(frameon=True,facecolor='white',edgecolor='black',framealpha=1.,fancybox=False)
    base.update(kwargs)
    return fig.legend(handles,labels,**base)


def _top_shared_legend_kwargs(label_count, fontsize=11):
    return dict(loc='upper left',bbox_to_anchor=(.06,.995,.88,.001),mode='expand',
                ncol=max(2,min(6,int(label_count))),fontsize=fontsize,borderaxespad=.2)


def style_axis(axis, *, x_ticks=5, y_ticks=4):
    """Choose readable tick divisions for the actual physical range."""
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator
    axis.tick_params(direction='in', which='both', top=False, right=False)
    axis.grid(False)
    if axis.get_xscale() == 'linear':
        axis.xaxis.set_major_locator(MaxNLocator(nbins=x_ticks, steps=[1, 2, 2.5, 5, 10]))
        axis.xaxis.set_minor_locator(AutoMinorLocator(2))
    if axis.get_yscale() == 'linear':
        axis.yaxis.set_major_locator(MaxNLocator(nbins=y_ticks, steps=[1, 2, 2.5, 5, 10]))
        axis.yaxis.set_minor_locator(AutoMinorLocator(2))
    for spine in axis.spines.values():
        spine.set_linewidth(.8)


def field_colorbar(figure, artist, *, axis=None, color_axis=None, label='', configuration=None,
                   tick_count=None, pad=None, shrink=1., round_ticks=False, extend='neither'):
    """Right-hand colorbar with readable ticks and consistent typography."""
    from matplotlib.ticker import MaxNLocator, FixedLocator, FormatStrFormatter, StrMethodFormatter
    options = figure_options(configuration)['colorbar']
    if color_axis is None:
        bar = figure.colorbar(artist, ax=axis, fraction=options['fraction'],
                              pad=options['pad'] if pad is None else pad, shrink=shrink,
                              extend=extend)
    else:
        bar = figure.colorbar(artist, cax=color_axis, extend=extend)
    bar.set_label(label, fontsize=10, labelpad=3)
    if tick_count is not None and not round_ticks:
        bar.locator = FixedLocator(np.linspace(artist.norm.vmin, artist.norm.vmax, tick_count+1))
    else:
        bar.locator = MaxNLocator(
            nbins=options['tick_count'] if tick_count is None else tick_count,
            min_n_ticks=2, integer=round_ticks,
            steps=[1, 2, 2.5, 5, 10] if round_ticks else [1, 2, 5, 10])
    if label == 'MPa' or label.endswith('(MPa)'):
        bar.formatter = StrMethodFormatter('{x:,g}' if round_ticks else '{x:,.2f}')
    else:
        bar.formatter = FormatStrFormatter('%g' if round_ticks else '%.2f')
    bar.update_ticks()
    bar.ax.tick_params(which='both', direction='in', labelsize=9, length=3, width=.8, pad=3)
    bar.outline.set_linewidth(.8)
    return bar


def save_figure(figure, stem, configuration=None, *, fixed_canvas=False):
    """Export raster and vector files from the same final figure state."""
    options = figure_options(configuration)
    stem = Path(stem)
    if not stem.name.isascii():
        raise ValueError('Figure filenames must use English ASCII names')
    if options['dpi'] <= 0 or not options['formats']:
        raise ValueError('FIGURE_DPI must be positive and FIGURE_FORMATS nonempty')
    stem.parent.mkdir(parents=True, exist_ok=True)
    for extension in options['formats']:
        if extension not in {'png', 'pdf'}:
            raise ValueError(f'Unsupported publication figure format: {extension}')
        if fixed_canvas:
            from matplotlib.transforms import Bbox
            bounds = Bbox.from_bounds(0., 0., *figure.get_size_inches())
        else:
            bounds = 'tight'
        figure.savefig(stem.parent/f'{stem.name}.{extension}', dpi=options['dpi'], bbox_inches=bounds)


def render_pdf_png(pdf, png, dpi):
    from math import ceil

    import pypdfium2

    document = pypdfium2.PdfDocument(str(pdf))
    page = document[0]
    scale = dpi/72
    size = tuple(ceil(round(points*scale, 9)) for points in page.get_size())
    bitmap = page.render(scale=scale, rev_byteorder=True)
    try:
        image = bitmap.to_pil()
        if image.size != size:
            image = image.crop((0, 0, *size))
        image.save(png, dpi=(dpi, dpi))
    finally:
        bitmap.close()
        page.close()
        document.close()


def compose_experimental_inputs(specimen, calibration, forward, stem):
    """Assemble the three publication panels and render both formats from the PDF."""
    from io import BytesIO

    from pypdf import PdfReader, PdfWriter, Transformation

    readers = [PdfReader(path) for path in (specimen, calibration, forward)]
    panels = []
    for reader in readers:
        if len(reader.pages) != 1:
            raise ValueError('Each experimental input panel must be a one-page PDF')
        panels.append(reader.pages[0])
    options = figure_options()
    sizes = options['experiment_canvas']
    width, height = sizes['inputs_pt']
    margin, gap, label_height = 8., 14., 18.
    usable_width = width-2*margin
    lower_width = usable_width-gap
    calibration_width = sizes['inputs_calibration_width_fraction']*lower_width
    top_height = sizes['inputs_specimen_height_pt']
    bottom_height = height-2*margin-2*label_height-gap-top_height
    cells = (
        (margin+12., margin+bottom_height+label_height+gap, usable_width-24., top_height),
        (margin, margin, calibration_width, bottom_height),
        (margin+calibration_width+gap, margin, lower_width-calibration_width, bottom_height+label_height),
    )
    placements = []
    for page, (left, bottom, cell_width, cell_height) in zip(panels, cells, strict=True):
        source_width = float(page.cropbox.width)
        source_height = float(page.cropbox.height)
        scale = min(cell_width/source_width, cell_height/source_height)
        x = left+(cell_width-scale*source_width)/2
        y = bottom+(cell_height-scale*source_height)/2
        placements.append((scale, x, y))

    with publication_style():
        fig = plt.figure(figsize=(width/72, height/72))
        left_label_x = margin+3.
        lower_label_y = margin+bottom_height+label_height
        labels = (('(a)', left_label_x, height-margin-18.), ('(b)', left_label_x, lower_label_y),
                  ('(c)', cells[2][0], lower_label_y))
        for label, x, y in labels:
            fig.text(x/width, y/height, label, va='top', weight='normal', fontsize=13)
        label_overlay = BytesIO()
        dpi = options['dpi']
        fig.savefig(label_overlay, format='pdf', dpi=dpi, transparent=True)
        plt.close(fig)

    label_overlay.seek(0)
    writer = PdfWriter()
    combined = writer.add_blank_page(width=width, height=height)
    for panel, (scale, x, y) in zip(panels, placements, strict=True):
        transform = (Transformation()
                     .translate(-float(panel.cropbox.left), -float(panel.cropbox.bottom))
                     .scale(scale).translate(x, y))
        combined.merge_transformed_page(panel, transform)
    combined.merge_page(PdfReader(label_overlay).pages[0])
    stem = Path(stem)
    pdf = stem.with_suffix('.pdf')
    writer.write(pdf)
    render_pdf_png(pdf, stem.with_suffix('.png'), dpi)


def save_run(output, config, summary, arrays=None, *, allow_empty=False):
    """Write into a new case directory; never overwrite an established run."""
    output = Path(output)
    if allow_empty and output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty run directory: {output}')
    output.mkdir(parents=True, exist_ok=allow_empty)
    root = Path(__file__).resolve().parents[1]
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root,
                                           text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=root,
                                             text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    metadata = dict(summary)
    metadata['dataset_id'] = getattr(config, 'DATASET_ID', getattr(config, 'CASE_ID', None))
    metadata['run_id'] = getattr(config, 'RUN_ID', None)
    from .run_layout import configuration_hash
    metadata['configuration_sha256'] = configuration_hash(config)
    catalog = getattr(config, 'DATA_CATALOG', None)
    metadata['data_catalog_sha256'] = file_sha256(catalog) if catalog and Path(catalog).is_file() else None
    metadata['acquisition_records'] = {str(p): file_sha256(p) for key in ('FORCE_FILE', 'TIMING_FILE')
                                       if (p := getattr(config, key, None)) and Path(p).is_file()}
    metadata['configuration'] = {k: v for k, v in vars(config).items() if k.isupper()}
    metadata['environment'] = {**summary.get('environment',{}), 'python': sys.version, 'executable': sys.executable,
                               'numpy': np.__version__, 'scipy': scipy.__version__,
                               'platform': platform.platform(), 'git_revision': revision,
                               'git_dirty': dirty, 'command': sys.argv}
    sources = active_source_files(root)
    metadata['source_sha256'] = {str(p.relative_to(root)): file_sha256(p) for p in sources}
    config_file = getattr(config, '__file__', None)
    if config_file is not None:
        (output / 'configuration_snapshot.py').write_bytes(Path(config_file).read_bytes())
    (output / 'run_metadata.json').write_text(
        json.dumps(json_value(metadata), ensure_ascii=False, indent=2, allow_nan=False),
        encoding='utf-8',
    )
    if arrays:
        np.savez_compressed(output / 'fields.npz', **arrays)
    return metadata


def plot_l_curve(output, selection, regularization_mode='gradient'):
    """Replot saved scan norms and signed log-log curvature; never solve again."""
    output = Path(output)
    data = pd.DataFrame(selection).sort_values('gamma')
    valid = (data.converged.astype(bool) & np.isfinite(data.residual_norm) &
             (data.residual_norm > 0) & np.isfinite(data.regularization_norm) &
             (data.regularization_norm > 0))
    valid &= data.get('regularization_resolved', True)
    selected = data.get('selected', pd.Series(False, index=data.index)).astype(bool)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(data.residual_norm.where(valid), data.regularization_norm.where(valid),
              'o-', color='#1764a0', markersize=4, label='Converged scan')
    failed = ~data.converged.astype(bool) & (data.residual_norm > 0) & (data.regularization_norm > 0)
    if failed.any():
        ax.loglog(data.residual_norm[failed], data.regularization_norm[failed],
                  'x', color='gray', label='Unconverged (excluded)')
    if selected.any():
        row = data[selected].iloc[0]
        ax.loglog(row.residual_norm, row.regularization_norm, '*', color='#c0392b',
                  markersize=13, label=f'Selected gamma={row.gamma:.3g}')
    regularization_label = r'H1 gradient norm $\eta$ (MPa)'
    ax.set(xlabel=r'Area-weighted residual norm $\rho$ (mm$^2$)',
           ylabel=regularization_label,
           title='L-curve' if selected.any() else 'L-curve: selection unresolved')
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.canvas.draw()
    labelled = [ax.transData.transform((row.residual_norm, row.regularization_norm))
                for row in data[selected].itertuples()]
    for index in np.unique(np.linspace(0, len(data)-1, min(6, len(data)), dtype=int)):
        row = data.iloc[index]
        point = ax.transData.transform((row.residual_norm, row.regularization_norm)) if valid.iloc[index] else None
        if point is not None and all(np.linalg.norm(point-previous) > 50 for previous in labelled):
            ax.annotate(f'{row.gamma:.1e}', (row.residual_norm, row.regularization_norm),
                        xytext=(4, 5), textcoords='offset points', fontsize=8)
            labelled.append(point)
    save_figure(fig, output/'l_curve')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    curvature = data.get('curvature', pd.Series(np.nan, index=data.index))
    ax.semilogx(data.gamma, curvature, 'o-', color='#1764a0', markersize=4)
    ax.axhline(0, color='gray', linewidth=.7)
    if selected.any():
        row = data[selected].iloc[0]
        ax.plot(row.gamma, row.curvature, '*', color='#c0392b', markersize=13)
    ax.set(xlabel=r'Regularization parameter $\gamma$', ylabel='Signed log-log curvature',
           title='Discrete L-curve curvature')
    fig.tight_layout()
    save_figure(fig, output/'l_curve_curvature')
    plt.close(fig)


def modulus_width_profile(mesh, reconstructed):
    """Exact width integrals of the Q1 field on a rectangular Q4 grid."""
    x, y = mesh.plot_x[0], mesh.plot_y[:, 0]
    if (not np.allclose(mesh.plot_x, x[None, :]) or not np.allclose(mesh.plot_y, y[:, None])
            or np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0)):
        raise ValueError('Publication width integration requires an axis-aligned rectangular mesh')
    field = np.asarray(reconstructed).reshape(mesh.nods_y, mesh.nods_x)
    mean = np.trapezoid(field, y, axis=0)/(y[-1]-y[0])
    deviation = field-mean[None, :]
    variance = np.sum(np.diff(y)[:, None]*(deviation[:-1]**2+deviation[:-1]*deviation[1:]+deviation[1:]**2)/3, axis=0)/(y[-1]-y[0])
    return pd.DataFrame(dict(x_mm=x, inverse_width_mean_E_MPa=mean,
        inverse_transverse_sd_MPa=np.sqrt(np.maximum(variance, 0.)),
        inverse_width_min_E_MPa=field.min(axis=0), inverse_width_max_E_MPa=field.max(axis=0)))


def interval_modulus_mean(x, values, left, right):
    """Integrate a piecewise-linear profile exactly over a physical interval."""
    x, values = np.asarray(x, float), np.asarray(values, float)
    if right <= left or left < x[0]-1e-10 or right > x[-1]+1e-10:
        raise ValueError('Material interval must lie within the saved modulus domain')
    positions = np.r_[left, x[(x > left) & (x < right)], right]
    return float(np.trapezoid(np.interp(positions, x, values), positions)/(right-left))


def save_x_profile(output, mesh, reconstructed, reference, *, plots=True, reference_curves=None):
    """Save width statistics; comparison graphics show means without SD bands."""
    table = modulus_width_profile(mesh, reconstructed)
    if reference is not None:
        table['reference_E_MPa'] = reference(table.x_mm.to_numpy(), np.zeros(len(table)))
    table.to_csv(Path(output)/'x_profile.csv', index=False, encoding='utf-8-sig')
    if plots:
        with publication_style() as options:
            fig, ax = plt.subplots(figsize=(5., 3.), layout='constrained')
            labels = options['comparison_labels']
            styles = options['comparison_styles']
            if reference is not None:
                dense = np.linspace(0., mesh.geo_l, 1401)
                ax.plot(dense, reference(dense, np.zeros_like(dense)), drawstyle='steps-post',
                        label=labels['calibration'], **styles['calibration'])
            if reference_curves is not None and 'calibration_trend_E_MPa' in reference_curves:
                ax.plot(reference_curves['x_mm'], reference_curves['calibration_trend_E_MPa'],
                        label=labels['continuous'], **styles['continuous'])
            ax.plot(table.x_mm, table.inverse_width_mean_E_MPa, color=options['dimensions']['plane2d'],
                    label=labels['plane2d_inversion'], **styles['plane2d'])
            ax.set(xlabel='x (mm)', ylabel='E (MPa)', xlim=(0., mesh.geo_l))
            ax.legend(); style_axis(ax)
            save_figure(fig, Path(output)/'x_profile'); plt.close(fig)
    return table


def regional_reference_differences(regional, curves):
    """Compare common interval means with each reference's own positive mean."""
    result = regional.copy()
    if 'calibration_trend_E_MPa' not in curves:
        return result
    means = np.array([interval_modulus_mean(curves.x_mm, curves.calibration_trend_E_MPa,
        row.x_left_mm, row.x_right_mm) for row in result.itertuples()])
    if np.any(~np.isfinite(means)) or np.any(means <= 0):
        raise ValueError('Gradient-reference interval means must be finite and positive')
    result['gradient_reference_mean_E_MPa'] = means
    for method in ('bar1d', 'plane2d'):
        result[method+'_absolute_gradient_reference_difference_percent'] = (
            100*np.abs(result[method+'_mean_E_MPa'].to_numpy()/means-1))
    return result


def _plot_dimension_comparison(stem, bar_x, bar_E, material_x, material_E,
                               regions, curves, profile, regional, *, affine_tolerance_mm=1e-5):
    """Render the shared 2x2 comparison without changing its numerical inputs."""
    from matplotlib.ticker import StrMethodFormatter

    options = figure_options()
    colors, styles, labels = (options[key] for key in
                              ('dimensions', 'comparison_styles', 'comparison_labels'))
    first = dict(color=colors['bar1d'], **styles['bar1d'])
    second = dict(color=colors['plane2d'], **styles['plane2d'])
    edges = np.r_[regions.x_left_mm.iloc[0], regions.x_right_mm.to_numpy()]
    regional = regional_reference_differences(regional, curves)
    with publication_style():
        fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.3))
        fig.subplots_adjust(left=.09, right=.98, bottom=.11, top=.94, wspace=.35, hspace=.38)
        a, b, c, d = axes.flat
        a.plot(bar_x, bar_E, **first, label=labels['bar1d_inversion'])
        a.plot(material_x, material_E, **second, label=labels['plane2d_inversion'])
        a.stairs(regions.calibration_mean_E_MPa, edges, baseline=None,
                 **styles['calibration'], label=labels['calibration'])
        has_trend = 'calibration_trend_E_MPa' in curves
        if has_trend:
            a.plot(curves.x_mm, curves.calibration_trend_E_MPa,
                   **styles['continuous'], label=labels['continuous'])
        a.set(ylabel='Modulus (MPa)', xlabel=r'$x$ (mm)', xlim=(bar_x[0], bar_x[-1]))
        a.yaxis.set_major_formatter(StrMethodFormatter('{x:,g}'))
        use_infill_axis = has_trend and regional.infill_percent.is_unique
        order = regional.sort_values('infill_percent' if use_infill_axis else 'x_left_mm')
        positions = order.infill_percent if use_infill_axis else (order.x_left_mm + order.x_right_mm) / 2
        regional_handles, regional_labels = [], []
        references = [('calibration', '_absolute_reference_difference_percent')]
        if has_trend:
            references.append(('continuous', '_absolute_gradient_reference_difference_percent'))
        for reference, suffix in references:
            for method, method_style in (('bar1d', first), ('plane2d', second)):
                regional_style = dict(method_style,
                    ls=styles['reference_linestyles'][reference],
                    linewidth=styles['reference_linewidths'][reference],
                    zorder=method_style['zorder']+(1 if reference == 'calibration' else 0))
                line, = b.plot(positions, order[method+suffix], **regional_style)
                regional_handles.append(line)
                method_name = labels[method+'_inversion'].removesuffix(' Inversion')
                reference_name = labels[reference].removesuffix(' Reference')
                regional_labels.append(method_name+' vs '+reference_name if has_trend else labels[method+'_inversion'])
        b.set(xlabel='Infill (%)' if use_infill_axis else r'$x$ (mm)',
              ylabel='Relative difference (%)', ylim=(0, None))
        if not use_infill_axis:
            b.set_xlim(bar_x[0], bar_x[-1])
        b.set_ylim(top=1.38*b.get_ylim()[1])
        x, measured = profile.x_mm.to_numpy(), profile.u_DIC_mm.to_numpy()
        spacing = np.diff(x)
        if len(spacing) and np.any(spacing <= 0):
            raise ValueError('Saved centerline coordinates must be strictly increasing')
        gaps = (np.flatnonzero(~np.isclose(spacing, spacing.min(), rtol=1e-6,
                                          atol=4 * affine_tolerance_mm)) + 1 if len(spacing) else [])
        c.plot(np.insert(x, gaps, np.nan), np.insert(measured, gaps, np.nan),
               **styles['dic'], markevery=max(1, len(profile)//32), label=labels['dic'])
        c.plot(x, profile.u_inverse_mm, **first, label=labels['bar1d_inversion'])
        c.plot(x, profile.u_plane2d_mm, **second, label=labels['plane2d_inversion'])
        c.set(xlabel=r'$x$ (mm)', ylabel=r'$u_x$ (mm)', xlim=(bar_x[0], bar_x[-1]))
        d.plot(x, profile.relative_error_percent, **first, label=labels['bar1d_inversion'])
        d.plot(x, profile.plane2d_relative_error_percent, **second, label=labels['plane2d_inversion'])
        d.set(xlabel=r'$x$ (mm)', ylabel='Relative error (%)',
              xlim=(bar_x[0], bar_x[-1]), ylim=(0, None))
        for index, ax in enumerate(axes.flat):
            style_axis(ax)
            ax.text(-.16, 1.015, f'({chr(97+index)})', transform=ax.transAxes, fontsize=10)
            if index == 1:
                ax.legend(regional_handles, regional_labels,
                    loc='upper left', bbox_to_anchor=styles['regional_legend_anchor'], fontsize=7.2,
                    ncol=styles['regional_legend_columns'],
                    handlelength=styles['regional_legend_handlelength'],
                    labelspacing=.3, borderpad=.35)
            else:
                ax.legend(loc='upper right' if index == 0 else 'best', fontsize=7.2,
                          handlelength=2.2, labelspacing=.3, borderpad=.35)
        save_figure(fig, stem)
        plt.close(fig)


def replot_experimental_curves(comparison, output):
    """Plot frozen curves only, without FE imports, assembly or state solves."""
    comparison, output = Path(comparison).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Choose a new curve output directory; existing results are preserved')
    record = json.loads((comparison/'run_metadata.json').read_text(encoding='utf-8'))
    if record['workflow'] != 'dic_case_comparison':
        raise ValueError('Expected a saved DIC comparison directory')
    bar = Path(record['bar1d_directory'])
    bar_record = json.loads((bar/'run_metadata.json').read_text(encoding='utf-8'))
    mode = bar_record.get('observation_sampling', {}).get('mode', 'fullpoint')
    if mode not in ('fullpoint', 'centerline'):
        raise ValueError('Unknown frozen observation protocol')
    profile_name = 'modulus_width_profile.csv' if mode == 'fullpoint' else 'modulus_centerline_profile.csv'
    paths = [comparison/name for name in ('run_metadata.json', 'publication_plot_metadata.json',
        'common_axial_profiles.csv', 'regional_dimension_comparison.csv',
        'calibration_overlay_curves.csv', 'dimension_comparison_metrics.csv', profile_name)]
    paths += [bar/'run_metadata.json', bar/'solution/fields.npz']
    previous = json.loads((comparison/'publication_plot_metadata.json').read_text(encoding='utf-8'))
    if previous['observation_sampling']['mode'] != mode:
        raise ValueError('Saved comparison and bar observation protocols differ')
    for path in (bar/'run_metadata.json', bar/'solution/fields.npz'):
        if previous['source_sha256'].get(str(path)) != file_sha256(path):
            raise ValueError(f'Bar result is not the source of this comparison: {path}')
    for path, digest in previous['source_sha256'].items():
        if file_sha256(Path(path)) != digest:
            raise ValueError(f'Frozen comparison source changed: {path}')
    sources = {str(path): file_sha256(path) for path in paths}
    profiles = pd.read_csv(comparison/'common_axial_profiles.csv')
    regional = pd.read_csv(comparison/'regional_dimension_comparison.csv')
    curves = pd.read_csv(comparison/'calibration_overlay_curves.csv')
    regional = regional_reference_differences(regional, curves)
    material = pd.read_csv(comparison/profile_name)
    values = material['inverse_width_mean_E_MPa' if mode == 'fullpoint' else 'inverse_centerline_E_MPa']
    with np.load(bar/'solution/fields.npz') as saved:
        bar_x, bar_E = saved['x_nodes'].copy(), saved['E_inverse'].copy()
    output.mkdir(parents=True)
    regional.to_csv(output/'regional_reference_comparison.csv', index=False)
    figures = []
    for name, profile in profiles.groupby('case', sort=False):
        suffix = '' if profiles['case'].nunique() == 1 else '_'+name
        stem = f'bar1d_plane2d_{mode}_comparison'+suffix
        _plot_dimension_comparison(output/stem, bar_x, bar_E, material.x_mm, values,
                                   regional, curves, profile, regional,
                                   affine_tolerance_mm=previous.get('dic_affine_tolerances_mm', {}).get(name, 1e-5))
        figures.append(stem)
    unchanged = all(file_sha256(Path(path)) == digest for path, digest in sources.items())
    if not unchanged:
        raise RuntimeError('Frozen comparison sources changed during plotting')
    options = figure_options()
    audit = dict(workflow='dic_comparison_curve_replot', source_directory=str(comparison),
        observation_sampling=mode, source_sha256=sources, numerical_sources_unchanged=unchanged,
        inverse_recomputed=False, displacement_recomputed=False,
        derived_reference_metrics_computed=True, figures=figures, plotting_options=options,
        reference_comparison=dict(table='regional_reference_comparison.csv',
            calibration='Saved absolute interval-mean differences from independent calibration.',
            gradient='100*abs(E_model_interval_mean/E_gradient_interval_mean-1).',
            integration='Exact integration of the saved piecewise-linear continuous reference over the same manufacturing intervals.',
            y_axis='Single shared percentage axis; red/blue identify methods, thick solid/thin dash-dot lines identify calibration/gradient references. Single-column four-entry legend uses compact method-reference labels; curves have no point markers.',
            reference_differences_are_not_truth_errors=True),
        command=sys.argv, environment=dict(python=sys.version, matplotlib=plt.matplotlib.__version__),
        source_code_sha256={str(path): file_sha256(path) for path in
            (Path(__file__).resolve(), Path(__file__).resolve().parents[1]/'config.py')})
    (output/'publication_plot_metadata.json').write_text(
        json.dumps(json_value(audit), ensure_ascii=False, indent=2), encoding='utf-8')
    return audit


def plot_modulus_range(directory, configuration):
    """Plot the BIL, EXP, and GRF modulus-range comparison figure."""
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    directory = Path(directory).resolve()
    metadata = json.loads((directory / 'evaluation.json').read_text(encoding='utf-8'))
    path = directory / 'fields.npz'
    if metadata['status'] != 'completed' or file_sha256(path) != metadata['files']['fields.npz']:
        raise ValueError('Require a complete and unmodified modulus-range field archive')
    case_forces = {name: float(force) for name, _, _, force in metadata['settings']['cases']}
    forces = [case_forces[name] for name in metadata['figure_cases']]
    with np.load(path, allow_pickle=False) as data:
        case_names = data['case'].tolist()
        indices = [case_names.index(name) for name in metadata['figure_cases']]
        families = data['family'][indices].tolist()
        if families != ['BIL', 'EXP', 'GRF']:
            raise ValueError('The figure requires BIL, EXP and GRF in that order')
        fields = np.stack([data[key][indices] for key in ('reference_MPa', 'uniform_MPa', 'prediction_MPa')])
        extent = (data['x_mm'][0], data['x_mm'][-1], data['y_mm'][0], data['y_mm'][-1])

    with publication_style(configuration) as options:
        fig, axes = plt.subplots(3, 3, figsize=(9.8, 3.25), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.152, right=0.985, bottom=0.30, top=0.84, wspace=0.09, hspace=0.26)
        colorbars = []
        for col, family in enumerate(families):
            column_fields = fields[:, col]
            cmap = options['colormaps']['value']
            low, high = float(column_fields[0].min()), float(column_fields[0].max())
            for row in range(3):
                ax = axes[row, col]
                image = ax.imshow(
                    column_fields[row], origin='lower', extent=extent, aspect='equal',
                    interpolation='nearest', cmap=cmap, vmin=low, vmax=high)
                style_axis(ax, x_ticks=4, y_ticks=3)
                if row == 0:
                    equivalent = column_fields[1, 0, 0]
                    conditions = rf'$E_{{\mathrm{{eq}}}}$ = {equivalent:,.0f} MPa, $F$ = {forces[col]:,.0f} N'
                    ax.set_title(f'{family.upper()} ({conditions})', fontsize=10, pad=6)
                    dx = -34.0 if col == 0 else -4.0
                    ax.annotate(
                        f'({chr(97 + col)})', xy=(0.0, 1.0), xycoords=ax.title.get_transform(),
                        xytext=(dx, 0.0), textcoords='offset points',
                        fontsize=10.5, va='baseline', ha='left')
                if row == 2:
                    ax.set_xlabel(r'$x$ (mm)')
                if col == 0:
                    ax.set_ylabel(r'$y$ (mm)')
            colorbars.append(image)
        for ax, label in zip(axes[:, 0], ('True modulus', r'Uniform $E_{\mathrm{eq}}$', 'Equiv–Noisy')):
            ax.annotate(
                label, xy=(0.0, 0.5), xycoords='axes fraction',
                xytext=(-44.0, 0.0), textcoords='offset points',
                ha='right', va='center', fontsize=9.5)
        fig.canvas.draw()
        bar_gap, bar_height = 0.145, 0.042
        for col, image in enumerate(colorbars):
            bottom = axes[-1, col].get_position()
            cax = fig.add_axes([bottom.x0, bottom.y0 - bar_gap - bar_height, bottom.width, bar_height])
            bar = fig.colorbar(image, cax=cax, orientation='horizontal')
            bar.locator = MaxNLocator(nbins=4, min_n_ticks=3, integer=True, steps=[1, 2, 2.5, 4, 5, 10])
            bar.formatter = StrMethodFormatter('{x:,.0f}')
            bar.update_ticks()
            bar.set_label('Modulus (MPa)', fontsize=9.5, labelpad=3)
            bar.ax.tick_params(which='both', direction='in', labelsize=8.5, length=3.0, width=0.75, pad=3)
            bar.outline.set_linewidth(0.75)
        save_figure(fig, directory / 'figures' / 'modulus_range_comparison', configuration)
        plt.close(fig)


def plot_plane2d_reconstruction(stem, mesh, case, modulus, edges, calibrated_moduli, prediction,
                                grid_ids=None, *, affine_tolerance_mm=1e-5):
    """Plot a frozen 2D reconstruction, independent calibration and two-component DIC."""
    from fgm_asm.load_case import evaluate_observation
    from .dic_preprocessing import grid_fields_from_points, dic_relative_error_scale

    options = figure_options()
    labels = options['comparison_labels']
    obs = case.observation
    xy = np.column_stack((obs.x_meas, obs.y_meas))
    prediction = np.asarray(prediction).reshape(-1, 2)
    deformation = evaluate_observation(case, np.zeros(obs.H.shape[1]))['residual'].reshape(-1, 2)
    rigid = obs.u_measured.reshape(-1, 2)-deformation
    displayed = prediction-rigid
    scales = dic_relative_error_scale(case)
    absolute_error = 100*np.abs(prediction-obs.u_measured.reshape(-1, 2))/scales
    maps = dict(dic_ux=deformation[:, 0], dic_uy=deformation[:, 1],
        inverse_ux=displayed[:, 0], inverse_uy=displayed[:, 1],
        error_ux=absolute_error[:, 0], error_uy=absolute_error[:, 1])
    gx, gy, grids = grid_fields_from_points(xy, maps, grid_ids, allow_nan=True,
                                            affine_tolerance_mm=affine_tolerance_mm)
    with publication_style():
        fig, axes = plt.subplots(3, 3, figsize=options['experiment_canvas']['asm_in'], sharex=True, sharey=True)
        fig.subplots_adjust(left=.065, right=.89, bottom=.17, top=.88, wspace=.70, hspace=.95)
        low, high = min(calibrated_moduli.min(), np.min(modulus)), max(calibrated_moduli.max(), np.max(modulus))
        panels = []
        im = axes[0, 0].pcolormesh(edges, [mesh.plot_y.min(), mesh.plot_y.max()], calibrated_moduli[None, :], shading='flat', cmap=options['colormaps']['value'], vmin=low, vmax=high, rasterized=True)
        panels.append((axes[0, 0], im, labels['calibration'], 'MPa'))
        im = axes[0, 1].pcolormesh(mesh.plot_x, mesh.plot_y, np.asarray(modulus).reshape(mesh.nods_y, mesh.nods_x), shading='nearest', cmap=options['colormaps']['value'], vmin=low, vmax=high, rasterized=True)
        panels.append((axes[0, 1], im, labels['plane2d_inversion'], 'MPa'))
        layer = np.clip(np.searchsorted(edges, mesh.plot_x, side='right')-1, 0, len(calibrated_moduli)-1)
        calibrated = calibrated_moduli[layer]
        modulus_difference = 100*np.abs(np.asarray(modulus).reshape(mesh.nods_y, mesh.nods_x)-calibrated)/calibrated
        im = axes[0, 2].pcolormesh(mesh.plot_x, mesh.plot_y, modulus_difference,
            shading='nearest', cmap=options['colormaps']['absolute_error'], vmin=0.,
            vmax=max(float(np.max(modulus_difference)), np.finfo(float).eps), rasterized=True)
        panels.append((axes[0, 2], im, 'Relative Error', '%'))
        for row, component in enumerate(('ux', 'uy'), start=1):
            limits = (min(np.nanmin(grids['dic_'+component]), np.nanmin(grids['inverse_'+component])), max(np.nanmax(grids['dic_'+component]), np.nanmax(grids['inverse_'+component])))
            for column, key, title in ((0, 'dic_', labels['dic']), (1, 'inverse_', labels['plane2d_prediction']), (2, 'error_', 'Relative Error')):
                error = column == 2
                vmin, vmax = (0., max(float(np.nanmax(grids[key+component])), np.finfo(float).eps)) if error else limits
                im = axes[row, column].pcolormesh(gx, gy, np.ma.masked_invalid(grids[key+component]), shading='nearest', cmap=options['colormaps']['absolute_error' if error else 'value'], vmin=vmin, vmax=vmax, rasterized=True)
                panel_title = title if error else title+': $u_'+component[-1]+'$'
                panels.append((axes[row, column], im, panel_title, '%' if error else 'mm'))
        for ax, artist, title, unit in panels:
            ax.set(xlim=(mesh.plot_x.min(), mesh.plot_x.max()), ylim=(mesh.plot_y.min(), mesh.plot_y.max()), aspect='equal')
            index = list(axes.flat).index(ax)
            if index % 3 == 0: ax.set_ylabel('y (mm)')
            ax.set_title(f'({chr(97+index)}) '+title, fontsize=10, pad=5)
            style_axis(ax, y_ticks=2)
            ax.tick_params(labelbottom=index >= 6, labelleft=index % 3 == 0)
            if index >= 6: ax.set_xlabel('x (mm)')
            cb = options['colorbar']; color_axis = ax.inset_axes([1.+cb['gap'], 0., cb['width'], 1.])
            field_colorbar(fig, artist, color_axis=color_axis, label=unit, tick_count=2)
        save_figure(fig, stem, fixed_canvas=True); plt.close(fig)
    return [float(modulus_difference.min()), float(modulus_difference.max())]


def plot_experimental_publication(output, mesh, cases, modulus, reference, bar1d, predictions, grid_ids=None,
                                  source_files=(), *, nodal_displacements, dic_affine_tolerances=None):
    """Matched frozen protocols: centerline curves plus declared full-point metrics."""
    from fgm_asm.bar1d import Bar1D, make_bar_case, remove_axial_rigid, forward_bar
    from .dic_preprocessing import sample_centerline, relative_displacement_errors
    from fgm_asm.observation import build_observation_operator
    output, bar1d = Path(output), Path(bar1d)
    sources = {str(Path(p).resolve()): file_sha256(p) for p in source_files}
    for p in (bar1d/'run_metadata.json', bar1d/'fields.npz', bar1d/'solution/fields.npz', bar1d/'comparison.csv'):
        sources[str(p.resolve())] = file_sha256(p)
    meta = json.loads((bar1d/'run_metadata.json').read_text(encoding='utf-8'))
    if meta['status'] != 'computed' or meta['selected_gamma'] is None:
        raise ValueError('The comparison requires a saved L-curve-selected bar solution')
    mode = meta.get('observation_sampling', {}).get('mode', 'fullpoint')
    if mode not in ('fullpoint', 'centerline'):
        raise ValueError('Unknown frozen bar observation protocol')
    with np.load(bar1d/'solution/fields.npz') as saved:
        bar_x, bar_E = saved['x_nodes'].copy(), saved['E_inverse'].copy()
    with np.load(bar1d/'fields.npz') as saved:
        bar_inputs = {case.name: {key: saved[f'{case.name}_{key}'].copy() for key in ('xy', 'observed', 'weights')} for case in cases}
    line_xy, line_values, line_audit = sample_centerline(mesh.coord, dict(E_MPa=np.asarray(modulus)), y_mm=mesh.geo_h/2)
    line = pd.DataFrame(dict(x_mm=line_xy[:, 0], y_mm=line_xy[:, 1], inverse_centerline_E_MPa=line_values['E_MPa']))
    width = modulus_width_profile(mesh, modulus)
    material_profile = width.inverse_width_mean_E_MPa if mode == 'fullpoint' else line.inverse_centerline_E_MPa
    (width if mode == 'fullpoint' else line).to_csv(output/f'modulus_{"width" if mode == "fullpoint" else "centerline"}_profile.csv', index=False)
    regions, curves = reference['regions'], reference['curves']
    curves.to_csv(output/'calibration_overlay_curves.csv', index=False)
    regional = []
    for region in regions.itertuples():
        first = interval_modulus_mean(bar_x, bar_E, region.x_left_mm, region.x_right_mm)
        second = interval_modulus_mean(line.x_mm, material_profile, region.x_left_mm, region.x_right_mm)
        regional.append(dict(infill_percent=region.infill_percent, x_left_mm=region.x_left_mm, x_right_mm=region.x_right_mm,
            calibration_mean_E_MPa=region.calibration_E_MPa, bar1d_mean_E_MPa=first, plane2d_mean_E_MPa=second,
            modulus_summary_sampling='area_mean' if mode == 'fullpoint' else 'centerline_interval_mean',
            bar1d_absolute_reference_difference_percent=100*abs(first/region.calibration_E_MPa-1),
            plane2d_absolute_reference_difference_percent=100*abs(second/region.calibration_E_MPa-1)))
    regional = pd.DataFrame(regional)
    regional = regional_reference_differences(regional, curves)
    regional.to_csv(output/'regional_dimension_comparison.csv', index=False)
    profiles, fullpoint_tables, metrics, figure_names = [], [], [], []
    options = figure_options(); labels = options['comparison_labels']
    edges = np.r_[regions.x_left_mm.iloc[0], regions.x_right_mm.to_numpy()]
    bar_model = Bar1D(bar_x, meta['section_area_mm2'], meta['regularization_width_mm'])
    dic_affine_tolerances = dic_affine_tolerances or {}
    for case in cases:
        obs = case.observation
        xy = np.column_stack((obs.x_meas, obs.y_meas))
        weights = obs.weight_vector[0::2]
        make = lambda coordinates, measured, weight: make_bar_case(bar_model, case.name,
            case.metadata['measured_force_N'], coordinates, measured, weight,
            remove_rotation=meta['configuration'].get('BAR1D_REMOVE_ROTATION', True))
        full_case = make(xy, obs.u_measured[0::2], weights)
        tolerance = dic_affine_tolerances.get(case.name, 1e-5)
        center_xy, center_values, _ = sample_centerline(xy, dict(measured=full_case.measured, weight=weights),
            (grid_ids or {}).get(case.name), y_mm=mesh.geo_h/2, affine_tolerance_mm=tolerance)
        center_case = make(center_xy, center_values['measured'], center_values['weight'])
        native_bar_case = full_case if mode == 'fullpoint' else center_case
        for key, expected in (('xy', native_bar_case.xy), ('observed', native_bar_case.measured), ('weights', native_bar_case.weights)):
            np.testing.assert_allclose(bar_inputs[case.name][key], expected, rtol=0, atol=1e-12)
        u_nodes = forward_bar(bar_model, bar_E, native_bar_case.force_N)
        prediction = np.asarray(predictions[case.name]).reshape(-1, 2)
        center_operator = build_observation_operator(mesh, center_xy[:, 0], center_xy[:, 1])
        center_prediction = np.asarray(center_operator @ nodal_displacements[case.name]).reshape(-1, 2)
        def projected_values(axial, bar_prediction, plane_prediction):
            measured, _ = remove_axial_rigid(axial, axial.measured)
            first, _ = remove_axial_rigid(axial, bar_prediction)
            second, _ = remove_axial_rigid(axial, plane_prediction)
            scale = float(np.sqrt(np.average(measured**2, weights=axial.weights)))
            if scale <= 64*np.finfo(float).eps:
                raise ValueError('DIC deformation cannot define a relative axial error')
            errors = [100*float(np.sqrt(np.average((value-measured)**2, weights=axial.weights)))/scale for value in (first, second)]
            return measured, first, second, scale, errors
        measured, first, second, scale, center_errors = projected_values(center_case, center_case.H @ u_nodes, center_prediction[:, 0])
        full_measured, full_first, full_second, full_scale, full_errors = projected_values(full_case, full_case.H @ u_nodes, prediction[:, 0])
        profile = pd.DataFrame(dict(case=case.name, x_mm=center_xy[:, 0], y_mm=center_xy[:, 1],
            area_weight=center_case.weights, u_DIC_mm=measured, u_inverse_mm=first, u_plane2d_mm=second,
            residual_mm=first-measured, plane2d_residual_mm=second-measured,
            relative_error_percent=100*np.abs(first-measured)/scale,
            plane2d_relative_error_percent=100*np.abs(second-measured)/scale))
        profiles.append(profile)
        fullpoint_tables.append(pd.DataFrame(dict(case=case.name, x_mm=xy[:, 0], y_mm=xy[:, 1], area_weight=weights,
            u_DIC_mm=full_measured, u_bar1d_mm=full_first, u_plane2d_mm=full_second,
            bar1d_residual_mm=full_first-full_measured, plane2d_residual_mm=full_second-full_measured)))
        chosen_errors, chosen_scale = (full_errors, full_scale) if mode == 'fullpoint' else (center_errors, scale)
        native = relative_displacement_errors(case, prediction)
        metrics.append(dict(case=case.name, role='fit' if case.name in [record['name'] for record in meta['cases'] if record['role'] == 'fit'] else 'prediction',
            observation_sampling=mode, common_axial_sampling=mode, displacement_curve_sampling='centerline',
            modulus_summary_sampling='area_mean' if mode == 'fullpoint' else 'centerline_interval_mean',
            bar1d_common_axial_error_percent=chosen_errors[0], plane2d_common_axial_error_percent=chosen_errors[1],
            bar1d_fullpoint_axial_error_percent=full_errors[0], plane2d_fullpoint_axial_error_percent=full_errors[1],
            bar1d_centerline_axial_error_percent=center_errors[0], plane2d_centerline_axial_error_percent=center_errors[1],
            plane2d_native_axial_error_percent=native['axial_relative_error_percent'],
            plane2d_native_transverse_error_percent=native['transverse_relative_error_percent'],
            bar1d_mean_absolute_region_difference_percent=regional.bar1d_absolute_reference_difference_percent.mean(),
            plane2d_mean_absolute_region_difference_percent=regional.plane2d_absolute_reference_difference_percent.mean(),
            common_DIC_axial_scale_mm=chosen_scale, centerline_DIC_axial_scale_mm=scale, fullpoint_DIC_axial_scale_mm=full_scale))
        suffix = '' if len(cases) == 1 else '_'+case.name
        stem = f'bar1d_plane2d_{mode}_comparison'+suffix
        _plot_dimension_comparison(output/stem, bar_x, bar_E, line.x_mm, material_profile,
            regions.rename(columns={'calibration_E_MPa': 'calibration_mean_E_MPa'}),
            curves, profile, regional, affine_tolerance_mm=tolerance)
        figure_names.append(stem)
        stem = 'plane2d_reconstruction_fields'+suffix
        modulus_difference_range = plot_plane2d_reconstruction(
            output/stem, mesh, case, modulus, edges, regions.calibration_E_MPa.to_numpy(),
            prediction, (grid_ids or {}).get(case.name), affine_tolerance_mm=tolerance)
        figure_names.append(stem)
    pd.concat(profiles, ignore_index=True).to_csv(output/'common_axial_profiles.csv', index=False)
    pd.concat(fullpoint_tables, ignore_index=True).to_csv(output/'common_fullpoint_axial_points.csv', index=False)
    pd.DataFrame(metrics).to_csv(output/'dimension_comparison_metrics.csv', index=False)
    unchanged = all(file_sha256(p) == h for p, h in sources.items())
    audit = dict(source_sha256=sources, numerical_sources_unchanged=unchanged, figures=figure_names,
        dic_affine_tolerances_mm=dic_affine_tolerances,
        calibration_reference=reference.get('metadata'),
        observation_sampling=dict(mode=mode, frozen_details=meta.get('observation_sampling')),
        displacement_curve_sampling='centerline', common_metric_sampling=mode,
        modulus_sampling='width_mean' if mode == 'fullpoint' else line_audit,
        common_axial_projection='Full-point metrics: same area weights and axial translation/rotation projection. Centerline curves and metrics: same centerline points, weights and axial translation projection. No axial strain removed.',
        common_local_error='Plotted errors use 100*abs(u_model_centerline-u_DIC_centerline)/DIC_centerline_deformation_scale_mm. Full-point metrics are recorded separately; no curve binning.',
        legend_labels=labels, legend_styles=options['comparison_styles'],
        centerline_forward='1D force-balance reconstruction and direct Q1 evaluation of saved 2D nodal displacement at identical centerline coordinates.',
        field_layout=[3, 3],
        modulus_relative_difference='100*abs(E_inverse-E_calibration_mean)/E_calibration_mean; reference differences, not pointwise truth errors',
        modulus_reference_difference_range_percent=modulus_difference_range,
        field_error='100*abs(u_model,c-u_DIC,c)/s_DIC,c with native two-component rigid registration',
        field_gauge='Subtract the DIC weighted three-mode rigid fit from both fields; residuals unchanged.',
        modulus_reference='Independent calibration mean; conditional material-reference difference, not pointwise truth error.',
        region_integration=('Exact Q1 width integration followed by axial interval integration; full-region area means.' if mode == 'fullpoint' else
            'Exact piecewise-linear interval integration of centerline modulus; not whole-region area means.'),
        SD_displayed=False, calibration_in_objective=False, formats=options['formats'], dpi=options['dpi'])
    (output/'publication_plot_metadata.json').write_text(json.dumps(json_value(audit), ensure_ascii=False, indent=2), encoding='utf-8')
    if not unchanged: raise RuntimeError('Upstream numerical results changed during comparison plotting')
    return pd.DataFrame(metrics)
