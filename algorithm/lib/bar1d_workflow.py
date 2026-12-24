"""Independent 1D bar inversion from frozen DIC inputs; no 2D solves."""
import json
import time
from pathlib import Path
from .run_layout import json_value

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from fgm_asm.bar1d import Bar1D, make_bar_case, homogeneous_bar_initial, inverse_bar, evaluate_bar, remove_axial_rigid, forward_bar
from fgm_asm.l_curve import select_l_curve_corner
from .dic_case_workflow import load_prepared
from .results_io import save_run, plot_l_curve, save_figure, publication_style, style_axis, figure_options
from .calibration_reference import calibration_overlay_settings, spatial_calibration_overlay


def _update_bar_metadata(output, summary):
    path = Path(output)/'run_metadata.json'
    saved = json.loads(path.read_text(encoding='utf-8'))
    saved.update(json_value(summary))
    path.write_text(json.dumps(saved, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return saved


def load_bar_inputs(prepared, elements=None, *, remove_rotation=True, observation_mode='fullpoint'):
    """Use frozen axial DIC at all points or on the physical width centerline."""
    from .dic_preprocessing import sample_centerline
    cfg, _, source_cases, metadata, provenance = load_prepared(prepared)
    if observation_mode not in ('fullpoint', 'centerline'):
        raise ValueError('BAR1D_OBSERVATION_MODE must be fullpoint or centerline')
    count = cfg.NEL_X if elements is None else elements
    if int(count) != count or count < 2:
        raise ValueError('BAR1D_ELEMENTS must be an integer >= 2, or None to use frozen NEL_X')
    area = cfg.GEO_H*cfg.THICKNESS
    model = Bar1D(np.linspace(0., cfg.GEO_L, int(count)+1), area, cfg.GEO_H)
    cases, sampling = [], {}
    with np.load(Path(prepared)/'fields.npz') as saved:
        for case in source_cases:
            obs = case.observation
            ids = saved[f'{case.name}_grid_ids'] if f'{case.name}_grid_ids' in saved else None
            xy = np.column_stack((obs.x_meas, obs.y_meas))
            values = dict(axial=obs.u_measured[0::2], weight=obs.weight_vector[0::2])
            audit = dict(mode='fullpoint', point_count=len(xy))
            if observation_mode == 'centerline':
                tolerance = metadata['platforms'][case.name].get('reference_coordinate_tolerance_mm', 1e-5)
                xy, values, audit = sample_centerline(xy, values, ids, y_mm=cfg.GEO_H/2,
                                                       affine_tolerance_mm=tolerance)
            cases.append(make_bar_case(model, case.name, case.metadata['model_end_force_N'],
                xy, values['axial'], values['weight'], remove_rotation=remove_rotation))
            sampling[case.name] = audit
    metadata = dict(metadata, bar1d_observation_sampling=dict(mode=observation_mode, cases=sampling,
        weights='Frozen point-area weights on the declared observation support; no rescaling or width replication.'))
    return cfg, model, cases, metadata, provenance


def run_bar_inverse(prepared, output, config):
    """Scan H1 gamma with existing corner rules, then save a separate final bar fit."""
    output, prepared = Path(output), Path(prepared)
    started = time.perf_counter()
    if output.exists():
        raise FileExistsError(f'Choose a new 1D output; existing results are protected: {output}')
    if config.REGULARIZATION_MODE != 'gradient':
        raise ValueError('Only H1 gradient regularization is supported')
    frozen, model, cases, metadata, provenance = load_bar_inputs(prepared,
        getattr(config, 'BAR1D_ELEMENTS', None), remove_rotation=getattr(config, 'BAR1D_REMOVE_ROTATION', True),
        observation_mode=getattr(config, 'BAR1D_OBSERVATION_MODE', 'fullpoint'))
    fit = [case for case in cases if case.name in frozen.FIT_CASES]
    initial = homogeneous_bar_initial(model, fit)
    gamma = np.asarray(getattr(config, 'BAR1D_GAMMA_CANDIDATES', config.GAMMA_CANDIDATES), dtype=float)
    if gamma.ndim != 1 or len(gamma) < 5 or len(set(gamma)) != len(gamma) or not np.all(np.isfinite(gamma) & (gamma > 0)):
        raise ValueError('At least five distinct positive finite gamma candidates are required')
    options = dict(max_iter=config.MAX_ITER, max_fun=config.MAX_FUN, ftol=config.FTOL, gtol=config.GTOL)
    options['regularization_mode'] = config.REGULARIZATION_MODE
    summary = dict(workflow='bar1d_inverse', status='running', case_id=f'{frozen.CASE_ID}_bar1d',
        model='pure axial Q1 bar', parameter_count=len(model.x), section_area_mm2=model.area_mm2,
        gradient_method='1D discrete adjoint: K_free.T lambda = H_free.T W r; dJ/dE = lambda.T (dK/dE) u',
        regularization_width_mm=model.regularization_width_mm,
        regularization_mode=config.REGULARIZATION_MODE,
        objective=('0.5*r_axial.T@W_area_axial@r_axial + 0.5*gamma*ROI_width*integral('
                   + 'E_x^2 dx)'),
        rigid_policy=('Axial translation only on the constant-y centerline; no axial strain removed.'
            if metadata['bar1d_observation_sampling']['mode'] == 'centerline' else
            'Area-weighted axial translation and optional -y rotation projection; no axial strain removed.'),
        observation_sampling=metadata['bar1d_observation_sampling'],
        prepared_directory=str(prepared.resolve()), **provenance,
        frozen_input_configuration=metadata['configuration'],
        initialization=dict(method='homogeneous fit to axial DIC', uniform_E_MPa=float(initial[0]), uses_calibration=False),
        cases=[dict(name=c.name, force_N=c.force_N, role='fit' if c.name in frozen.FIT_CASES else 'prediction') for c in cases],
        force_pairing=metadata['force_pairing'], force_reference=metadata.get('force_reference'),
        force_reference_note=metadata.get('force_reference_note'),
        input_scope=metadata.get('scope'), synthetic_observations=metadata.get('synthetic_observations'),
        selected_gamma=None, poisson_ratio_used=False, transverse_displacements_used=False)
    summary['observation_counts'] = {case.name: len(case.measured) for case in cases}
    summary['scan_initialization'] = 'Axial-DIC homogeneous initialization, then decreasing-gamma converged continuation.'
    summary['scan_point_count'] = len(gamma)
    summary['calibration_reference'] = None
    if metadata.get('calibration') and hasattr(frozen, 'SPECIMEN_GEOMETRY'):
        summary['calibration_reference'] = dict(groups=metadata['calibration'],
            source_sha256=metadata['calibration_source_sha256'], settings=calibration_overlay_settings(frozen),
            use='Post-processing reference only; excluded from objective, initialization and gamma selection.')
    arrays = dict(x_nodes=model.x, initial_E_MPa=initial)
    for case in cases:
        arrays.update({f'{case.name}_xy':case.xy, f'{case.name}_observed':case.measured, f'{case.name}_weights':case.weights})
    save_run(output, config, summary, arrays)
    records, selected_fields = [], {}
    for index, value in enumerate(sorted(gamma, reverse=True), 1):
        print(f'1D bar L-curve {index}/{len(gamma)}: gamma={value:.12g}', flush=True)
        scan_started = time.perf_counter()
        result = inverse_bar(model, fit, initial, value, **options)
        row = dict(gamma=float(value), converged=result['converged'], residual_norm=float(result['residual_norm']),
            regularization_norm=float(result['regularization_norm']), iterations=result['n_iterations'],
            evaluations=result['n_evaluations'], final_gradient_inf=float(np.max(abs(result['final_gradient']))),
            gradient_tolerance_satisfied=bool(np.max(abs(result['final_gradient'])) <= config.GTOL),
            elapsed_seconds=time.perf_counter()-scan_started, stop_message=result['message'])
        records.append(row)
        directory = output/'l_curve'/f'gamma_{value:.12g}'
        save_run(directory, config, dict(workflow='bar1d_scan', selection=row),
            dict(E_inverse=result['E_final'], final_gradient=result['final_gradient'], cost_history=result['cost_history']))
        selected_fields[float(value)] = result['E_final'].copy()
        if result['converged']:
            initial = result['E_final'].copy()
        pd.DataFrame(records).to_csv(output/'selection.csv', index=False)
        _update_bar_metadata(output, dict(scan_completed=index, scan_total=len(gamma),
            elapsed_seconds=time.perf_counter()-started))
        print(f"  stop={result['message']}; rho={row['residual_norm']:.7g}; eta={row['regularization_norm']:.7g}", flush=True)
    table = pd.DataFrame(records)
    corner = select_l_curve_corner(table.gamma, table.residual_norm, table.regularization_norm, table.converged)
    table['curvature'], table['eligible'], table['selected'] = corner['curvature'], corner['eligible'], False
    summary.update(l_curve_status=corner['status'], l_curve_message=corner['message'])
    if corner['optimal_index'] is None:
        summary['status'] = 'l_curve_'+corner['status']
    else:
        value = corner['selected_gamma']
        table.loc[corner['optimal_index'], 'selected'] = True
        result = inverse_bar(model, fit, selected_fields[value], value, **options)
        final = evaluate_bar(model, cases, result['E_final'], value,
                             regularization_mode=config.REGULARIZATION_MODE)
        summary.update(selected_gamma=value, status='computed' if result['converged'] else 'inverse_not_converged',
            solver={k:result[k] for k in ('converged','message','n_iterations','n_evaluations','final_cost')},
            final_gradient_inf=float(np.max(abs(result['final_gradient']))),
            gradient_tolerance_satisfied=bool(np.max(abs(result['final_gradient'])) <= config.GTOL))
        fields = dict(x_nodes=model.x, E_inverse=result['E_final'], final_gradient=result['final_gradient'], cost_history=result['cost_history'])
        comparisons = []
        profile = dict(x_mm=model.x, E_MPa=result['E_final'])
        for case, state in zip(cases, final['cases']):
            deformation, _ = remove_axial_rigid(case, case.measured)
            scale = np.sqrt(np.average(deformation**2, weights=case.weights))
            relative = np.full(len(deformation), np.nan) if state['relative_error_percent'] is None else -100*state['residual']/scale
            fields.update({f'{case.name}_prediction':state['prediction'], f'{case.name}_relative_error_percent':relative,
                           f'{case.name}_adjoint_nodes':state['adjoint_nodes']})
            profile[f'{case.name}_u_mm'] = state['u_nodes']
            comparisons.append(dict(case=case.name, role='fit' if case.name in frozen.FIT_CASES else 'prediction',
                                    axial_relative_error_percent=state['relative_error_percent']))
        save_run(output/'solution', config, dict(summary, workflow='bar1d_solution'), fields)
        pd.DataFrame(profile).to_csv(output/'x_profile.csv', index=False)
        pd.DataFrame(comparisons).to_csv(output/'comparison.csv', index=False)
    table.to_csv(output/'selection.csv', index=False)
    summary['elapsed_seconds'] = time.perf_counter()-started
    saved = _update_bar_metadata(output, summary)
    plot_bar_results(output,calibration_overlay=getattr(config,'BAR1D_CALIBRATION_OVERLAY',None))
    return saved


def plot_bar_results(output,*,calibration_overlay=None):
    """Draw saved 1D results; reconstruct displacement only, never optimize."""
    output = Path(output)
    meta = json.loads((output/'run_metadata.json').read_text(encoding='utf-8'))
    if meta['workflow'] != 'bar1d_inverse':
        raise ValueError('Expected a saved pure bar inversion')
    plot_l_curve(output, pd.read_csv(output/'selection.csv'), meta.get('regularization_mode', 'gradient'))
    selection = pd.read_csv(output/'selection.csv')
    if selection.converged.astype(bool).any():
        plot_bar_batch_results([output], output, calibration_overlay=calibration_overlay,
                               display_policy='selected_or_upper')


def _bar_reference_data(output,x,settings):
    """Freeze a post-hoc overlay separately from all inverse metadata/fields."""
    output=Path(output)
    if settings is not None and not settings.get('enabled',False):return None
    metadata = json.loads((output/'run_metadata.json').read_text(encoding='utf-8'))
    frozen_reference = metadata.get('calibration_reference')
    if settings is None and frozen_reference:
        settings = frozen_reference['settings']
        infill = settings['infill_percent']
        if settings.get('trend_method') is None and len(set(infill)) < len(infill):
            settings = dict(settings, trend_method=metadata['frozen_input_configuration']['CALIBRATION_TREND_METHOD'])
        calibration,regions,curves,audit = spatial_calibration_overlay(x, settings,
            calibration=pd.DataFrame(frozen_reference['groups']), source_sha256=frozen_reference['source_sha256'])
    elif settings is not None:
        calibration,regions,curves,audit=spatial_calibration_overlay(x,settings)
    else:
        calibration = None
    if calibration is not None:
        calibration.to_csv(output/'calibration_overlay_groups.csv',index=False)
        regions.to_csv(output/'calibration_overlay_regions.csv',index=False)
        pd.DataFrame(curves).to_csv(output/'calibration_overlay_curves.csv',index=False)
        (output/'calibration_overlay_metadata.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if not (output/'calibration_overlay_metadata.json').exists():return None
    return dict(regions=pd.read_csv(output/'calibration_overlay_regions.csv'),
                curves=pd.read_csv(output/'calibration_overlay_curves.csv'),
                metadata=json.loads((output/'calibration_overlay_metadata.json').read_text(encoding='utf-8')))


def _draw_bar_reference(ax,reference):
    regions=reference['regions'];curves=reference['curves']
    edges=np.r_[regions.x_left_mm.iloc[0],regions.x_right_mm.to_numpy()]
    options = figure_options()
    styles, labels = options['comparison_styles'], options['comparison_labels']
    ax.stairs(regions.calibration_E_MPa.to_numpy(), edges, baseline=None,
              label=labels['calibration'], **styles['calibration'])
    if 'calibration_trend_E_MPa' in curves:
        ax.plot(curves.x_mm, curves.calibration_trend_E_MPa,
                label=labels['continuous'], **styles['continuous'])


def plot_bar_candidate_results(output,*,calibration_overlay=None):
    """Display saved E(x) even when corner selection fails; never select gamma."""
    from .experiment_data import file_sha256
    output=Path(output)
    meta=json.loads((output/'run_metadata.json').read_text(encoding='utf-8'))
    table=pd.read_csv(output/'selection.csv').sort_values('gamma')
    qualified=table[table.converged.astype(bool)]
    if qualified.empty:
        return None
    sources={str(p):file_sha256(p) for p in (output/'run_metadata.json',output/'selection.csv',output/'fields.npz')}
    with np.load(output/'fields.npz') as observed:
        x=observed['x_nodes'].copy()
        model=Bar1D(x,meta['section_area_mm2'],meta['regularization_width_mm'])
        denominator=0.
        for record in meta['cases']:
            if record['role']!='fit': continue
            name=record['name']
            case=make_bar_case(model,name,record['force_N'],observed[f'{name}_xy'],
                observed[f'{name}_observed'],observed[f'{name}_weights'],
                remove_rotation=meta['configuration'].get('BAR1D_REMOVE_ROTATION',True))
            deformation,_=remove_axial_rigid(case,case.measured)
            denominator+=float(deformation@(case.weights*deformation))
    profiles=[]
    fields=[]
    for row in qualified.itertuples():
        path=output/'l_curve'/f'gamma_{row.gamma:.12g}'/'fields.npz'
        with np.load(path) as saved: E=saved['E_inverse'].copy()
        if E.shape!=x.shape or not np.all(np.isfinite(E)&(E>0)):
            raise ValueError(f'Invalid saved modulus profile: {path}')
        sources[str(path)]=file_sha256(path)
        fields.append(E)
        profiles.extend(dict(gamma=float(row.gamma),x_mm=float(position),E_MPa=float(value)) for position,value in zip(x,E))
    gamma=qualified.gamma.to_numpy(float)
    fields=np.asarray(fields)
    display=len(gamma)-1
    upper=float(gamma[display])
    representative=sorted(set([0,int(np.argmin(abs(np.log(gamma)-np.mean(np.log([gamma[0],gamma[-1]]))))),display]),reverse=True)
    metrics=qualified[['gamma','residual_norm','regularization_norm']].copy()
    metrics['axial_relative_error_percent']=100*metrics.residual_norm/np.sqrt(denominator) if denominator>0 else np.nan
    pd.DataFrame(profiles).to_csv(output/'candidate_modulus_profiles.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(dict(x_mm=x,E_MPa=fields[display])).to_csv(output/'candidate_upper_profile.csv',index=False)
    metrics.to_csv(output/'candidate_fit_metrics.csv',index=False)
    palette=('#0072B2','#E69F00','#CC79A7')
    reference=_bar_reference_data(output,x,calibration_overlay)
    with publication_style():
        fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
        ax.plot(x,fields[display],color=palette[0],lw=1.8,label='1D inverse')
        if reference is not None:
            _draw_bar_reference(ax,reference)
            ax.legend()
        ax.set(xlabel='x (mm)',ylabel='E (MPa)',title=f'Fixed scan candidate: gamma={upper:.2g}')
        style_axis(ax)
        save_figure(fig, output/'candidate_modulus_upper')
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
        for values in fields:ax.plot(x,values,color='.7',alpha=.22,lw=.65)
        for index,color in zip(representative,palette):
            ax.plot(x,fields[index],color=color,lw=1.8,label=f'γ={gamma[index]:.2g}')
        if reference is not None:_draw_bar_reference(ax,reference)
        ax.set(xlabel='x (mm)',ylabel='E (MPa)',title='Saved scan sensitivity')
        ax.legend();style_axis(ax)
        save_figure(fig, output/'candidate_modulus_sensitivity')
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,4.3),layout='constrained')
        ax.semilogx(gamma,metrics.axial_relative_error_percent,color=palette[0],lw=1.6)
        ax.set(xlabel=r'$\gamma$',ylabel='Axial relative displacement error (%)',title='Saved scan fit')
        style_axis(ax)
        save_figure(fig, output/'candidate_fit_sensitivity')
        plt.close(fig)
    diagnostic=dict(case_id=meta['case_id'],status='candidate_visualization_only',selected_gamma=meta['selected_gamma'],
        display_gamma=upper,display_rule='largest converged gamma in the saved scan; not L-curve selection',
        representative_gammas=[float(gamma[i]) for i in representative],source_sha256=sources,
        source_files_unchanged=all(file_sha256(Path(p))==value for p,value in sources.items()),
        axial_relative_error_percent=float(metrics.axial_relative_error_percent.iloc[display]),
        minimum_E_MPa=float(fields[display].min()),maximum_E_MPa=float(fields[display].max()),
        calibration_overlay=reference['metadata'] if reference is not None else None)
    if not diagnostic['source_files_unchanged']:raise RuntimeError('Saved numerical sources changed during plotting')
    (output/'candidate_plot_metadata.json').write_text(json.dumps(diagnostic,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return diagnostic


def _bar_modulus_errors(upper, reference):
    """Compare Q1 E(x) with each reference; keep layer interfaces one-sided."""
    curves = reference['curves']
    pieces = []
    for index, region in reference['regions'].iterrows():
        left, right = float(region.x_left_mm), float(region.x_right_mm)
        x = np.unique(np.r_[left, curves.x_mm[(curves.x_mm > left) & (curves.x_mm < right)], right])
        pieces.append(("Layered calibration", int(index), x,
                       np.full(x.size, float(region.calibration_E_MPa))))
    frames = []
    for name, segment, x, ref in pieces:
        if not x.size:
            continue
        if not np.all(np.isfinite(ref) & (ref > 0)):
            raise ValueError('Modulus reference must be finite and positive')
        inverse = np.interp(x, upper.x_mm, upper.E_MPa)
        signed = 100. * (inverse - ref) / ref
        frames.append(pd.DataFrame(dict(reference=name, segment_id=segment, x_mm=x,
            E_inverse_MPa=inverse, E_reference_MPa=ref,
            signed_relative_difference_percent=signed, relative_error_percent=np.abs(signed))))
    return pd.concat(frames, ignore_index=True)


def _save_bar_publication_figure(fig, destination, stem):
    save_figure(fig, destination/stem)
    plt.close(fig)


def _bar_axial_displacement_data(output, diagnostic, *, write=True):
    """Recover a fixed candidate's Q1 displacement; no optimizer or adjoint."""
    metadata = json.loads((output / 'run_metadata.json').read_text(encoding='utf-8'))
    gamma = diagnostic['display_gamma']
    selected=diagnostic.get('display_source')=='selected_solution'
    modulus_path=(output/'solution'/'fields.npz' if selected else
                  output/'l_curve'/f'gamma_{gamma:.12g}'/'fields.npz')
    with np.load(modulus_path) as saved:
        modulus = saved['E_inverse'].copy()
    results = []
    with np.load(output / 'fields.npz') as observed:
        model = Bar1D(observed['x_nodes'], metadata['section_area_mm2'],
                      metadata['regularization_width_mm'])
        for record in metadata['cases']:
            name = record['name']
            case = make_bar_case(model, name, record['force_N'], observed[f'{name}_xy'],
                observed[f'{name}_observed'], observed[f'{name}_weights'],
                remove_rotation=metadata['configuration'].get('BAR1D_REMOVE_ROTATION', True))
            u_nodes = forward_bar(model, modulus, case.force_N)
            raw_prediction = np.asarray(case.H @ u_nodes)
            measured, measured_rigid = remove_axial_rigid(case, case.measured)
            prediction, prediction_rigid = remove_axial_rigid(case, raw_prediction)
            residual = prediction - measured
            scale = np.sqrt(np.average(measured**2, weights=case.weights))
            if not np.isfinite(scale) or scale <= 64*np.finfo(float).eps*max(
                    np.sqrt(np.average(case.measured**2, weights=case.weights)), np.finfo(float).tiny):
                raise ValueError(f'DIC deformation is too small to normalize axial error: {output}/{name}')
            pointwise = pd.DataFrame(dict(case=name, x_mm=case.xy[:, 0], y_mm=case.xy[:, 1],
                area_weight=case.weights, u_DIC_mm=measured, u_inverse_mm=prediction,
                residual_mm=residual, relative_error_percent=100*np.abs(residual)/scale))
            bin_id = np.clip(np.searchsorted(model.x, case.xy[:, 0], side='right')-1,
                             0, len(model.x)-2)
            centerline = metadata.get('observation_sampling', {}).get('mode') == 'centerline'
            if centerline:
                profile = pointwise.assign(element_id=bin_id, point_count=1,
                    x_left_mm=model.x[bin_id], x_right_mm=model.x[bin_id+1])
            else:
                rows = []
                for index in np.unique(bin_id):
                    mask = bin_id == index
                    weights = case.weights[mask]
                    if weights.sum() <= 0:
                        continue
                    mean = lambda values: float(np.average(values[mask], weights=weights))
                    rows.append(dict(case=name, element_id=int(index),
                        x_left_mm=float(model.x[index]), x_right_mm=float(model.x[index+1]),
                        x_mm=mean(case.xy[:, 0]), area_weight=float(weights.sum()),
                        point_count=int(mask.sum()), u_DIC_mm=mean(measured), u_inverse_mm=mean(prediction),
                        relative_error_percent=100*np.sqrt(mean(residual**2))/scale))
                profile = pd.DataFrame(rows)
            global_error = 100*np.sqrt(np.average(residual**2, weights=case.weights))/scale
            np.testing.assert_allclose(np.average(profile.relative_error_percent**2,
                                                  weights=profile.area_weight), global_error**2,
                                       rtol=2e-12, atol=1e-12)
            audit = dict(case=name, role=record['role'], force_N=case.force_N,
                display_gamma=gamma, selected_gamma=metadata['selected_gamma'],
                display_source=diagnostic.get('display_source','scan_upper'),
                modulus_source=str(modulus_path.resolve()),
                DIC_deformation_scale_mm=float(scale), axial_relative_error_percent=float(global_error),
                measured_rigid_coefficients=measured_rigid.tolist(),
                prediction_rigid_coefficients=prediction_rigid.tolist(),
                rigid_policy=metadata['rigid_policy'],
                observation_sampling=metadata.get('observation_sampling'),
                profile=('Individual centerline points; no transverse averaging, axial binning or smoothing.' if centerline else
                         'Area-weighted cross-width means within each original axial element; no smoothing.'),
                local_relative_error=('100*abs(r_centerline)/DIC_centerline_deformation_scale_mm' if centerline else
                    '100*sqrt(sum_bin(w*r^2)/sum_bin(w))/sqrt(sum_all(w*u_DIC_deformation^2)/sum_all(w))'),
                pointwise_relative_error='100*abs(r)/DIC_deformation_scale_mm',
                displacement_gauge='DIC and Q1 prediction each use the frozen weighted rigid projection; no axial strain removed.',
                computation='One force-balance forward reconstruction from the saved modulus; no inverse optimization or adjoint.')
            results.append(dict(name=name, pointwise=pointwise, profile=profile, audit=audit,
                                x_nodes=model.x.copy(), u_nodes=u_nodes))
    fit = [d for d in results if d['audit']['role'] == 'fit']
    denominator = sum(float(np.sum(d['pointwise'].area_weight))*d['audit']['DIC_deformation_scale_mm']**2 for d in fit)
    numerator = sum(float(np.sum(d['pointwise'].area_weight*d['pointwise'].residual_mm**2)) for d in fit)
    if selected:
        saved_metrics=pd.read_csv(output/'comparison.csv')
        for result in results:
            expected=saved_metrics[saved_metrics['case']==result['name']]
            if len(expected)==1:
                np.testing.assert_allclose(result['audit']['axial_relative_error_percent'],
                    float(expected.axial_relative_error_percent.iloc[0]),rtol=2e-10,atol=1e-10)
    else:
        saved_metrics = pd.read_csv(output / 'candidate_fit_metrics.csv')
        row = saved_metrics[np.isclose(saved_metrics.gamma, gamma, rtol=1e-10, atol=0)]
        if denominator > 0 and len(row) == 1:
            np.testing.assert_allclose(np.sqrt(numerator), float(row.residual_norm.iloc[0]), rtol=2e-10, atol=1e-12)
            np.testing.assert_allclose(100*np.sqrt(numerator/denominator),
                                      float(row.axial_relative_error_percent.iloc[0]), rtol=2e-10, atol=1e-10)
    prefix='selected' if selected else 'candidate'
    if write:
        pd.concat([d['pointwise'] for d in results], ignore_index=True).to_csv(
            output / f'{prefix}_axial_displacement_points.csv', index=False, encoding='utf-8-sig')
        pd.concat([d['profile'] for d in results], ignore_index=True).to_csv(
            output / f'{prefix}_axial_displacement_profile.csv', index=False, encoding='utf-8-sig')
        (output / f'{prefix}_axial_displacement_metadata.json').write_text(
            json.dumps([d['audit'] for d in results], ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return results


def plot_bar_batch_results(outputs, destination, *, calibration_overlay=None,display_policy='selected_or_upper'):
    """Publication figures and pointwise modulus errors from frozen scan fields."""
    from hashlib import sha256
    destination = Path(destination)
    if display_policy not in ('scan_upper','selected_or_upper'):
        raise ValueError('display_policy must be scan_upper or selected_or_upper')
    destination.mkdir(parents=True, exist_ok=True)
    data = []
    numerical_hashes = {}
    reference_hashes = {}
    for output in map(Path, outputs):
        metadata = output / 'candidate_plot_metadata.json'
        if not metadata.exists():
            plot_bar_candidate_results(output, calibration_overlay=calibration_overlay)
        if not metadata.exists():
            continue
        diagnostic = json.loads(metadata.read_text(encoding='utf-8'))
        diagnostic['display_source']='scan_upper'
        numerical_hashes.update(diagnostic['source_sha256'])
        upper = pd.read_csv(output / 'candidate_upper_profile.csv')
        inverse_metadata=json.loads((output/'run_metadata.json').read_text(encoding='utf-8'))
        if (display_policy=='selected_or_upper' and diagnostic['selected_gamma'] is not None
                and inverse_metadata['status']=='computed'):
            source=output/'solution'/'fields.npz'
            with np.load(source) as saved:
                upper=pd.DataFrame(dict(x_mm=saved['x_nodes'],E_MPa=saved['E_inverse']))
            numerical_hashes[str(source.resolve())]=sha256(source.read_bytes()).hexdigest()
            diagnostic.update(display_gamma=diagnostic['selected_gamma'],display_source='selected_solution',
                              minimum_E_MPa=float(upper.E_MPa.min()),maximum_E_MPa=float(upper.E_MPa.max()))
            comparison=output/'comparison.csv'
            numerical_hashes[str(comparison.resolve())]=sha256(comparison.read_bytes()).hexdigest()
        profiles = pd.read_csv(output / 'candidate_modulus_profiles.csv')
        reference = _bar_reference_data(output, upper.x_mm.to_numpy(), calibration_overlay)
        if reference is not None:
            for source in output.glob('calibration_overlay_*'):
                reference_hashes[str(source.resolve())] = sha256(source.read_bytes()).hexdigest()
            source = Path(reference['metadata']['calibration_source'])
            expected = reference['metadata']['calibration_source_sha256']
            if source.exists() and sha256(source.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f'Calibration source changed since frozen overlay: {source}')
        errors = _bar_modulus_errors(upper, reference) if reference is not None else None
        displacement = _bar_axial_displacement_data(output, diagnostic)
        fit_cases=[c for c in displacement if c['audit']['role']=='fit']
        if fit_cases:
            denominator=sum(c['pointwise'].area_weight.sum()*c['audit']['DIC_deformation_scale_mm']**2 for c in fit_cases)
            numerator=sum(float(np.sum(c['pointwise'].area_weight*c['pointwise'].residual_mm**2)) for c in fit_cases)
            diagnostic['axial_relative_error_percent']=100*np.sqrt(numerator/denominator)
        data.append(dict(output=output, diagnostic=diagnostic, upper=upper, profiles=profiles,
                         reference=reference, errors=errors, displacement=displacement))
        if reference is not None:
            regional=[]
            x,E=upper.x_mm.to_numpy(float),upper.E_MPa.to_numpy(float)
            for region in reference['regions'].itertuples():
                left,right=region.x_left_mm,region.x_right_mm
                positions=np.r_[left,x[(x>left)&(x<right)],right]
                mean=float(np.trapezoid(np.interp(positions,x,E),positions)/(right-left))
                difference=100*(mean/region.calibration_E_MPa-1)
                regional.append(dict(infill_percent=region.infill_percent,x_left_mm=left,x_right_mm=right,
                    inverse_mean_E_MPa=mean,calibration_mean_E_MPa=region.calibration_E_MPa,
                    calibration_sd_MPa=region.calibration_sd_MPa,calibration_n=region.calibration_n,
                    signed_relative_difference_percent=difference,absolute_relative_difference_percent=abs(difference),
                    modulus_source=diagnostic['display_source']))
            regions=pd.DataFrame(regional)
            regions.to_csv(output/'regional_modulus_comparison.csv',index=False)
            material_summary=dict(region_count=len(regions),
                mean_absolute_region_difference_percent=float(regions.absolute_relative_difference_percent.mean()),
                metric='Unweighted mean of absolute differences between exact Q1 regional means and calibration group means.',
                modulus_source=diagnostic['display_source'])
            (output/'material_reference_summary.json').write_text(json.dumps(material_summary,indent=2),encoding='utf-8')
    if not data:
        raise ValueError('No converged saved modulus fields are available')
    selected_visible=any(d['diagnostic']['display_source']=='selected_solution' for d in data)
    for path, expected in numerical_hashes.items():
        if sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Saved inverse source changed since candidate plot: {path}')
    columns = min(3, len(data))
    rows = int(np.ceil(len(data) / columns))
    max_x = max(float(d['upper'].x_mm.max()) for d in data)
    max_E = max(float(d['upper'].E_MPa.max()) for d in data)
    max_error = max((float(d['errors'].relative_error_percent.max())
                     for d in data if d['errors'] is not None), default=0.)
    reference_visible = any(d['reference'] is not None for d in data)
    styles = (figure_options()['colors']['A'], figure_options()['calibration_colors']['trend'], '#CC79A7')
    figure_specs = [('modulus', 'modulus_comparison_publication'),
                    ('sensitivity', 'modulus_sensitivity_publication')]
    if reference_visible:
        figure_specs.insert(1, ('error', 'modulus_relative_error_publication'))
    insert_index = 2 if reference_visible else 1
    figure_specs[insert_index:insert_index] = [
        ('displacement', 'axial_displacement_comparison_publication'),
        ('displacement_error', 'axial_displacement_relative_error_publication')]
    displacement_profiles = [case['profile'] for d in data for case in d['displacement']]
    displacement_min = min(float(p[[c for c in ('u_DIC_mm','u_inverse_mm') if c in p]].min().min()) for p in displacement_profiles)
    displacement_max = max(float(p[[c for c in ('u_DIC_mm','u_inverse_mm') if c in p]].max().max()) for p in displacement_profiles)
    displacement_margin = .06*(displacement_max-displacement_min)
    max_displacement_error = max(float(p.relative_error_percent.max()) for p in displacement_profiles)
    with publication_style():
        for kind, stem in figure_specs:
            fig, axes = plt.subplots(rows, columns, figsize=((180 if columns>1 else 90)/25.4, (51*rows+8)/25.4),
                                     sharex=True, sharey=True, squeeze=False)
            fig.subplots_adjust(left=.085, right=.985, bottom=.115, top=.88,
                                wspace=.13, hspace=.22)
            if columns==1:
                fig.subplots_adjust(left=.19,right=.975,bottom=.19,top=.94)
            for index, (ax, item) in enumerate(zip(axes.flat, data)):
                upper, diag = item['upper'], item['diagnostic']
                if kind in ('displacement', 'displacement_error'):
                    for case in item['displacement']:
                        profile = case['profile']
                        suffix = '' if len(item['displacement']) == 1 else f' ({case["name"]})'
                        if kind == 'displacement':
                            ax.plot(profile.x_mm, profile.u_DIC_mm, color='#777777', ls='none',
                                    markevery=max(1, len(profile)//32),
                                    marker='o', markersize=3., markerfacecolor='white', markeredgewidth=.7,
                                    label='DIC'+suffix, zorder=3)
                            ax.plot(profile.x_mm, profile.u_inverse_mm, color=styles[0],
                                    lw=1.3, label='1D adjoint'+suffix)
                            ax.set_ylim(displacement_min-displacement_margin,
                                        displacement_max+displacement_margin)
                        else:
                            ax.plot(profile.x_mm, profile.relative_error_percent, color=styles[0],
                                    lw=1.3, label='1D adjoint - DIC'+suffix)
                            ax.set_ylim(0, max(5., 5.*np.ceil(max_displacement_error/5.)))
                elif kind == 'error':
                    groups = (item['errors'].groupby(['reference', 'segment_id'], sort=False)
                              if item['errors'] is not None else [])
                    for (name, segment), group in groups:
                        ax.plot(group.x_mm, group.relative_error_percent,
                                color='#666666' if name == 'Layered calibration' else figure_options()['calibration_colors']['trend'],
                                ls='--' if name == 'Layered calibration' else '-', lw=1.15,
                                label=name if segment in (0, -1) else '_nolegend_')
                    error_upper = max(10., 10.*np.ceil(max_error/10.))
                    ax.set_ylim(0, error_upper)
                    ticks = np.unique(np.r_[np.arange(0., min(20., error_upper)+.1, 5.),
                                            np.arange(30., error_upper+.1, 10.), error_upper])
                    ax.set_yticks(ticks)
                    ax.yaxis.set_minor_locator(MultipleLocator(2.5))
                    ax.tick_params(axis='y', which='minor', length=1.5, width=.45)
                else:
                    if kind == 'modulus':
                        ax.plot(upper.x_mm, upper.E_MPa, color=styles[0], lw=1.3, label='1D adjoint')
                        ax.set_ylim(0, 1000.*np.ceil(max_E/1000.))
                    else:
                        profiles = item['profiles']
                        for _, group in profiles.groupby('gamma'):
                            ax.plot(group.x_mm, group.E_MPa, color='.72', lw=.5, alpha=.25)
                        for value, color in zip(diag['representative_gammas'], styles):
                            group = profiles[np.isclose(profiles.gamma, value, rtol=1e-10, atol=0)]
                            ax.plot(group.x_mm, group.E_MPa, color=color, lw=1.1,
                                    label=rf'$\gamma={value:.1g}$')
                        ax.set_ylim(bottom=0)
                    reference = item['reference']
                    if reference is not None:
                        _draw_bar_reference(ax, reference)
                ax.set_xlim(0, max_x)
                ax.set_xticks(np.arange(0, max_x+1, 20.))
                ax.text(0., 1.025, f'({chr(97+index)})', transform=ax.transAxes,
                        va='bottom', fontsize=9)
                style_axis(ax)
                ax.tick_params(direction='in')
            for ax in list(axes.flat)[len(data):]:
                ax.set_visible(False)
            for ax in axes[-1, :]:
                ax.set_xlabel(r'$x$ (mm)')
            for ax in axes[:, 0]:
                if kind in ('error', 'displacement_error'):
                    ax.set_ylabel('Reference difference (%)' if kind == 'error' else 'Relative error (%)')
                elif kind == 'displacement':
                    ax.set_ylabel(r'$u_x$ (mm)')
                else:
                    ax.set_ylabel(r'$E$ (MPa)')
            for ax in axes.flat:
                handles, labels = ax.get_legend_handles_labels()
                if len(handles) > 1:
                    ax.legend(handles, labels, loc='upper right' if kind != 'displacement' else 'upper left',
                              frameon=True, handlelength=2.2, fontsize=8, borderpad=.35,
                              labelspacing=.3, handletextpad=.6)
            _save_bar_publication_figure(fig, destination, stem)
    error_frames = []
    error_summary = []
    for item in data:
        errors = item['errors']
        if errors is None:
            continue
        prefix='selected_' if item['diagnostic']['display_source']=='selected_solution' else ''
        errors.to_csv(item['output'] / f'{prefix}modulus_relative_errors.csv', index=False, encoding='utf-8-sig')
        errors = errors.assign(case_id=item['diagnostic']['case_id'])
        error_frames.append(errors)
        for reference, group in errors.groupby('reference', sort=False):
            error_summary.append(dict(case_id=item['diagnostic']['case_id'], reference=reference,
                minimum_relative_error_percent=float(group.relative_error_percent.min()),
                maximum_relative_error_percent=float(group.relative_error_percent.max()),
                minimum_signed_relative_difference_percent=float(group.signed_relative_difference_percent.min()),
                maximum_signed_relative_difference_percent=float(group.signed_relative_difference_percent.max())))
    if error_frames:
        error_csv='displayed_modulus_relative_errors.csv' if selected_visible else 'modulus_relative_errors.csv'
        error_summary_csv='displayed_modulus_relative_error_summary.csv' if selected_visible else 'modulus_relative_error_summary.csv'
        pd.concat(error_frames, ignore_index=True).to_csv(destination / error_csv,
                                                        index=False, encoding='utf-8-sig')
        pd.DataFrame(error_summary).to_csv(destination / error_summary_csv,
                                          index=False, encoding='utf-8-sig')
    summary = pd.DataFrame([dict(case_id=d['diagnostic']['case_id'],
        display_gamma=d['diagnostic']['display_gamma'],
        minimum_E_MPa=d['diagnostic']['minimum_E_MPa'], maximum_E_MPa=d['diagnostic']['maximum_E_MPa'],
        axial_relative_error_percent=d['diagnostic']['axial_relative_error_percent']) for d in data])
    if not selected_visible:
        summary.to_csv(destination / 'fixed_upper_gamma_summary.csv', index=False, encoding='utf-8-sig')
    summary.to_csv(destination / 'displayed_field_summary.csv', index=False, encoding='utf-8-sig')
    axial_profiles = [case['profile'].assign(case_id=d['diagnostic']['case_id'])
                      for d in data for case in d['displacement']]
    axial_prefix='displayed_' if selected_visible else ''
    pd.concat(axial_profiles, ignore_index=True).to_csv(
        destination / f'{axial_prefix}axial_displacement_profiles.csv', index=False, encoding='utf-8-sig')
    axial_summary = [dict(case_id=d['diagnostic']['case_id'], **case['audit'])
                     for d in data for case in d['displacement']]
    pd.DataFrame([{k: row[k] for k in ('case_id', 'case', 'role', 'force_N', 'display_gamma',
        'DIC_deformation_scale_mm', 'axial_relative_error_percent')} for row in axial_summary]).to_csv(
        destination / f'{axial_prefix}axial_displacement_summary.csv', index=False, encoding='utf-8-sig')
    unchanged = all(sha256(Path(path).read_bytes()).hexdigest() == value for path, value in numerical_hashes.items())
    audit = dict(numerical_source_count=len(numerical_hashes), numerical_sources_unchanged=unchanged,
                 numerical_source_sha256=numerical_hashes, relative_error_definition='100*abs(E_inverse-E_reference)/E_reference',
                 calibration_overlay_sha256=reference_hashes,
                 display_gammas=sorted(set(summary.display_gamma)),
                 display_policy=display_policy,
                 displayed_sources={d['diagnostic']['case_id']:d['diagnostic']['display_source'] for d in data},
                 selected_gammas={d['diagnostic']['case_id']: d['diagnostic']['selected_gamma'] for d in data},
                 axial_displacement=axial_summary,
                 layer_interfaces='separate segments with one-sided endpoint values',
                 trend_extrapolated=False, figures=[stem for _, stem in figure_specs],
                 displacement_display='Axial profiles only: DIC and 1D adjoint; no calibrated displacement or spatial maps.',
                 export_formats=['1200 dpi PNG', 'PDF with embedded TrueType fonts'])
    (destination / 'publication_plot_metadata.json').write_text(json.dumps(audit, indent=2)+'\n', encoding='utf-8')
    if not unchanged:
        raise RuntimeError('Numerical sources changed during publication plotting')
    return summary


def _midline(values, shape):
    """Interpolate to y=H/2 on a uniform rectangular grid."""
    ny, nx = shape
    return values.reshape(ny, nx)[(ny-1)//2:ny//2+1].mean(axis=0)


def fixed_grid_comparison(asm, output, cfg, *, plot_only=False):
    """Fit the axial bar on the manuscript grid with the fixed DIC reference."""
    from fgm_asm.mesh import MeshInfo
    from .experiment_data import file_sha256

    if plot_only:
        _plot_fixed_bar(output)
        return
    root = Path(__file__).resolve().parents[2]
    meta = json.loads((asm/'figures/bicomponent_plot_metadata.json').read_text())
    hashes = meta['source_sha256']
    if meta['asm_residual_mode'] != 'direct' or meta['observation_field'] != 'displacement_gauged':
        raise ValueError('Expected direct residuals and fixed nodal DIC observations')
    for name, digest in hashes.items():
        if file_sha256(root/name) != digest:
            raise ValueError(f'Changed paired input: {name}')
    inputs, = [root/name for name in hashes if name.endswith('/input.npz')]
    for name in (asm/'fields.npz', asm/'metrics.json', inputs.with_name('fields.npz')):
        if name.resolve().relative_to(root).as_posix() not in hashes:
            raise ValueError(f'Missing provenance for {name}')
    with np.load(inputs) as data, np.load(asm/'fields.npz') as planar:
        length, height, force = data['conditions_physical'][0]
        ny, nx = planar['modulus'].shape
        mesh = MeshInfo(length, height, nx-1, ny-1)
        np.testing.assert_allclose(mesh.coord, data['coordinates'], atol=1e-9)
        np.testing.assert_allclose(planar['observed'], data['displacement_gauged'].reshape(-1, 2))
        obs = planar['observed'][:, 0]
        plane_u = planar['displacement'][:, 0]
        plane_E = planar['modulus']
    model = Bar1D(mesh.plot_x[0], height*cfg.THICKNESS, height)
    mass = mesh.assemble_mass_matrix()[::2, ::2]
    area = np.asarray(mass.sum(axis=1)).ravel()
    mode = cfg.BAR1D_OBSERVATION_MODE
    full = make_bar_case(model, meta['case'], force, mesh.coord, obs, area, fixed_mass=mass)
    if mode == 'centerline':
        line_mass = (full.H.T @ mass @ full.H).tocsr()
        xy = np.column_stack((model.x, np.full(nx, height/2)))
        case = make_bar_case(model, meta['case'], force, xy, _midline(obs, plane_E.shape),
                             np.asarray(line_mass.sum(axis=1)).ravel(), fixed_mass=line_mass)
    elif mode == 'fullpoint':
        case = full
    else:
        raise ValueError('Expected fullpoint or centerline')

    initial = homogeneous_bar_initial(model, [case])
    options = dict(max_iter=cfg.MAX_ITER, max_fun=cfg.MAX_FUN, ftol=cfg.FTOL, gtol=cfg.GTOL)
    output.mkdir(parents=True, exist_ok=False)
    rows, fields = [], {}
    for gamma in sorted(cfg.BAR1D_GAMMA_CANDIDATES, reverse=True):
        fit = inverse_bar(model, [case], initial, gamma, **options)
        rows.append(dict(gamma=gamma, **{k: fit[k] for k in
            ('residual_norm', 'regularization_norm', 'converged', 'n_iterations', 'message')}))
        if fit['converged']:
            initial = fields[gamma] = fit['E_final']
    table = pd.DataFrame(rows)
    corner = select_l_curve_corner(table.gamma, table.residual_norm, table.regularization_norm, table.converged)
    table['curvature'] = corner['curvature']
    table['eligible'] = corner['eligible']
    table.to_csv(output/'scan.csv', index=False)
    if corner['optimal_index'] is None:
        raise RuntimeError(corner['message'])
    gamma = corner['selected_gamma']
    fit = inverse_bar(model, [case], fields[gamma], gamma, **options)
    if not fit['converged']:
        raise RuntimeError(fit['message'])
    bar_E = fit['E_final']
    bar_u = full.H @ forward_bar(model, bar_E, force)
    record = dict(case=meta['case'], observation_mode=mode, source_sha256=hashes, gamma=gamma, options=options,
                  thickness_mm=cfg.THICKNESS, force_N=force, grid=[ny,nx], stop=fit['message'],
                  gradient_inf=np.max(np.abs(fit['final_gradient'])), protocol='fixed axial consistent mass')
    np.savez(output/'fields.npz', x=model.x, bar_E=bar_E, bar_u=bar_u, plane_E=plane_E,
             plane_u=plane_u, obs=obs, area=area)
    with np.load(inputs.with_name('fields.npz')) as reference:
        _fixed_bar_metrics(output, record, reference['E_reference'], json.loads((asm/'metrics.json').read_text()))
    _plot_fixed_bar(output)


def _plane_profile(field, mode):
    if mode == 'centerline':
        return _midline(field, field.shape)
    return np.trapezoid(field, axis=0)/(len(field)-1)


def _fixed_bar_metrics(output, record, reference, metrics):
    from .results_io import interval_modulus_mean

    with np.load(output/'fields.npz') as data:
        x, obs, area = data['x'], data['obs'], data['area']
        ny, nx = data['plane_E'].shape
        plane = _plane_profile(data['plane_E'], record['observation_mode'])
        bar = data['bar_E']
        displacements = dict(bar1d=data['bar_u'], plane2d=data['plane_u'])
    def center(u):
        return _midline(u, (ny, nx))

    scale = np.sqrt(np.average(obs**2, weights=area))
    profile = pd.DataFrame(dict(x_mm=x, u_DIC_mm=center(obs)))
    regional = pd.DataFrame()
    edges = np.r_[0., x[-1]/2 + np.arange(-40., 41., 16.), x[-1]]
    labels = np.searchsorted(edges[1:-1], x)
    calibration = np.array([reference[0, labels == i][0] for i in range(7)])
    np.testing.assert_allclose(reference, np.tile(calibration[labels], (ny, 1)))
    regional['x_left_mm'], regional['x_right_mm'] = edges[:-1], edges[1:]
    regional['calibration_mean_E_MPa'] = calibration
    for method, values in [('bar1d', bar), ('plane2d', plane)]:
        means = np.array([interval_modulus_mean(x, values, l, r) for l, r in zip(edges[:-1], edges[1:])])
        differences = 100*np.abs(means/calibration-1)
        regional[method+'_mean_E_MPa'] = means
        regional[method+'_absolute_reference_difference_percent'] = differences
        u = displacements[method]
        bar_mode = method == 'bar1d'
        profile['u_inverse_mm' if bar_mode else 'u_plane2d_mm'] = center(u)
        profile['relative_error_percent' if bar_mode else 'plane2d_relative_error_percent'] = 100*np.abs(center(u-obs))/scale
        record[method] = dict(regional_percent=differences.mean(),
                              centerline_percent=100*np.sqrt(np.average(center(u-obs)**2, weights=area.reshape(ny,nx).sum(axis=0)))/scale,
                              axial_percent=100*np.sqrt(np.average((u-obs)**2, weights=area))/scale)
    if record['observation_mode'] == 'fullpoint':
        np.testing.assert_allclose(means, metrics['adjoint_regional']['mean_E_MPa'])
    np.testing.assert_allclose(record['plane2d']['axial_percent'], metrics['adjoint_direct_metrics']['component_percent'][0])
    regional.to_csv(output/'regional.csv', index=False)
    profile.to_csv(output/'profile.csv', index=False)
    (output/'run_metadata.json').write_text(json.dumps(json_value(record), indent=2), encoding='utf-8')
    print(record['gamma'], record['bar1d'], record['plane2d'])


def _plot_fixed_bar(output):
    from .results_io import _plot_dimension_comparison

    regional = pd.read_csv(output/'regional.csv')
    profile = pd.read_csv(output/'profile.csv')
    with np.load(output/'fields.npz') as data:
        mode = json.loads((output/'run_metadata.json').read_text()).get('observation_mode', 'fullpoint')
        mean = _plane_profile(data['plane_E'], mode)
        _plot_dimension_comparison(output/f'bar1d_plane2d_{mode}_comparison', data['x'], data['bar_E'],
                                   data['x'], mean, regional, pd.DataFrame(), profile, regional)
