"""Manufacturing coordinates and post-processing regions (mm)."""
import numpy as np
import pandas as pd

def spatial_calibration_regions(x, calibration, manufacturing_edges, registration):
    """Map declared manufacturing intervals by a length-preserving relation."""
    x, edges = np.asarray(x, dtype=float), np.asarray(manufacturing_edges, dtype=float)
    if (x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or np.any(np.diff(x) <= 0)
            or edges.shape != (len(calibration)+1,) or not np.isfinite(edges).all()
            or np.any(np.diff(edges) <= 0)):
        raise ValueError('Ascending inverse positions and one manufacturing edge per calibration region are required')
    sign = registration['material_x_sign']
    if sign not in (-1, 1):
        raise ValueError('Declare material_x_sign=+1/-1 from specimen orientation, never from inverse E')
    mode = registration['mode']
    if mode == 'roi_center_assumed':
        offset = -sign*(x[0]+x[-1])/2
        interpretation = 'Assumed alignment: ROI center equals manufacturing center; not measured registration.'
    elif mode == 'anchor':
        anchor, material = registration['roi_x_anchor_mm'], registration['manufacturing_anchor_mm']
        if not np.isfinite([anchor, material]).all():
            raise ValueError('Registration anchor coordinates must be finite (mm)')
        offset = material-sign*anchor
        interpretation = 'Declared physical anchor; provenance is recorded in the registration note.'
    else:
        raise ValueError('Calibration registration must be roi_center_assumed or anchor')
    if not str(registration.get('note', '')).strip():
        raise ValueError('Record the orientation/location basis in the calibration registration note')
    material_range = np.sort(sign*x[[0, -1]]+offset)
    if material_range[0] < edges[0]-1e-9 or material_range[1] > edges[-1]+1e-9:
        raise ValueError('Inverse ROI extends beyond declared manufacturing support; no extrapolation or rescaling')
    records = []
    for index, record in enumerate(calibration.to_dict(orient='records')):
        left, right = np.sort((edges[index:index+2]-offset)/sign)
        left, right = max(float(left), x[0]), min(float(right), x[-1])
        if right > left:
            records.append(dict(infill_percent=record['infill_percent'], x_left_mm=left, x_right_mm=right,
                calibration_E_MPa=record['mean_E_MPa'], calibration_sd_MPa=record['sd_E_MPa'],
                calibration_n=record['n'], calibration_batch=record['batch']))
    regions = pd.DataFrame(records).sort_values('x_left_mm').reset_index(drop=True)
    if regions.empty or not np.isclose((regions.x_right_mm-regions.x_left_mm).sum(), x[-1]-x[0], rtol=1e-12, atol=1e-10):
        raise ValueError('Calibration regions must cover the complete inverse ROI')
    return regions, dict(mode=mode, material_x_sign=sign, manufacturing_offset_mm=float(offset),
        manufacturing_roi_mm=material_range.tolist(), interpretation=interpretation, note=registration['note'])
