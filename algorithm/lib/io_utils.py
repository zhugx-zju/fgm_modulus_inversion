from pathlib import Path
import csv
from itertools import islice

import numpy as np
import pandas as pd


RAW_COLUMN_NAMES = [
    "Type",
    "X",
    "Y",
    "Z",
    "DX",
    "DY",
    "DZ",
    "Disp_Combined",
    "EXX",
    "EYY",
    "EXY",
    "E1",
    "E2",
    "grid_row",
    "grid_col",
]

COLUMN_NAMES = RAW_COLUMN_NAMES[1:]


def read_dic_csv(file_path: Path) -> pd.DataFrame:
    """Read row/col-first UTF-8 exports or legacy 2D/3D DIC tables strictly."""
    with Path(file_path).open('rb') as stream:
        first_line = stream.readline().decode('utf-8-sig', errors='replace')
    if first_line.startswith('项目,'):
        with Path(file_path).open(encoding='utf-8-sig', newline='') as stream:
            header = next(islice(csv.reader(stream), 3, None), [])
            if header[:6] != ['row', 'col', 'X（mm）', 'Y（mm）', 'DX（mm）', 'DY（mm）']:
                raise ValueError(f'{file_path}: unexpected grid or displacement columns')
        columns = ['grid_row', 'grid_col', 'X', 'Y', 'DX', 'DY']
        data = pd.read_csv(file_path, skiprows=4, header=None, encoding='utf-8-sig',
                           usecols=range(len(columns)))
        data.columns = columns
        return data.apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan)
    with Path(file_path).open(encoding='gb18030', newline='') as stream:
        reader = csv.reader(stream)
        next(reader)
        first = next(reader)
    names_2d = ['Type', 'X', 'Y', 'DX', 'DY', 'Disp_Combined',
                'EXX', 'EYY', 'EXY', 'grid_row', 'grid_col']
    if len(first) == len(names_2d):
        names = names_2d
    elif len(first) == len(RAW_COLUMN_NAMES):
        names = RAW_COLUMN_NAMES
    else:
        raise ValueError(f'{file_path}: unsupported DIC record width {len(first)}')
    df = pd.read_csv(
        file_path,
        header=None,
        skiprows=1,
        names=names,
        encoding="gb18030",
        engine="python",
        index_col=False,
        on_bad_lines="error",
    )
    extracted = df[names[1:]].apply(pd.to_numeric, errors='raise')
    return extracted.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)


def remove_duplicate_grid_points(df: pd.DataFrame) -> pd.DataFrame:
    """Reject conflicting repeated points before keeping one row per grid ID."""
    keys = ['grid_row', 'grid_col']
    repeated = df[df.duplicated(keys, keep=False)]
    if not repeated.empty:
        columns = [c for c in ('X', 'Y', 'DX', 'DY') if c in df]
        variation = repeated.groupby(keys)[columns].nunique(dropna=False)
        if np.any(variation.to_numpy() > 1):
            raise ValueError('Repeated DIC grid IDs contain inconsistent coordinates/displacements')
    return df.drop_duplicates(keys).copy()


