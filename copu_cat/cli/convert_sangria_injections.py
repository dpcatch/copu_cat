"""
Extract the Galactic-binary injections of an LDC2a Sangria data file (LDC2_sangria_training_v2.h5)
into the global-fit (geemoo) catalog format of gb_catalog.h5, so that the rest of the workflow
(copu-cat-convert-injections, copu-cat-snr --catalog) runs unchanged.

Input: the Sangria HDF5 file, groups sky/dgb/cat (detached WD binaries), sky/igb/cat (interacting /
AM CVn binaries) and sky/vgb/cat (verification binaries); LDC parameter names, ecliptic sky (SSB).

Output: a pandas HDF5 table (key 'cat', PyTables 'table' format, written in chunks) with the
columns of gb_catalog.h5
    Amplitude, Frequency, FrequencyDerivative, RightAscension, Declination, Inclination,
    Polarization, InitialPhase, snr, bayes_factor, origin, confidence, ID
plus the original Sangria columns, kept for waveform rendering (fastGB takes ecliptic angles)
and for tracing back to the Sangria file:
    EclipticLatitude, EclipticLongitude, PolarizationEcliptic, population, Name, sangria_index

Conversions:
- sky position and polarization: ecliptic -> ICRS as in convert_erebor_injections_to_geemoo_format
  (RA/Dec, polarization measured from celestial north, wrapped to [0, pi));
  PolarizationEcliptic keeps the Sangria value;
- ID = '<population>_<Sangria Name>' (dgb and igb Names overlap: both use integers);
  Name = the Sangria Name as a string; sangria_index = row in sky/<population>/cat;
- snr = NaN: Sangria has no SNR labels (fill them in later, e.g. from GBconfusion);
- bayes_factor = 1, origin = '', confidence = 0, as in gb_catalog.h5.

Usage:
    copu-cat-convert-sangria-injections LDC2_sangria_training_v2.h5 sangria_gb_catalog.h5
    copu-cat-convert-sangria-injections LDC2_sangria_training_v2.h5 out.h5 --f-min 0.9e-3 --f-max 6.1e-3
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from copu_cat.cli.convert_erebor_injections_to_geemoo_format import GEEMOO_COLUMNS, ecliptic_to_icrs

POPULATIONS = ('dgb', 'igb', 'vgb')
EXTRA_COLUMNS = ['EclipticLatitude', 'EclipticLongitude', 'PolarizationEcliptic', 'population', 'Name',
                 'sangria_index']
STRING_SIZES = {'ID': 24, 'Name': 16, 'population': 3, 'origin': 1}


def convert_chunk(rows: np.ndarray, population: str, index: np.ndarray) -> pd.DataFrame:
    names = rows['Name']
    names = np.char.decode(names, 'utf-8') if names.dtype.kind == 'S' else names.astype(str)
    ra, dec, psi = ecliptic_to_icrs(rows['EclipticLongitude'], rows['EclipticLatitude'], rows['Polarization'])
    cat = pd.DataFrame({
        'Amplitude': rows['Amplitude'].astype(float),
        'Frequency': rows['Frequency'].astype(float),
        'FrequencyDerivative': rows['FrequencyDerivative'].astype(float),
        'RightAscension': ra,
        'Declination': dec,
        'Inclination': rows['Inclination'].astype(float),
        'Polarization': psi,
        'InitialPhase': rows['InitialPhase'].astype(float),
        'snr': np.nan,
        'bayes_factor': 1.0,
        'origin': '',
        'confidence': 0.0,
        'ID': np.char.add(f'{population}_', names),
        'EclipticLatitude': rows['EclipticLatitude'].astype(float),
        'EclipticLongitude': rows['EclipticLongitude'].astype(float),
        'PolarizationEcliptic': rows['Polarization'].astype(float),
        'population': population,
        'Name': names,
        'sangria_index': index.astype(np.int64),
    })
    return cat[GEEMOO_COLUMNS + EXTRA_COLUMNS]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sangria', help='Sangria data file, e.g. LDC2_sangria_training_v2.h5')
    ap.add_argument('out', nargs='?', default=None, help='output .h5 (default: <sangria dir>/sangria_gb_catalog.h5)')
    ap.add_argument('--populations', nargs='+', default=list(POPULATIONS), choices=POPULATIONS)
    ap.add_argument('--f-min', type=float, default=0.0, help='keep Frequency >= f_min [Hz]')
    ap.add_argument('--f-max', type=float, default=np.inf, help='keep Frequency < f_max [Hz]')
    ap.add_argument('--chunk', type=int, default=500_000, help='rows read and converted at a time')
    args = ap.parse_args(argv)

    out = Path(args.out) if args.out else Path(args.sangria).with_name('sangria_gb_catalog.h5')
    n_written = {}
    with h5py.File(args.sangria, 'r') as f, pd.HDFStore(out, mode='w', complevel=5, complib='blosc') as store:
        for pop in args.populations:
            ds = f[f'sky/{pop}/cat']
            n = ds.shape[0]
            n_written[pop] = 0
            for start in range(0, n, args.chunk):
                rows = ds[start:start + args.chunk]
                rows = rows[:, 0] if rows.ndim == 2 else rows
                index = np.arange(start, start + len(rows))
                keep = (rows['Frequency'] >= args.f_min) & (rows['Frequency'] < args.f_max)
                if not keep.any():
                    continue
                cat = convert_chunk(rows[keep], pop, index[keep])
                cat.index = pd.RangeIndex(sum(n_written.values()), sum(n_written.values()) + len(cat))
                store.append('cat', cat, format='table', min_itemsize=STRING_SIZES, index=False)
                n_written[pop] += len(cat)
                print(f'{pop}: {min(start + args.chunk, n)}/{n} read, {n_written[pop]} kept', flush=True)
    total = sum(n_written.values())
    print(f'Wrote {total} injections to {out} (key "cat"): ' + ', '.join(f'{k} {v}' for k, v in n_written.items()))


if __name__ == '__main__':
    main()
