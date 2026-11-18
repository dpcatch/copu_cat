"""
Step 2 (Erebor training release): convert the GB posteriors of the Erebor Sangria training-data
release (erebor_training_catalogs_v<version>/) into one feather file per recovered source, in the
same format as `copu-cat-convert-posteriors`, so that steps 3-6 and the notebooks run unchanged.

This is a different layout from the mojito submissions read by `copu-cat-convert-erebor-posteriors`.

Input: the release folder, containing
    <prefix>_gb_main_chain_file.h5        pandas table 'detections', one row per candidate source
                                          (index = Erebor name, e.g. TRAINING_EREBOR_GB_2024_4_20_00000000),
                                          columns Confidence, SNR, Group ID, Parent, 'chain file', point estimate
    <prefix>_gb_all_chain_file_<k>.h5     pandas tables '<Erebor name>_chain', one per source: the samples
                                          in which the source is present (Confidence = n_samples / n_total),
                                          LDC parameter names, ecliptic sky (Ecliptic Longitude/Latitude,
                                          Polarization w.r.t. ecliptic north)

Conversions (same as copu-cat-convert-sangria-injections, so posteriors and injections share a frame):
    sky position and polarization: ecliptic -> ICRS (RA/Dec, polarization w.r.t. celestial north,
    wrapped to [0, pi)); initial phase wrapped to [0, 2 pi). The other columns are dropped.

Output:
    <data-dir>/posterior_chains/GF_<i>_posterior.feather   (columns BINARY_PARAMETERS)
    <data-dir>/posterior_index.csv   source_index, Name, erebor_name, chain_file, n_samples,
                                     confidence, snr, group_id, parent

GF_<i> is the row of the source in the detections table (Erebor's name is kept in posterior_index.csv).

Usage:
    copu-cat-convert-erebor-training-posteriors erebor_training_catalogs_v1.0.4 --data-dir erebor_sangria
    copu-cat-convert-erebor-training-posteriors erebor_training_catalogs_v1.0.4 --min-confidence 0.5
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from copu_cat import config
from copu_cat.config import BINARY_PARAMETERS
from copu_cat.inputs import source_name, wrap_angles
from copu_cat.cli.convert_erebor_injections_to_geemoo_format import ecliptic_to_icrs

PASSTHROUGH = {'Frequency': 'Frequency', 'Frequency Derivative': 'Frequency Derivative',
               'Amplitude': 'Amplitude', 'Inclination': 'Inclination', 'Initial Phase': 'Initial Phase'}
SKY = ['Ecliptic Longitude', 'Ecliptic Latitude', 'Polarization']


def find_main_file(release: Path) -> Path:
    """The <prefix>_gb_main_chain_file.h5 of a release folder (or `release` itself if it is that file)."""
    if release.is_file():
        return release
    hits = sorted(release.glob('*_gb_main_chain_file.h5'))
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected exactly one *_gb_main_chain_file.h5 in {release}, "
                                f"found {[h.name for h in hits]}")
    return hits[0]


def read_detections(main_file: Path) -> pd.DataFrame:
    det = pd.read_hdf(main_file, 'detections')
    return det.rename_axis('erebor_name').reset_index()


def chain_to_frame(chain: pd.DataFrame) -> pd.DataFrame:
    """Erebor chain table -> DataFrame with BINARY_PARAMETERS columns (ICRS sky), angles wrapped."""
    missing = (set(PASSTHROUGH) | set(SKY)) - set(chain.columns)
    if missing:
        raise KeyError(f"Erebor chain is missing columns {missing}")
    df = pd.DataFrame({new: chain[old].to_numpy(np.float64) for old, new in PASSTHROUGH.items()})
    ra, dec, psi = ecliptic_to_icrs(*(chain[c].to_numpy(np.float64) for c in SKY))
    df['RA'], df['Dec'], df['Polarization'] = ra, dec, psi
    return wrap_angles(df)[BINARY_PARAMETERS].reset_index(drop=True)


def _n_rows(path: Path):
    """Number of rows of an existing, readable feather file, else None (missing or truncated)."""
    if not path.exists():
        return None
    try:
        return len(pd.read_feather(path, columns=['Frequency']))
    except Exception:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('release', help='Erebor training release folder (or its *_gb_main_chain_file.h5)')
    ap.add_argument('--data-dir', default=None, help='data directory (default: $COPU_CAT_DATA_DIR or ./data)')
    ap.add_argument('--min-confidence', type=float, default=0.0,
                    help='skip sources with Confidence below this (default: keep all)')
    ap.add_argument('--overwrite', action='store_true', help='rewrite posterior files that already exist')
    args = ap.parse_args(argv)

    main_file = find_main_file(Path(args.release))
    det = read_detections(main_file)
    data_dir = config.get_data_dir(args.data_dir)
    out_dir = data_dir / 'posterior_chains'
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, n_skipped = [], 0
    # open each chain file once, in the order of the detections table
    for chain_file, group in det.groupby('chain file', sort=False):
        with pd.HDFStore(main_file.parent / chain_file, 'r') as store:
            for i, r in tqdm(group.iterrows(), total=len(group), desc=Path(chain_file).name):
                if r['Confidence'] < args.min_confidence:
                    n_skipped += 1
                    continue
                name = source_name(i)
                out = out_dir / f"{name}_posterior.feather"
                n = None if args.overwrite else _n_rows(out)
                if n is None:
                    df = chain_to_frame(store[f"/{r['erebor_name']}_chain"])
                    tmp = out.with_suffix('.tmp')
                    df.to_feather(tmp)
                    tmp.replace(out)        # atomic: an interrupted run never leaves a truncated file
                    n = len(df)
                rows.append({'source_index': i, 'Name': name, 'erebor_name': r['erebor_name'],
                             'chain_file': chain_file, 'n_samples': n, 'confidence': r['Confidence'],
                             'snr': r['SNR'], 'group_id': r['Group ID'], 'parent': r['Parent']})

    index = pd.DataFrame(rows).sort_values('source_index')
    index.to_csv(data_dir / 'posterior_index.csv', index=False)
    print(f"Wrote {len(index)} posteriors to {out_dir} "
          f"(samples per source: min {index.n_samples.min()}, median {int(index.n_samples.median())}, "
          f"max {index.n_samples.max()})")
    if n_skipped:
        print(f"Skipped {n_skipped} sources with Confidence < {args.min_confidence}")


if __name__ == '__main__':
    main()
