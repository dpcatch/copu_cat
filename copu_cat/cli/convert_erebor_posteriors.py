"""
Step 2 (Erebor and other L3C-format submissions, e.g. GLASS): convert the galactic-binary posteriors
of a global-fit submission into one feather file per recovered source, in the same format as
`copu-cat-convert-posteriors`, so that steps 3-6 and the notebooks run unchanged.

Input: a submission folder (e.g. CDL1run1_erebor_v4_<timestamp>/, CDL1run1_GLASS_v1_<timestamp>/) with
    <prefix>_<TYPE>[_<timestamp>].h5          sources/detection table: source_id, posterior_file,
                                              detection_statistic, quality_flag, ...
    <prefix>_<TYPE>_posteriordir/*.h5         one structured dataset per source (named by source_id) with
                                              columns amplitude, frequency, frequency_dot, initial_phase,
                                              inclination, polarization, right_ascension, declination,
                                              logprior, loglikelihood
where TYPE is the source type (--source-type): GB (default) or VB (verification binaries, e.g. GLASS).
The number of samples differs from source to source. Sky angles are ICRS RA/Dec, the same frame
as the injection catalog.

Output:
    <data-dir>/posterior_chains/GF_<i>_posterior.feather   (columns BINARY_PARAMETERS)
    <data-dir>/posterior_index.csv   source_index, Name, source_id, posterior_file, n_samples,
                                     detection_statistic, quality_flag

<Name> = <prefix>_<i>, i the row of the source in the detection table, prefix GF for GB and VB for
VB (--name-prefix); the submission's own source_id is kept in posterior_index.csv. logprior and
loglikelihood are dropped.

Reference time: the frequencies are given at the start of the waveform model (Erebor:
waveform_model_config init_kwargs t0 in the attributes of <prefix>_GB.h5; GLASS:
waveform_model_config t_init in the <prefix>_GB_<timestamp>.json next to it), which need not be the
reference time of the injection catalog (TimeReferenceSSBFrame). With --t-ref the frequencies are moved to that time,
    f(t_ref) = f(t0) - fdot * (t0 - t_ref),
so that loud, high-fdot sources are compared at the same epoch. The initial phase is NOT moved
(it is not used for matching). For the Mojito-light CDL1run1 v4 runs t0 - t_ref = 1.263e6 s
(~14.6 d) against catalog_gb_mojito-light.h5 (t_ref = 97729090 s); without the shift the loud
sources above ~8 mHz sit 4-30 posterior sigma away from their injection in frequency. GLASS v1 starts
at t_init = 97729089.3 s, 0.7 s from the injections' reference time: no shift needed.

Usage:
    copu-cat-convert-erebor-posteriors mojito/data/erebor/CDL1run1_erebor_v4_2026-06-26T104116 \\
        --data-dir mojito/data/erebor_0626 --t-ref 97729090
    copu-cat-convert-erebor-posteriors mojito/data/CDL1run1_GLASS_v1_2026-11-05T080343 --data-dir mojito/data/glass_v1
"""
import json
import argparse
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm
from copu_cat import config
from copu_cat.config import BINARY_PARAMETERS
from copu_cat.inputs import source_name, wrap_angles

# Erebor column name -> copu_cat column name
COLUMN_MAP = {
    'frequency': 'Frequency',
    'amplitude': 'Amplitude',
    'inclination': 'Inclination',
    'initial_phase': 'Initial Phase',
    'declination': 'Dec',
    'right_ascension': 'RA',
    'polarization': 'Polarization',
    'frequency_dot': 'Frequency Derivative',
}


def _decode(col):
    return col.str.decode('utf8') if col.dtype == object and isinstance(col.iloc[0], bytes) else col


def find_gb_file(run: Path, source_type: str = 'GB') -> Path:
    """The <prefix>_<TYPE>.h5 or <prefix>_<TYPE>_<timestamp>.h5 detection file of a submission folder
    (or `run` itself if it is that file)."""
    if run.is_file():
        return run
    hits = sorted(p for p in set(run.glob(f'*_{source_type}.h5')) | set(run.glob(f'*_{source_type}_*.h5'))
                  if p.is_file())
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected exactly one *_{source_type}[_<timestamp>].h5 in {run}, "
                                f"found {[h.name for h in hits]}")
    return hits[0]


def read_detection_table(gb_file: Path) -> pd.DataFrame:
    with h5py.File(gb_file, 'r') as fh:
        det = pd.DataFrame(fh['sources/detection'][:])
    for c in det.columns:
        det[c] = _decode(det[c])
    return det


def erebor_to_frame(samples: np.ndarray) -> pd.DataFrame:
    """Structured array of Erebor samples -> DataFrame with BINARY_PARAMETERS columns, angles wrapped."""
    missing = set(COLUMN_MAP) - set(samples.dtype.names)
    if missing:
        raise KeyError(f"Erebor posterior is missing columns {missing}")
    df = pd.DataFrame({new: np.asarray(samples[old], dtype=np.float64) for old, new in COLUMN_MAP.items()})
    df['RA'] = np.mod(df['RA'], 2 * np.pi)
    return wrap_angles(df)[BINARY_PARAMETERS]


def waveform_t0(gb_file: Path) -> float:
    """Start time (s) of the waveform model of a submission, at which its frequencies are given:
    init_kwargs t0 in the .h5 attributes (Erebor) or t_init in the .json next to it (GLASS)."""
    with h5py.File(gb_file, 'r') as fh:
        cfg = fh.attrs.get('waveform_model_config')
    if cfg is not None:
        return float(json.loads(cfg)['init_kwargs']['t0'])
    meta = gb_file.with_suffix('.json')
    if meta.exists():
        cfg = json.load(open(meta))['waveform_model_config']
        if 't_init' in cfg:
            return float(cfg['t_init'])
    raise KeyError(f'no waveform start time in {gb_file} or {meta}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', help='Erebor submission folder (or its <prefix>_GB.h5 file)')
    ap.add_argument('--data-dir', default=None, help='data directory (default: $COPU_CAT_DATA_DIR or ./data)')
    ap.add_argument('--min-samples', type=int, default=0,
                    help='skip sources with fewer posterior samples than this (default: keep all)')
    ap.add_argument('--source-type', default='GB', help='source type to convert: GB (default) or VB')
    ap.add_argument('--name-prefix', default=None, help='prefix of the source names (default: GF for GB, else the source type)')
    ap.add_argument('--t-ref', type=float, default=None,
                    help='move the frequencies to this reference time (s), e.g. the TimeReferenceSSBFrame '
                         'of the injection catalog (97729090 for mojito light); default: keep Erebor\'s t0')
    args = ap.parse_args(argv)

    gb_file = find_gb_file(Path(args.run), args.source_type)
    prefix = args.name_prefix or ('GF' if args.source_type == 'GB' else args.source_type)
    dt = 0.0 if args.t_ref is None else waveform_t0(gb_file) - args.t_ref
    if dt:
        print(f"Moving frequencies from Erebor's t0 to t_ref = {args.t_ref}: f -= fdot * {dt:.6g} s")
    det = read_detection_table(gb_file)
    data_dir = config.get_data_dir(args.data_dir)
    out_dir = data_dir / 'posterior_chains'
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, skipped = [], []
    # open each posterior file once, in the order of the detection table
    for post_file, group in det.groupby('posterior_file', sort=False):
        with h5py.File(gb_file.parent / post_file, 'r') as fh:
            for i, r in tqdm(group.iterrows(), total=len(group), desc=Path(post_file).name):
                samples = fh[r['source_id']][:]
                if len(samples) < args.min_samples:
                    skipped.append(r['source_id'])
                    continue
                name = f'{prefix}_{i:05d}'
                df = erebor_to_frame(samples)
                if dt:
                    df['Frequency'] = df['Frequency'] - df['Frequency Derivative'] * dt
                df.to_feather(out_dir / f"{name}_posterior.feather")
                rows.append({'source_index': i, 'Name': name, 'source_id': r['source_id'],
                             'posterior_file': post_file, 'n_samples': len(samples),
                             'detection_statistic': r['detection_statistic'],
                             'quality_flag': r['quality_flag'], 't_shift': dt})

    index = pd.DataFrame(rows).sort_values('source_index')
    index.to_csv(data_dir / 'posterior_index.csv', index=False)
    print(f"Wrote {len(index)} posteriors to {out_dir} "
          f"(samples per source: min {index.n_samples.min()}, median {int(index.n_samples.median())}, "
          f"max {index.n_samples.max()})")
    if skipped:
        print(f"Skipped {len(skipped)} sources with fewer than {args.min_samples} samples")


if __name__ == '__main__':
    main()
