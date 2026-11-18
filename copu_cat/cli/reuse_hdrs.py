"""
Reuse HDRs already computed for the same posteriors against another injection catalog.

The HDRs of a (posterior, injection) pair depend only on the posterior samples and the injection's
parameters, not on which other injections are candidates. So when the same posteriors are matched
against a new catalog (e.g. the fiducial one), every source whose candidates were all already
evaluated, with the same parameters, can take its old rows; only the others need copu-cat-hdrs.

For each posterior of <data-dir> (with candidates from copu-cat-find-candidates):
  - all candidates found in <from>/hdrs.feather with matching parameters -> write
    <data-dir>/hdrs/hdrs_<Name>.feather from those rows, with SNR set to the new catalog's SNR;
  - otherwise -> listed in <data-dir>/hdrs_to_compute.txt; `copu-cat-hdrs --data-dir <data-dir>`
    computes exactly these (it skips sources that already have a file).

The posterior samples must be the same in both data directories (e.g. posterior_chains/ is a link
to the other one). Reconverting the posteriors (e.g. with a new --t-ref) invalidates the old HDRs.

Usage:
    copu-cat-reuse-hdrs --from mojito/data/erebor_0626_30T020420 --data-dir mojito/data/erebor_0626_30T020420_fiducial
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from copu_cat import config

# parameters that enter the HDRs and must agree (relative tolerance; frequencies of the same source
# differ at the 1e-8 level between catalogs written at slightly different reference times)
CHECK = {'Frequency': 1e-7, 'Frequency Derivative': 1e-6, 'Amplitude': 1e-9, 'Inclination': 1e-9,
         'RA': 1e-9, 'Dec': 1e-9}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--from', dest='src', required=True, help='data directory with the existing hdrs.feather')
    ap.add_argument('--data-dir', default=None, help='data directory to fill (default: $COPU_CAT_DATA_DIR or ./data)')
    args = ap.parse_args(argv)
    src, dst = Path(args.src), config.get_data_dir(args.data_dir)

    old = pd.read_feather(src / 'hdrs.feather').set_index(['Name', 'Candidate'])
    old_inj = pd.read_feather(src / 'injection_set' / 'injections.feather').set_index('Name')
    new_inj = pd.read_feather(dst / 'injection_set' / 'injections.feather').set_index('Name')
    shared = new_inj.index.intersection(old_inj.index)
    same = np.ones(len(shared), bool)
    for p, tol in CHECK.items():
        a, b = new_inj.loc[shared, p].to_numpy(), old_inj.loc[shared, p].to_numpy()
        same &= np.abs(a - b) <= tol * np.maximum(np.abs(b), 1e-300)
    reusable_inj = set(shared[same])
    print(f'{len(shared)} injections in both catalogs, {len(reusable_inj)} with the same parameters')

    out_dir = config.hdr_dir(dst)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = pd.read_csv(dst / 'candidate_counts.csv')
    reused, todo = 0, []
    for name in tqdm(counts.loc[counts['n_candidates'] > 0, 'Name']):
        fp = out_dir / f'hdrs_{name}.feather'
        if fp.exists():
            continue
        cand = pd.read_feather(config.injection_matches_dir(dst) / f'{name}_injections.feather')['Name']
        keys = list(zip([name] * len(cand), cand))
        if all(c in reusable_inj for c in cand) and all(k in old.index for k in keys):
            rows = old.loc[keys].reset_index()
            rows['SNR'] = rows['Candidate'].map(new_inj['SNR']).to_numpy()
            rows.to_feather(fp)
            reused += 1
        else:
            todo.append(name)
    (dst / 'hdrs_to_compute.txt').write_text('\n'.join(todo) + ('\n' if todo else ''))
    print(f'reused HDRs for {reused} sources; {len(todo)} sources need copu-cat-hdrs '
          f'(listed in {dst / "hdrs_to_compute.txt"})')


if __name__ == '__main__':
    main()
