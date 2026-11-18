"""
Build the fiducial injection catalog: all injected galactic binaries of a dataset, with SNRs from one
fiducial noise model, so that every global fit is scored against the same expected catalog.

Two steps, around `copu-cat-snr` (which needs the global-fit packages):

    # 1. global-fit-format catalog of the binaries worth an SNR: the catalog the GBconfusion run
    #    started from (its population + the verification binaries), preselected with GBconfusion's SNR
    copu-cat-build-fiducial-catalog from-gbconfusion mojito/data/gbconfusion_mojito_light_nosmooth \\
        mojito/data/fiducial/injections_all_gb_catalog.h5 --injections mojito/catalog_gb_mojito-light.h5 \\
        --population mojito/catalogue_dwds_with_interaction_no_cut.h5 --preselect-snr 3
    #    (or `prepare <catalog.h5> <out.h5> [--preselect sources_snr.h5]` for any injection catalog)
    # 2. their SNRs with the fiducial PSD
    copu-cat-snr injections --catalog mojito/data/fiducial/injections_all_gb_catalog.h5 \\
        --data-dir mojito/data/fiducial --noise-model psd-file \\
        --psd-file mojito/data/gbconfusion_mojito_light_nosmooth/psd.npz \\
        --out mojito/data/fiducial/injections_all_snr_fiducial.csv
    # 3. keep SNR >= --snr-floor; the `snr` column becomes the fiducial SNR
    copu-cat-build-fiducial-catalog finalize mojito/data/fiducial/injections_all_gb_catalog.h5 \\
        mojito/data/fiducial/injections_all_snr_fiducial.csv \\
        mojito/data/fiducial/fiducial_gb_catalog.h5 --snr-floor 5

The floor (default 5) is lower than the completeness threshold (7, set in the notebooks) so that a
recovered source of a true binary just below threshold is matched rather than counted as impure.

Input catalog: pandas HDF5 (key 'cat') with Frequency, FrequencyDerivative, Amplitude,
RightAscension, Declination, Polarization, Inclination, InitialPhase, snr, ID (e.g.
catalog_gb_mojito-light.h5). The output has the columns of the global-fit gb_catalog.h5
(bayes_factor, origin, confidence added as in that file).

Preselection (optional): a table (key 'cat') with ID and snr columns, e.g. GBconfusion's
sources_snr.h5; injections with preselect snr < --preselect-snr, or absent from it, are left out.
For mojito light, the GBconfusion SNR is ~1.1x the copu-cat-snr value with a +-10% scatter, so a
preselection at 3 keeps everything that can reach a floor of 5.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

GF_COLUMNS = ['Amplitude', 'Frequency', 'FrequencyDerivative', 'RightAscension', 'Declination',
              'Inclination', 'Polarization', 'InitialPhase', 'snr', 'bayes_factor', 'origin',
              'confidence', 'ID']


def to_gf_format(cat: pd.DataFrame) -> pd.DataFrame:
    out = cat.copy()
    out['ID'] = out['ID'].astype(str)
    for col, default in [('bayes_factor', 1.0), ('origin', ''), ('confidence', 0.0)]:
        if col not in out:
            out[col] = default
    missing = set(GF_COLUMNS) - set(out.columns)
    if missing:
        raise KeyError(f'catalog is missing columns {missing}')
    if not out['ID'].is_unique:
        raise ValueError('injection IDs are not unique')
    return out[GF_COLUMNS]


def prepare(args):
    cat = pd.read_hdf(args.catalog, args.key)
    n_all = len(cat)
    if args.preselect:
        pre = pd.read_hdf(args.preselect, 'cat')
        pre = pre[pre['ID'].astype(str) != ''].assign(ID=lambda d: d['ID'].astype(str)).set_index('ID')['snr']
        keep = cat['ID'].astype(str).map(pre) >= args.preselect_snr
        cat = cat[keep.to_numpy()]
        print(f'preselection: {len(cat)} of {n_all} injections with {args.preselect} snr >= {args.preselect_snr}')
    out = to_gf_format(cat)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_hdf(args.out, key='cat', mode='w')
    print(f'wrote {len(out)} injections to {args.out}')


def from_gbconfusion(args):
    """
    The catalog a GBconfusion run started from: its population plus the injected verification
    binaries, i.e. every row of the run's sources_snr.h5 (the binaries GBconfusion gave a waveform,
    population rows with snr_preselection and the verification binaries, population_row = -1).
    Binaries injected in the dataset keep their injection ID and parameters (identical to the
    population's for the population rows); the others get ID 'pop<population_row>' and the
    population's parameters (EquatorialLongitude/Latitude = RightAscension/Declination).
    """
    run = Path(args.run)
    src = pd.read_hdf(run / 'sources_snr.h5', 'cat')
    src['ID'] = src['ID'].astype(str)
    n_all = len(src)
    if args.preselect_snr is not None:
        src = src[src['snr'] >= args.preselect_snr]
        print(f'preselection: {len(src)} of {n_all} GBconfusion binaries with GBconfusion snr >= {args.preselect_snr}')
    inj = pd.read_hdf(args.injections, 'cat')
    inj['ID'] = inj['ID'].astype(str)
    inj = inj.set_index('ID')

    injected = src[src['ID'] != '']
    missing = set(injected['ID']) - set(inj.index)
    if missing:
        raise KeyError(f'{len(missing)} injected GBconfusion binaries not in {args.injections}, e.g. {sorted(missing)[:3]}')
    parts = [inj.loc[injected['ID']].reset_index()]

    others = src[(src['ID'] == '') & (src['population_row'] >= 0)].sort_values('population_row')
    if len(others):
        import h5py
        rows = others['population_row'].to_numpy(int)
        cols = {'Amplitude': 'Amplitude', 'Frequency': 'Frequency', 'FrequencyDerivative': 'FrequencyDerivative',
                'RightAscension': 'EquatorialLongitude', 'Declination': 'EquatorialLatitude',
                'Inclination': 'Inclination', 'Polarization': 'Polarization', 'InitialPhase': 'InitialPhase'}
        with h5py.File(args.population, 'r') as fh:
            pop = pd.DataFrame({k: np.asarray(fh[v][rows]).reshape(len(rows)) for k, v in cols.items()})
        pop['snr'] = others['snr'].to_numpy()
        pop['ID'] = [f'pop{r}' for r in rows]
        parts.append(pop)
    if (src['ID'] == '').sum() != len(others):
        raise ValueError('a GBconfusion binary has neither an injection ID nor a population row')
    out = to_gf_format(pd.concat(parts, ignore_index=True))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_hdf(args.out, key='cat', mode='w')
    print(f'wrote {len(out)} binaries to {args.out}: {len(injected)} injected '
          f'({int((injected["population_row"] < 0).sum())} verification binaries), {len(others)} not injected')


def finalize(args):
    cat = pd.read_hdf(args.catalog, 'cat')
    snr = pd.read_csv(args.snr, dtype={'Name': str}).set_index('Name')['SNR']
    cat = cat.assign(snr=cat['ID'].astype(str).map(snr))
    if cat['snr'].isna().any():
        raise KeyError(f"{int(cat['snr'].isna().sum())} injections have no SNR in {args.snr}")
    out = cat[cat['snr'] >= args.snr_floor]
    if args.no_vbs:
        # verification binaries carry their catalogue names (e.g. HMCnc); population binaries are
        # numbered (injection IDs) or 'pop<row>'
        ids = out['ID'].astype(str)
        vb = ~(ids.str.isdigit() | ids.str.startswith('pop'))
        print(f'leaving out {int(vb.sum())} verification binaries')
        out = out[~vb]
    out.to_hdf(args.out, key='cat', mode='w')
    print(f'wrote {len(out)} injections with fiducial SNR >= {args.snr_floor} to {args.out} '
          f'({int((out.snr >= 7).sum())} with SNR >= 7)')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='step', required=True)
    p = sub.add_parser('prepare', help='global-fit-format catalog of the injections to compute SNRs for')
    p.add_argument('catalog', help='full injection catalog, e.g. catalog_gb_mojito-light.h5')
    p.add_argument('out', help='output .h5 (key cat)')
    p.add_argument('--key', default='cat')
    p.add_argument('--preselect', default=None, help="table (key 'cat') with ID, snr for a cheap preselection")
    p.add_argument('--preselect-snr', type=float, default=3.0)
    g = sub.add_parser('from-gbconfusion', help='the catalog a GBconfusion run started from (population + verification binaries)')
    g.add_argument('run', help='GBconfusion run folder (with sources_snr.h5), e.g. mojito/data/gbconfusion_mojito_light_nosmooth')
    g.add_argument('out', help='output .h5 (key cat)')
    g.add_argument('--injections', required=True,
                   help="the run's injection catalog (run_config.json 'injections'), e.g. mojito/catalog_gb_mojito-light.h5")
    g.add_argument('--population', required=True,
                   help="the run's population (run_config.json 'population'), e.g. mojito/catalogue_dwds_with_interaction_no_cut.h5")
    g.add_argument('--preselect-snr', type=float, default=3.0,
                   help='keep binaries with GBconfusion snr >= this (default 3; 0 keeps every binary with a waveform)')
    f = sub.add_parser('finalize', help='set snr to the fiducial SNR and keep SNR >= --snr-floor')
    f.add_argument('catalog', help='output of prepare')
    f.add_argument('snr', help='copu-cat-snr injections output (Name, SNR) with the fiducial PSD')
    f.add_argument('out', help='fiducial catalog .h5 (key cat), input of copu-cat-convert-injections')
    f.add_argument('--snr-floor', type=float, default=5.0)
    f.add_argument('--no-vbs', action='store_true',
                   help='leave out the verification binaries (for fits that do not search for them, e.g. GLASS fits them separately)')
    args = ap.parse_args(argv)
    {'prepare': prepare, 'from-gbconfusion': from_gbconfusion, 'finalize': finalize}[args.step](args)


if __name__ == '__main__':
    main()
