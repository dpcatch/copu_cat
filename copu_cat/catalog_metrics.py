"""
Purity and completeness of the recovered catalog (paper, Sec. III A and III D).

purity       : per recovered source (posterior), 1 if it was assigned an injection by the
               one-to-one assignment, else 0 (a false positive, or its injections were all
               taken by other sources). Binned in the RECOVERED median frequency and catalog SNR.
completeness : per injection, 1 if it was assigned to a recovered source, else 0.
               Binned in the INJECTED frequency and SNR.
In each bin the colour is the mean of that 0/1 flag, i.e. the fraction.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

from copu_cat import config
from copu_cat.config import BINARY_PARAMETERS as binary_parameters


def posterior_medians(names=None, posterior_dir=None, cache: str | Path | None = None,
                      data_dir=None) -> pd.DataFrame:
    """
    Median of every binary parameter for each posterior: one row per Name.
    posterior_dir defaults to the posterior_chains folder of the data directory.
    With `cache`, the table is read from that feather file if it exists and is newer than every
    posterior file (so reconverted posteriors are never paired with stale medians), else computed
    and saved.
    """
    if posterior_dir is None:
        posterior_dir = config.posterior_dir(data_dir)
    if (cache is not None and Path(cache).exists() and Path(cache).stat().st_mtime >=
            max((f.stat().st_mtime for f in Path(posterior_dir).glob('*_posterior.feather')), default=0)):
        med = pd.read_feather(cache)
        return med if names is None else med[med['Name'].isin(names)].reset_index(drop=True)
    posterior_dir = Path(posterior_dir)
    if names is None:
        names = sorted(f.name.removesuffix('_posterior.feather') for f in posterior_dir.glob('*_posterior.feather'))
    rows = []
    for name in tqdm(names):
        df = pd.read_feather(posterior_dir / f'{name}_posterior.feather')
        rows.append({'Name': name, **df[binary_parameters].median().to_dict()})
    med = pd.DataFrame(rows)
    if cache is not None:
        med.to_feather(cache)
    return med


def fraction_map(values: pd.DataFrame, x: str, y: str, flag: str, xedges, yedges):
    """Counts and mean of the 0/1 column `flag` in each (x, y) bin. Returns (fraction, counts)."""
    counts, _, _ = np.histogram2d(values[x], values[y], bins=[xedges, yedges])
    hits, _, _ = np.histogram2d(values[x], values[y], bins=[xedges, yedges],
                                weights=values[flag].astype(float))
    with np.errstate(invalid='ignore', divide='ignore'):
        frac = hits / counts
    return np.ma.masked_where(counts == 0, frac), counts


def purity(post_summary: pd.DataFrame) -> float:
    return float(post_summary['assigned_injection'].notna().mean())


def completeness(inj_summary: pd.DataFrame) -> float:
    return float(inj_summary['assigned_posterior'].notna().mean())


def score_catalog(hdrs: pd.DataFrame, injections: pd.DataFrame, posteriors: pd.DataFrame,
                  injection_snr: pd.Series, posterior_snr: pd.Series, threshold: float = 0.99,
                  criterion: str = '6d', assignment: str = 'max_snr', snr_threshold: float = 7.0):
    """
    Matching, one-to-one assignment and per-source summaries with a given set of SNRs.

    injection_snr / posterior_snr: Series indexed by Name. They replace the SNRs stored in `hdrs`,
    `injections` and `posteriors`, set the greedy order of the 'max_snr' assignment, and the
    binning. Injections with SNR >= snr_threshold form the expected catalog (`expected` column;
    completeness is computed over these). All injections can be matched, so a recovered source of
    a true binary below threshold still counts as pure.

    assignment: 'max_snr', 'min_hdr' or 'unique' (assignment.assign_one_to_one; 'unique' pairs a
    posterior only if its credible region contains a single injection).

    Returns (match_table, injection_summary, posterior_summary); the summaries have boolean
    `assigned` columns, the match table an `ambiguous` column (posterior with > 1 matched injection).
    """
    from copu_cat.assignment import build_match_table, assign_one_to_one, injection_summary, posterior_summary
    for label, snr, names in [('injection', injection_snr, injections['Name']),
                              ('posterior', posterior_snr, posteriors['Name'])]:
        missing = set(names) - set(snr.dropna().index)
        if missing:
            raise KeyError(f'no {label} SNR for {len(missing)} sources, e.g. {sorted(missing)[:3]}')
    h = hdrs.assign(SNR=hdrs['Candidate'].map(injection_snr))
    table = build_match_table(h, threshold=threshold, criterion=criterion)
    n_matched = table[table['matched']].groupby('Name').size()
    table['ambiguous'] = table['Name'].map(n_matched).fillna(0).astype(int) > 1
    table = assign_one_to_one(table, method=assignment, cost='6D HDR', posterior_snr=posterior_snr)
    inj = injection_summary(table, injections.assign(SNR=injections['Name'].map(injection_snr)))
    post = posterior_summary(table, posteriors.assign(SNR=posteriors['Name'].map(posterior_snr)))
    inj['assigned'] = inj['assigned_posterior'].notna()
    post['assigned'] = post['assigned_injection'].notna()
    inj['expected'] = inj['SNR'] >= snr_threshold
    return table, inj, post


def score_summary(inj_summary: pd.DataFrame, post_summary: pd.DataFrame, snr_threshold: float = 7.0) -> pd.Series:
    """Completeness over the expected injections (SNR >= snr_threshold) and purity over all recovered
    sources (and over those with catalog SNR >= snr_threshold)."""
    e = inj_summary[inj_summary['SNR'] >= snr_threshold]
    loud = post_summary[post_summary['SNR'] >= snr_threshold]
    return pd.Series({
        f'expected injections (SNR >= {snr_threshold:g})': len(e),
        'expected and assigned': int(e['assigned'].sum()),
        'completeness': e['assigned'].mean(),
        'recovered sources': len(post_summary),
        'purity': post_summary['assigned'].mean(),
        f'recovered sources with SNR >= {snr_threshold:g}': len(loud),
        f'purity (SNR >= {snr_threshold:g})': loud['assigned'].mean(),
        f'assigned injections with SNR < {snr_threshold:g}': int((inj_summary['assigned'] & (inj_summary['SNR'] < snr_threshold)).sum()),
    })
