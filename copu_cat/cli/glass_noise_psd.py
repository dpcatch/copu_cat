"""
A-channel noise PSD of a GLASS submission, tabulated for `copu-cat-snr --noise-model psd-file`.

Use the residual PSD for the SNRs (`--psd-keys f_residual,psd_residual`): the approximation of GLASS's
noise model below (`--psd-keys f,psd`) does not reproduce it under ~4 mHz (up to ~60x higher; still
2-3x with a TDI-2 factor on the foreground term), see notebooks/noise_residuals_glass.ipynb.

GLASS's noise model (lisa-analysis-tools dev stack: CompositeSensitivityBackend with
UnequalArmInstrumentNoise + HyperbolicTangentGalacticForeground, GalForTimeModulation, TDI 2) is not
in the installed lisatools. This approximates it with what is installed:
  - instrument: lisatools A2TDISens (equal arms, TDI 2) with the sampled Soms_d, Sa_a (ASDs, squared
    here into the PSD levels LISAModel takes);
  - foreground: lisatools HyperbolicTangentGalacticForeground with the sampled amp, f_k, alpha, f_1,
    f_2, through A2TDISens's stochastic transfer function;
  - the time modulation of the foreground and the unequal arms are ignored.
The PSD is evaluated for every noise posterior sample (or a random subset, --n-samples) on a
log-spaced grid; copu-cat-snr --psd-keys f,psd uses the per-frequency median over samples (the
foreground parameters are broad and correlated, so the PSD at the median parameters can be far from
the typical PSD; it is saved too, as psd_at_median_params).

For a check, the file also holds an empirical A-channel PSD from the submission's residuals.h5 (data
minus all fitted templates, X, Y, Z on the 1/T_obs grid): 2 |A|^2 / T_obs, running mean over
--residual-bins bins (f_residual, psd_residual). Against the fiducial GBconfusion PSD it is ~0.97-0.98
above 5 mHz and ~0.8-0.9 at 2-3 mHz for GLASS v1.

Output (npz): f, psd (n_samples x n_f), psd_at_median_params, param_names, params,
f_residual, psd_residual.

Usage:
    copu-cat-glass-noise-psd mojito/data/CDL1run1_GLASS_v1_2026-11-05T080343 mojito/data/glass_v1/glass_noise_psd_A.npz
"""
import argparse
from pathlib import Path

import h5py
import numpy as np

PARAMS = ['Soms_d', 'Sa_a', 'galfor_amp', 'galfor_fk', 'galfor_alpha', 'galfor_f_1', 'galfor_f_2']


def noise_samples(run: Path):
    hits = sorted(run.glob('*_noise_posteriordir/*.h5')) + sorted(run.glob('*_NOISE_posteriordir/*.h5'))
    if len(hits) != 1:
        raise FileNotFoundError(f'Expected one noise posterior in {run}, found {hits}')
    with h5py.File(hits[0], 'r') as fh:
        g = fh['noise']
        labels = [s.strip() for s in str(g.attrs['labels']).split(',')]
        p = g['p'][:]
    missing = set(PARAMS) - set(labels)
    if missing:
        raise KeyError(f'noise posterior {hits[0]} lacks {missing} (has {labels})')
    return p[:, [labels.index(n) for n in PARAMS]], hits[0]


_ORBITS = None


def model_psd(f, Soms_d, Sa_a, amp, fk, alpha, f_1, f_2):
    """lisatools A2TDISens (equal arms, TDI 2) + HyperbolicTangentGalacticForeground."""
    global _ORBITS
    try:
        from lisatools.detector import LISAModel, DefaultOrbits
        from lisatools.sensitivity import A2TDISens
        from lisatools.stochastic import HyperbolicTangentGalacticForeground
    except ModuleNotFoundError as err:
        raise ModuleNotFoundError('lisatools comes with the erebor extra: run `uv sync --extra erebor` '
                                  '(a plain `uv sync` removes it)') from err
    if _ORBITS is None:                    # the orbits do not enter the PSD; build them once
        _ORBITS = DefaultOrbits()
    model = LISAModel(Soms_d ** 2, Sa_a ** 2, _ORBITS, 'glass')
    return A2TDISens.get_Sn(f, model=model, stochastic_params=(amp, fk, alpha, f_1, f_2),
                            stochastic_function=HyperbolicTangentGalacticForeground)


def residual_psd(run: Path, n_bins: int):
    with h5py.File(run / 'residuals.h5', 'r') as fh:
        f = fh['frequencies'][:]
        X, Y, Z = fh['residuals'][:]
    T = 1.0 / np.median(np.diff(f))
    p = 2 * np.abs((Z - X) / np.sqrt(2)) ** 2 / T
    k = np.ones(n_bins) / n_bins
    sm = np.convolve(p, k, mode='valid')
    fs = np.convolve(f, k, mode='valid')
    step = max(n_bins // 4, 1)
    return fs[::step], sm[::step]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', help='GLASS submission folder (with *_noise_posteriordir/ and residuals.h5)')
    ap.add_argument('out', help='output .npz')
    ap.add_argument('--n-samples', type=int, default=2000, help='noise samples to evaluate (default 2000; 0 = all)')
    ap.add_argument('--fmin', type=float, default=1e-4)
    ap.add_argument('--fmax', type=float, default=3e-2)
    ap.add_argument('--n-freq', type=int, default=800)
    ap.add_argument('--residual-bins', type=int, default=201)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    run = Path(args.run)

    p, fp = noise_samples(run)
    if args.n_samples and args.n_samples < len(p):
        p = p[np.random.default_rng(args.seed).choice(len(p), args.n_samples, replace=False)]
    f = np.logspace(np.log10(args.fmin), np.log10(args.fmax), args.n_freq)
    psd = np.array([model_psd(f, *row) for row in p])
    psd_med_par = model_psd(f, *np.median(p, axis=0))
    out = dict(f=f, psd=psd, psd_at_median_params=psd_med_par, param_names=np.array(PARAMS), params=p)
    if (run / 'residuals.h5').exists():
        out['f_residual'], out['psd_residual'] = residual_psd(run, args.residual_bins)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    med = np.median(psd, axis=0)
    print(f'wrote {args.out}: PSD of {len(p)} samples of {fp.name} on {len(f)} frequencies; '
          f'median PSD / PSD at median parameters: {np.min(med / psd_med_par):.2f}-{np.max(med / psd_med_par):.2f}')


if __name__ == '__main__':
    main()
