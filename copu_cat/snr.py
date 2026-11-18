"""
SNR of galactic binaries,

    SNR^2 = 4 df sum_f (|A|^2 + |E|^2) / <S_A>

with the JaxGB waveform and <S_A> the A-channel noise PSD averaged over the waveform's band
(as globalfit.gb.tools.compute_snr).

Typical use:

    orbits = default_orbits()
    wf = waveform(orbits=orbits)                          # JaxGB, gee_moo run window, TDI 2
    psd = geemoo_psd('noise_samples_0.h5', orbits=orbits, duration=[RUN_T0, RUN_END])
    rho = snr(GBGenerator.load_catalog('gb_catalog.h5'), wf, psd)

The waveform and the noise must use the same orbits and observation window.
"""

import json
import logging
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

from globalfit.noise.generator import NoiseGenerator, DEF_NOISE_GRID
from globalfit.noise.model_sgwb import Backgrounds
from globalfit.gb.generator import GBGenerator
import typed_lisa_toolkit as tlt


logger = logging.getLogger('copu_cat.snr')

# Fixed (not sampled) instrument-noise levels: NoiseSGWBBlock default config and
# lisa_gf_noise.gee_moo.DEFAULT_CONFIG agree on these.
FIXED_NOISE_PARS = {'oms_asd': 1.5e-11, 'oms_fknee': 0.002,
                    'tm_asd': 3e-15, 'tm_fknee': 0.0004, 'tm_fbreak': 8e-3}

# Observation window of the run (lisa_gf_noise.gee_moo.DEFAULT_CONFIG and the noise metadata in
# geemoo-global-fit/scripts/geemoo_to_l3c.py).
RUN_T0, RUN_END = 97729939.827664, 121057939.827664
RUN_DURATION = RUN_END - RUN_T0


# copu_cat column names -> global-fit catalog column names (as in gb_catalog.h5)
TO_GF_COLUMNS = {'Frequency': 'Frequency', 'Amplitude': 'Amplitude', 'Inclination': 'Inclination',
                 'Initial Phase': 'InitialPhase', 'Dec': 'Declination', 'RA': 'RightAscension',
                 'Polarization': 'Polarization', 'Frequency Derivative': 'FrequencyDerivative'}

# Erebor noise posterior column -> NoiseModelErebor parameter (in the order set_sensitivity_matrix takes
# them: Soms, Sa, spline knot positions, spline knot amplitudes, Amp, alpha, f_1, kn, f_2).
EREBOR_NOISE_PARAMS = ['S_oms', 'S_tm', None, None, 'galactic_amplitude', 'galactic_spectral_index',
                       'galactic_freq_1', 'galactic_knee_frequency', 'galactic_freq_2']


def default_orbits():
    """orbits.h5 shipped with lisa_gf_noise (what gee_moo uses by default), or None."""
    try:
        import lisa_gf_noise
        fp = Path(lisa_gf_noise.__file__).parent / 'orbits.h5'
        return str(fp) if fp.exists() else None
    except ImportError:
        return None


def tobs2fgrid(tobs, dt):
    """Frequency grid, as globalfit.tools.make_tdi.tobs2fgrid. Copied here because importing
    globalfit.tools.make_tdi also imports the MBHB code (jaxmbhb), which the SNR doesn't need."""
    return np.fft.rfftfreq(int(tobs / dt), d=dt)


# WAVEFORM

def waveform(t0=RUN_T0, duration=RUN_DURATION, orbits=None, tdi_generation=2.0, tbin=5, bsize=512):
    """JaxGB fast waveform generator (tbin and bsize as cut_gbcat_by_snr.py)."""
    return GBGenerator(dt=tbin, fgrid=tobs2fgrid(duration, tbin), itime=t0,
                       orbits=orbits, tdi_generation=tdi_generation).get_fast_waveform(bsize)


# NOISE

def load_noise(noise_samples=None, noise_pars=None, statistic='median', orbits=None,
               tdi_generation=2.0, duration=None):
    """Backgrounds noise model, either from a global-fit noise file or from noise posterior samples."""
    gen = NoiseGenerator(fgrid=DEF_NOISE_GRID, orbits=orbits, tdi_generation=tdi_generation)
    if noise_pars is not None:
        logger.info('Noise model from %s', noise_pars)
        return gen.noise_model(fn=noise_pars, duration=duration)
    with h5py.File(noise_samples, 'r') as fh:
        p = fh['0/p'][:]
        ll = fh['0/ll'][:].ravel()
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in fh['0/p'].attrs['pnames']]
    values = np.median(p, axis=0) if statistic == 'median' else p[np.argmax(ll)]
    pars = dict(FIXED_NOISE_PARS, **dict(zip(names, values)))
    missing = set(Backgrounds.PARAM_NAMES) - set(pars)
    if missing:
        raise KeyError(f'noise parameters missing: {missing}')
    logger.info('Noise model Backgrounds with %s', {k: float(v) for k, v in pars.items()})
    return gen.noise_model(model=Backgrounds, pars=pars, duration=duration)


def _loglog_interp(grid, values, strict):
    """f -> values(f), interpolated in log-log on grid. Outside the grid: raise if strict,
    else take the value at the nearest edge."""
    logf, logs = np.log(grid), np.log(values)

    def psd(f):
        f = np.asarray(f)
        if strict and (f.min() < grid[0] or f.max() > grid[-1]):
            raise ValueError(f'frequencies outside the noise grid [{grid[0]:.3g}, {grid[-1]:.3g}] Hz')
        return np.exp(np.interp(np.log(f), logf, logs))
    return psd

def exact_psd(noise):
    """A-channel PSD f -> S_A(f), evaluating the full noise model at every call (slow)."""
    return lambda f: np.asarray(noise.psd(channel='A', grid=np.asarray(f)))

def make_psd_interpolator(noise):
    """A-channel PSD f -> S_A(f), evaluated once on DEF_NOISE_GRID and interpolated in log-log.
    Outside the grid it takes the value at the nearest edge."""
    return _loglog_interp(DEF_NOISE_GRID, np.asarray(noise.psd(grid=DEF_NOISE_GRID, channel='A')), strict=False)


def geemoo_psd(noise_samples=None, noise_pars=None, statistic='median', orbits=None,
               tdi_generation=2.0, duration=None, exact=False):
    """A-channel PSD f -> S_A(f) of the geemoo Backgrounds noise model (arguments as load_noise)."""
    noise = load_noise(noise_samples, noise_pars, statistic, orbits=orbits,
                       tdi_generation=tdi_generation, duration=duration)
    return exact_psd(noise) if exact else make_psd_interpolator(noise)


def erebor_files(run):
    """global_metadata.json, noise posterior and GB summary file of an Erebor submission folder."""
    run = Path(run)
    if not run.is_dir():
        raise FileNotFoundError(f'Erebor run folder {run} does not exist (relative paths are taken from '
                                f'the current directory, {Path.cwd()})')
    noise_post = sorted(run.glob('*_NOISE_posteriordir/*.h5'))
    gb = sorted(run.glob('*_GB.h5'))
    if len(noise_post) != 1 or len(gb) != 1:
        raise FileNotFoundError(f'Expected one noise posterior and one *_GB.h5 in {run}, '
                                f'found {noise_post} and {gb}')
    return run / 'global_metadata.json', noise_post[0], gb[0]

def erebor_time_window(run):
    """(t0, duration) of the GB waveform model of an Erebor run."""
    _, _, gb = erebor_files(run)
    with h5py.File(gb, 'r') as fh:
        cfg = json.loads(fh.attrs['waveform_model_config'])
    return cfg['init_kwargs']['t0'], cfg['runtime_kwargs']['T']


def erebor_psd(run, orbits_file, statistic='median', n_grid=2000):
    """A-channel PSD f -> S_A(f) of the Erebor noise model of a run (log-log interpolation
    inside the model's frequency range; raises outside it)."""
    from lisa_gf_noise.erebor import NoiseModelErebor
    from typed_lisa_toolkit.shop.conversions import get_xyz2aet_matrix
    metadata, noise_post, _ = erebor_files(run)
    with h5py.File(noise_post, 'r') as fh:
        post = fh['noise/posterior'][:]
    if statistic == 'median':
        point = {n: float(np.median(post[n])) for n in post.dtype.names}
    else:
        point = {n: float(post[n][np.argmax(post['loglikelihood'])]) for n in post.dtype.names}
    params = [None if n is None else point[n] for n in EREBOR_NOISE_PARAMS]
    logger.info('Erebor noise model (%s of %s): %s', statistic, noise_post.name,
                {n: point[n] for n in EREBOR_NOISE_PARAMS if n is not None})

    with open(metadata) as fh:
        dom = json.load(fh)['domain_metadata']['kwargs']
    fmin, fmax = dom['min_freq'], dom['max_freq']
    grid = np.logspace(np.log10(fmin), np.log10(fmax), n_grid)[1:-1]   # strictly inside the domain
    model = NoiseModelErebor(params, freqs=grid, times=np.array([0.0]),
                             metadata_file=str(metadata), orbits_file=str(orbits_file))
    sdm_xyz = np.asarray(model.sdm[:, 0])                      # (n_freq, 3, 3)
    m = np.asarray(get_xyz2aet_matrix(np))
    psd_a = np.einsum('i,fij,j->f', m[0], sdm_xyz, m[0]).real  # S_AA = m_A S m_A^T (m real)
    if not np.all(psd_a > 0):
        raise ValueError('Erebor A-channel PSD is not positive everywhere on the grid')
    return _loglog_interp(grid, psd_a, strict=True)


# SNR

def snr_of(src, wf, psd):
    """SNR of one source (a catalog record) for waveform generator wf.
    psd: f -> S_A(f); S_E is assumed equal to S_A."""
    aet = tlt.shop.xyz2aet(wf.get_tdi_repr(src))
    noise_fact = np.mean(psd(np.asarray(aet.frequencies)))
    A, E = aet['A'], aet['E']
    return float(np.sqrt(4 * aet.df * np.sum((A.abs() * A.abs() + E.abs() * E.abs()).entries) / noise_fact))

def snr(sources, wf, psd):
    """SNR of each source of a catalog record array (e.g. GBGenerator.load_catalog or to_records)."""
    return np.array([snr_of(src, wf, psd) for src in tqdm(sources, desc='SNR')])


# RECOVERED SOURCES

def circular_mean(x):
    return np.mod(np.angle(np.mean(np.exp(1j * x))), 2 * np.pi)


def posterior_catalog(template_catalog, posterior_dir, n_samples=0, seed=0):
    """
    One global-fit style catalog row per recovered source, at its posterior point estimate
    (median of each parameter, circular mean of RA). With n_samples > 0, also n_samples random
    posterior draws per source (to get the median SNR over the posterior, as in the paper).
    Rows are tagged with Name and draw (-1 = point estimate).
    """
    template = pd.read_hdf(template_catalog, 'cat').iloc[:0]
    rng = np.random.default_rng(seed)
    rows = []
    files = sorted(Path(posterior_dir).glob('*_posterior.feather'))
    for fp in tqdm(files, desc='posteriors'):
        name = fp.name.removesuffix('_posterior.feather')
        df = pd.read_feather(fp)
        point = df.median()
        point['RA'] = circular_mean(df['RA'].to_numpy())
        draws = [(-1, point)]
        if n_samples:
            idx = rng.choice(len(df), min(n_samples, len(df)), replace=False)
            draws += [(k, df.iloc[i]) for k, i in enumerate(idx)]
        for k, d in draws:
            row = {TO_GF_COLUMNS[c]: float(d[c]) for c in TO_GF_COLUMNS}
            row.update(Name=name, draw=k)
            rows.append(row)
    cat = pd.DataFrame(rows)
    # fill the remaining catalog columns so GBGenerator sees the usual format
    for col in template.columns:
        if col not in cat:
            cat[col] = {'snr': 0.0, 'bayes_factor': 1.0, 'confidence': 0.0}.get(col, '')
    cat['ID'] = cat['Name'] + '_' + cat['draw'].astype(str)
    return cat, list(template.columns)


def to_records(cat, columns):
    """Record array with exactly the catalog columns, as GBGenerator.load_catalog returns it."""
    c = cat[columns].to_records(index=True)
    _dt = [d if d[0] != 'origin' else ('origin', '<U200') for d in c.dtype.descr]
    _dt = [d if d[0] != 'ID' else ('ID', '<U64') for d in _dt]
    return c.astype(_dt)