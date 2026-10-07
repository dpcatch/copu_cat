"""
Point-to-point waveform-based comparison of catalog entries with injections.

Each (entry, injection) pair is compared through the noise-weighted inner product of their fastgb waveforms
(TDI 1.5, A and E channels):

    <a|b> = 4/T sum_k [ conj(a_A,k) b_A,k / S_A(f_k) + conj(a_E,k) b_E,k / S_E(f_k) ]

From <s|s>, <i|i> and the complex <s|i> of a pair (all returned by pair_products):

    overlap          |<s|i>| / sqrt(<s|s><i|i>)                     maximised over a global phase (maximize_phase=True)
                     Re<s|i> / sqrt(<s|s><i|i>)                     plain (maximize_phase=False)
    scaled error     <s - i|s - i> / sqrt(<s|s><i|i>)               Strub et al. 2024 (arXiv:2403.15318), Eq. 11;
                                                                    no phase maximisation, as in the paper
    chi2 distance    min_phi || s - e^{i phi} i ||^2 = <s|s> + <i|i> - 2|<s|i>|
                     (the Fisher distance in the linear regime; ~ chi2 with 7 degrees of freedom for a correct best fit)

Parameters use the LDC names with ecliptic angles (see PARAMS); the polarization must be the ecliptic one.
Waveforms use the LDC analytic orbits by default (copu_cat.ldc_orbits), which is what Sangria was simulated with.

Typical use:

    gb = make_fastgb(T_obs=31_104_000.0)
    inv_psd = inverse_psd(f_grid, S)                     # or inverse_psd(f_grid, S_A, S_E)
    pairs = pair_products(entries, injections, gb, inv_psd, window=1e-6)
    pairs = add_match_statistics(pairs)                 # overlap, overlap_plain, scaled_error, chi2, rho
"""
import numpy as np
import pandas as pd
from fastgb import fastgb

from copu_cat.ldc_orbits import AnalyticOrbits

PARAMS = ['Frequency', 'FrequencyDerivative', 'Amplitude', 'EclipticLatitude', 'EclipticLongitude',
          'Polarization', 'Inclination', 'InitialPhase']
TDI_GENERATIONS = (1.5, 2.0)


def _tdi2(tdi) -> bool:
    """fastgb's tdi2 flag for TDI generation `tdi` (1.5 or 2.0; numbers or strings)."""
    try:
        tdi = float(tdi)
    except (TypeError, ValueError):
        tdi = None
    if tdi not in TDI_GENERATIONS:
        raise ValueError(f'tdi must be one of {TDI_GENERATIONS}')
    return tdi == 2.0


def make_fastgb(T_obs: float, delta_t: float = 5.0, n_bins: int = 128, orbits=None):
    """fastgb generator for an observation of T_obs seconds; n_bins frequency bins (of 1/T_obs) per waveform.
    orbits: default LDC analytic orbits (arm length 2.5e9 m, initial position and rotation 0)."""
    return fastgb.FastGB(delta_t=delta_t, T=T_obs, N=n_bins, orbits=orbits or AnalyticOrbits())


def render(df: pd.DataFrame, gb, batch: int = 20000, dtype=complex, tdi=1.5):
    """A, E (n, n_bins) and kmin (n,) for the rows of df (columns PARAMS), in TDI generation `tdi` (1.5 or 2.0).
    Bin j of row r is frequency (kmin[r] + j) / T."""
    tdi2 = _tdi2(tdi)
    p = df[PARAMS].to_numpy(float)
    A = np.empty((len(p), gb.N), dtype); E = np.empty_like(A); k = np.empty(len(p), np.int64)
    for s in range(0, len(p), batch):
        X, Y, Z, kmin = gb.get_fd_tdixyz(p[s:s + batch], tdi2=tdi2)
        A[s:s + batch], E[s:s + batch] = (Z - X) / np.sqrt(2), (X - 2 * Y + Z) / np.sqrt(6)
        k[s:s + batch] = kmin
    return A, E, k


def inverse_psd(f_grid, S_A, S_E=None):
    """Callable k -> (1/S_A, 1/S_E) at frequency bins k (integer multiples of the grid spacing).
    f_grid: uniform frequency grid of the PSD(s), spacing 1/T_obs; S_E defaults to S_A (A = E)."""
    f_grid = np.asarray(f_grid)
    k0 = int(round(f_grid[0] / (f_grid[1] - f_grid[0])))
    inv_A = 1.0 / np.asarray(S_A, float)
    inv_E = inv_A if S_E is None else 1.0 / np.asarray(S_E, float)
    last = len(inv_A) - 1

    def at(k):
        i = np.clip(np.asarray(k) - k0, 0, last)
        return inv_A[i], inv_E[i]
    return at


def optimal_snr(A, E, k, inv_psd, T_obs: float):
    """sqrt(<h|h>) of each rendered waveform (rows of A, E with first bins k)."""
    wA, wE = inv_psd(k[:, None] + np.arange(A.shape[1])[None, :])
    return np.sqrt(4 / T_obs * (np.abs(A) ** 2 * wA + np.abs(E) ** 2 * wE).sum(axis=1))


def inner_products(Ai, Ei, ki, Aj, Ej, kj, inv_psd, T_obs: float):
    """One waveform i (Ai, Ei: (n,), first bin ki) against waveforms j (Aj, Ej: (m, n), first bins kj).
    Returns <i|i> (float), <j|j> (m,) and the complex <i|j> (m,). Only bins where both are non-zero contribute."""
    n = Ai.shape[0]
    wA, wE = inv_psd(ki + np.arange(-n, 2 * n))                 # 1/S on a 3n-bin grid; i sits in [n, 2n)
    a = np.zeros(3 * n, complex); e = np.zeros(3 * n, complex)
    a[n:2 * n], e[n:2 * n] = Ai, Ei
    cols = n + (kj - ki)[:, None] + np.arange(n)[None, :]        # bins of j on that grid
    ok = (cols >= 0) & (cols < 3 * n)
    cols = np.clip(cols, 0, 3 * n - 1)
    wjA, wjE = np.where(ok, wA[cols], 0.0), np.where(ok, wE[cols], 0.0)
    c = 4.0 / T_obs
    ii = c * np.sum(np.abs(Ai) ** 2 * wA[n:2 * n] + np.abs(Ei) ** 2 * wE[n:2 * n])
    jj = c * np.sum(np.abs(Aj) ** 2 * wjA + np.abs(Ej) ** 2 * wjE, axis=1)
    ij = c * np.sum(np.conj(a[cols]) * Aj * wjA + np.conj(e[cols]) * Ej * wjE, axis=1)
    return ii, jj, ij


def candidates_in_window(entry_freq, injection_freq, window: float):
    """For each entry frequency, the indices (positions in injection_freq) of injections within +-window [Hz]."""
    injection_freq = np.asarray(injection_freq)
    order = np.argsort(injection_freq)
    f_sorted = injection_freq[order]
    lo = np.searchsorted(f_sorted, np.asarray(entry_freq) - window)
    hi = np.searchsorted(f_sorted, np.asarray(entry_freq) + window)
    return [order[a:b] for a, b in zip(lo, hi)]


def pair_products(entries: pd.DataFrame, injections: pd.DataFrame, gb, inv_psd, window: float = 1e-6,
                  tdi=1.5) -> pd.DataFrame:
    """
    Inner products of every entry with every injection within +-window of its frequency.

    tdi: TDI generation of the waveforms (1.5 or 2.0); inv_psd must be for the same generation.

    entries, injections: tables with the PARAMS columns (ecliptic polarization). Rows are identified by position.
    Returns one row per pair: entry, inj (positions), snr2_entry = <s|s>, snr2_inj = <i|i>, ip = <s|i> (complex).
    """
    _tdi2(tdi)                                                   # validate before any work
    candidates = candidates_in_window(entries['Frequency'], injections['Frequency'], window)
    used = np.unique(np.concatenate(candidates)) if len(candidates) else np.array([], int)
    Ai, Ei, ki = render(injections.iloc[used], gb, tdi=tdi)
    row_of = np.full(len(injections), -1); row_of[used] = np.arange(len(used))
    As, Es, ks = render(entries, gb, tdi=tdi)
    parts = []
    for s, cand in enumerate(candidates):
        if len(cand):
            r = row_of[cand]
            ii, jj, ij = inner_products(As[s], Es[s], ks[s], Ai[r], Ei[r], ki[r], inv_psd, gb.T)
            parts.append(pd.DataFrame({'entry': s, 'inj': cand, 'snr2_entry': ii, 'snr2_inj': jj, 'ip': ij}))
    cols = ['entry', 'inj', 'snr2_entry', 'snr2_inj', 'ip']
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def overlap(snr2_a, snr2_b, ip, maximize_phase: bool = True):
    """Normalised overlap from <a|a>, <b|b> and the complex <a|b>; |<a|b>| if maximize_phase, else Re<a|b>."""
    num = np.abs(ip) if maximize_phase else np.real(ip)
    return num / np.sqrt(np.asarray(snr2_a) * np.asarray(snr2_b))


def scaled_error(snr2_a, snr2_b, ip):
    """Scaled error of Strub et al. 2024 (arXiv:2403.15318), Eq. 11: <a - b|a - b> / sqrt(<a|a><b|b>)
    (no phase maximisation). Equals (rho_a - rho_b)^2 / (rho_a rho_b) + 2 (1 - plain overlap); they match at < 0.3."""
    return (np.asarray(snr2_a) + np.asarray(snr2_b) - 2 * np.real(ip)) / np.sqrt(np.asarray(snr2_a) * np.asarray(snr2_b))


def chi2_distance(snr2_a, snr2_b, ip, maximize_phase: bool = True):
    """Noise-weighted squared distance ||a - b||^2, minimised over a global phase of b if maximize_phase."""
    num = np.abs(ip) if maximize_phase else np.real(ip)
    return np.asarray(snr2_a) + np.asarray(snr2_b) - 2 * num


def add_match_statistics(pairs: pd.DataFrame) -> pd.DataFrame:
    """Copy of pair_products' output with rho (injection SNR), overlap (phase-maximised), overlap_plain,
    chi2 (phase-maximised) and scaled_error columns."""
    out = pairs.copy()
    a, b, ip = out['snr2_entry'].to_numpy(), out['snr2_inj'].to_numpy(), out['ip'].to_numpy()
    out['rho'] = np.sqrt(b)
    out['overlap'] = overlap(a, b, ip)
    out['overlap_plain'] = overlap(a, b, ip, maximize_phase=False)
    out['chi2'] = chi2_distance(a, b, ip)
    out['scaled_error'] = scaled_error(a, b, ip)
    return out
