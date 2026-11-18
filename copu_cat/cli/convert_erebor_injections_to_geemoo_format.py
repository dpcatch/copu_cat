"""
Convert an Erebor-style injection catalog (structured .npy, ecliptic sky coordinates) into the
global-fit (geemoo) catalog format of gb_catalog.h5, so that the rest of the workflow
(copu-cat-convert-injections, copu-cat-snr --catalog) runs unchanged.

Input: a structured .npy with fields
    Name, Amplitude, EclipticLatitude, EclipticLongitude, Frequency, FrequencyDerivative,
    FrequencySecondDerivative, Inclination, InitialPhase, Polarization, snr2
e.g. iteratively_resolved_gbs_075yrs_snr7.npy.

Output: a pandas HDF5 table (key 'cat') with the columns of gb_catalog.h5:
    Amplitude, Frequency, FrequencyDerivative, RightAscension, Declination, Inclination,
    Polarization, InitialPhase, snr, bayes_factor, origin, confidence, ID

Conversions:
- sky position: ecliptic (lon, lat) -> ICRS (RA, Dec), with astropy's BarycentricTrueEcliptic frame
  (reproduces the RA/Dec of gb_catalog.h5 for the sources the two catalogs share to ~1e-10 arcsec);
- polarization: measured from ecliptic north in the input and from celestial north in the output,
  so it is rotated by the angle between the two at the source position (position angle of the
  ecliptic north pole, east of celestial north); agrees with gb_catalog.h5 to ~3e-4 rad; wrapped to
  [0, pi) (the waveform has period pi in the polarization);
- snr = sqrt(snr2) (snr2 is the squared SNR: the file is cut at snr2 >= 49, i.e. SNR >= 7);
- ID = Name without the 'source_' prefix (the IDs of gb_catalog.h5, so existing results still match);
- FrequencySecondDerivative is dropped (the geemoo format has none; a warning is printed if it is
  not zero);
- bayes_factor = 1, origin = '', confidence = 0, as in gb_catalog.h5. The index is the row number
  in the input file.

Usage:
    copu-cat-convert-erebor-injections-to-geemoo-format \\
        mojito/data/erebor/iteratively_resolved_gbs_075yrs_snr7.npy \\
        mojito/data/erebor/iteratively_resolved_gbs_075yrs_snr7_gb_catalog.h5
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord, BarycentricTrueEcliptic

GEEMOO_COLUMNS = ['Amplitude', 'Frequency', 'FrequencyDerivative', 'RightAscension', 'Declination',
                  'Inclination', 'Polarization', 'InitialPhase', 'snr', 'bayes_factor', 'origin',
                  'confidence', 'ID']
REQUIRED_FIELDS = ['Name', 'Amplitude', 'EclipticLatitude', 'EclipticLongitude', 'Frequency',
                   'FrequencyDerivative', 'Inclination', 'InitialPhase', 'Polarization', 'snr2']


def ecliptic_to_icrs(lon, lat, polarization):
    """(RA, Dec, polarization w.r.t. celestial north) from ecliptic lon, lat and polarization (rad)."""
    src = SkyCoord(lon=np.asarray(lon) * u.rad, lat=np.asarray(lat) * u.rad, frame=BarycentricTrueEcliptic)
    icrs = src.icrs
    ecliptic_pole = SkyCoord(lon=0 * u.rad, lat=90 * u.deg, frame=BarycentricTrueEcliptic).icrs
    eta = icrs.position_angle(ecliptic_pole).rad        # celestial north -> ecliptic north, east of north
    psi = np.mod(np.asarray(polarization) + eta, np.pi)
    return icrs.ra.rad, icrs.dec.rad, psi


def convert(samples: np.ndarray) -> pd.DataFrame:
    missing = [f for f in REQUIRED_FIELDS if f not in (samples.dtype.names or ())]
    if missing:
        raise KeyError(f'input is missing fields {missing}; has {samples.dtype.names}')
    src = pd.DataFrame({n: samples[n] for n in samples.dtype.names})
    if 'FrequencySecondDerivative' in src and np.any(src['FrequencySecondDerivative'] != 0):
        print('WARNING: FrequencySecondDerivative is not zero for some sources; it is dropped')
    ra, dec, psi = ecliptic_to_icrs(src['EclipticLongitude'], src['EclipticLatitude'], src['Polarization'])
    names = src['Name'].astype(str)
    cat = pd.DataFrame({
        'Amplitude': src['Amplitude'].astype(float),
        'Frequency': src['Frequency'].astype(float),
        'FrequencyDerivative': src['FrequencyDerivative'].astype(float),
        'RightAscension': ra,
        'Declination': dec,
        'Inclination': src['Inclination'].astype(float),
        'Polarization': psi,
        'InitialPhase': src['InitialPhase'].astype(float),
        'snr': np.sqrt(src['snr2'].astype(float)),
        'bayes_factor': 1.0,
        'origin': '',
        'confidence': 0.0,
        'ID': names.str.removeprefix('source_'),
    })[GEEMOO_COLUMNS]
    if not cat['ID'].is_unique:
        raise ValueError('IDs are not unique')
    return cat


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('catalog', help='Erebor-style injection catalog (.npy), e.g. iteratively_resolved_gbs_075yrs_snr7.npy')
    ap.add_argument('out', nargs='?', default=None,
                    help='output .h5 (default: next to the input, <name>_gb_catalog.h5)')
    args = ap.parse_args(argv)

    inp = Path(args.catalog)
    out = Path(args.out) if args.out else inp.with_name(inp.stem + '_gb_catalog.h5')
    cat = convert(np.load(inp, allow_pickle=True))
    cat.to_hdf(out, key='cat', mode='w')
    print(f'Wrote {len(cat)} injections to {out} (key "cat"); '
          f'SNR {cat.snr.min():.2f}-{cat.snr.max():.1f}, '
          f'frequency {cat.Frequency.min():.3e}-{cat.Frequency.max():.3e} Hz')


if __name__ == '__main__':
    main()
