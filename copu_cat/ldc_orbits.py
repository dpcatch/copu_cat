"""
LDC analytic (equal-armlength) orbits, the orbits LDC2a Sangria was simulated with.

Transcribed from lisa-data-challenge 1.2.5 (ldc/lisa/orbits/lib/orbits.cc, AnalyticOrbits), so that fastgb can render
Sangria signals without installing the LDC package (which needs GSL to build). fastgb uses an orbits object directly
only if 'ldc' appears in its class path (otherwise it treats it as a lisaorbits object), hence this module's name.

With these orbits, fastgb reproduces the Sangria dgb TDI data (summed renders vs data overlap ~0.999); with
lisaorbits.EqualArmlengthOrbits() it does not (~0.4), although single-source SNRs agree to a few per cent.
"""
import numpy as np

AU_IN_M = 149597870700.0
ASTRONOMICAL_YEAR = 365.256363004 * 24 * 3600     # sidereal year J2000 [s] (31558149.7635456)


class AnalyticOrbits:
    """LDC analytic orbits (equal arms, first order in eccentricity)."""

    def __init__(self, arm_length=2.5e9, init_position=0.0, init_rotation=0.0):
        self.arm_length = float(arm_length)
        self.rotation = np.arange(3) * 2 * np.pi / 3 + init_rotation
        self.eccentricity = arm_length / (2 * np.sqrt(3) * AU_IN_M)
        self.init_time = init_position * ASTRONOMICAL_YEAR / (2 * np.pi)

    def compute_position(self, sc, t):
        """Position of spacecraft sc (1, 2 or 3) at times t [s], shape (3, len(t)) [m]."""
        t = np.atleast_1d(np.asarray(t, float))
        a = 2 * np.pi / ASTRONOMICAL_YEAR * (self.init_time + t)
        r, e = self.rotation[sc - 1], self.eccentricity
        x = AU_IN_M * (np.cos(a) + e * (np.sin(a) * np.cos(a) * np.sin(r) - (1 + np.sin(a) ** 2) * np.cos(r)))
        y = AU_IN_M * (np.sin(a) + e * (np.sin(a) * np.cos(a) * np.cos(r) - (1 + np.cos(a) ** 2) * np.sin(r)))
        z = -AU_IN_M * e * np.sqrt(3) * np.cos(a - r)
        return np.vstack([x, y, z])
