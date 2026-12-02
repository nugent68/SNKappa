"""Tripp standardization: synthetic recovery of (alpha, beta, gamma)
and per-sample sigma_int."""

import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM


def test_tripp_recovers_parameters():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                           / "scripts"))
    from union3_prep import tripp_fit, OM_FID

    rng = np.random.default_rng(42)
    n = 1500
    z = rng.uniform(0.05, 1.0, n)
    x1 = rng.normal(0, 1, n)
    c = rng.normal(0, 0.08, n)
    mass = rng.uniform(8.5, 11.5, n)
    samples = rng.choice(["A", "B"], n)
    a_t, b_t, M_t, g_t = 0.15, 3.0, -19.3, 0.06
    s_int = np.where(samples == "A", 0.08, 0.16)
    cosmo = FlatLambdaCDM(H0=70, Om0=OM_FID)
    sig_m = 0.05
    mB = (cosmo.distmod(z).value - a_t * x1 + b_t * c + M_t
          + g_t * (mass > 10.0)
          + rng.standard_normal(n) * np.hypot(s_int, sig_m))
    cov = np.zeros((n, 3, 3))
    cov[:, 0, 0] = sig_m**2
    cov[:, 1, 1] = 1e-4
    cov[:, 2, 2] = 1e-6

    # the step regressor is the probability of a high-mass host; with
    # exactly known masses it is the sharp step used to build mB
    df = pd.DataFrame({"zHD": z, "x1": x1, "c": c, "mB": mB,
                       "HOST_LOGMASS": mass, "sample": samples,
                       "P_HIGH_MASS": (mass > 10.0).astype(float)})
    params, mu, muerr, pull = tripp_fit(df, cov, np.ones(n, dtype=bool))
    assert abs(params["alpha"] - a_t) < 0.02
    assert abs(params["beta"] - b_t) < 0.15
    assert abs(params["gamma_mass_step"] - g_t) < 0.03
    assert abs(params["sig_int_by_sample"]["A"] - 0.08) < 0.03
    assert abs(params["sig_int_by_sample"]["B"] - 0.16) < 0.03
    # residuals vs LCDM are centered and pulls ~ unit
    hr = mu - cosmo.distmod(z).value
    assert abs(np.mean(hr)) < 0.01
    assert 0.85 < np.std(pull) < 1.15


def test_union31_selection_and_ra_units():
    """The Union3.1 release reproduces the published UNITY 1.8 selection
    (2085 SNe), and the six right ascensions stored in hours are
    converted. Skipped when the (gitignored) release files are absent."""
    import sys
    from pathlib import Path
    import pytest
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                           / "scripts"))
    import union3_prep as up
    if not (up.LCFITS / "SDSS.parquet").exists():
        pytest.skip("Union3.1 light-curve fits not downloaded")
    df, cov = up.load_inputs()
    assert len(df) == 2085 and cov.shape == (2085, 3, 3)
    gn = df[df.CID == "2001gn"].iloc[0]
    assert abs(gn.HOST_RA - 210.50) < 0.01 and abs(gn.HOST_DEC - 5.08) < 0.01
    assert df.P_HIGH_MASS.between(0, 1).all()
    assert (df.HOST_LOGMASS_ERR > 0).all()
