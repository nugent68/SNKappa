#!/usr/bin/env python
"""Union3.1 Hubble diagram from the released UNITY light-curve fits.

Input: the per-sample SALT3 fits and host-galaxy masses of Union3.1
(Hoyt et al. 2026, ApJ, 1012, 151), as distributed with UNITY
(github.com/rubind/union3, src/unity/data/resources/supernova_lc_fits;
see data_union3/MANIFEST.txt for the pinned commit). The UNITY 1.8
selection is applied exactly as in unity/data/loaders.py::filter_snia
with the default FilterConfig, which yields the published 2085 SNe.

UNITY does not release per-SN standardized distances (its distance
product is a binned spline), so this script Tripp-standardizes the fits:

    mu_i = mB_i + alpha x1_i - beta c_i - M - gamma p_i

with p_i the probability that the host is more massive than 10^10 Msun,
p = Phi((log M - 10) / sigma_logM), the Union3.1 convention; hosts
without a usable mass are imputed at 10.0 +/- 1.0 dex (p = 0.5), also as
in Union3.1. (alpha, beta, gamma, M) are fit by weighted least squares
against flat LCDM (Om = 0.356 -- the choice is absorbed by the per-z-bin
demeaning applied downstream) with a PER-SAMPLE sigma_int (iterative
variance matching; the 25 source samples are heterogeneous). Per-SN
measurement variance comes from the full mBx1c covariance. MUERR
additionally carries sigma_lens = 0.055 z (matching the DES-SN5YR
convention that downstream scripts assume) and a 300 km/s peculiar-
velocity term. 3.5-sigma outliers are clipped (counted) and the fit
repeated once.

Output: output/union3/union3_hd.csv with DES-compatible columns
(CID, sample, HOST_RA/HOST_DEC, zHD, MU, MUERR, HOST_LOGMASS,
HOST_LOGMASS_ERR, P_HIGH_MASS, PROBIA = 1.0, cluster_targeted flag for
See-Change).

Run: .venv/bin/python scripts/union3_prep.py
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM
from scipy.special import erf

LCFITS = Path("data_union3/union3p1_lc_fits")
WEIRD = LCFITS / "weird_sn.yml"
OUT = Path("output/union3/union3_hd.csv")
OM_FID = 0.356
SIG_LENS = 0.055
SIG_PV_KMS = 300.0
C_KMS = 299792.458
MASS_STEP_AT = 10.0
CLIP_SIGMA = 3.5

# The release stores the right ascension of these six supernovae in
# hours rather than degrees (their declinations and redshifts are
# correct); x15 recovers the published positions.
RA_IN_HOURS = ("2001gn", "2001go", "2001gq", "2001gy", "2001hb", "Mingus")

_COLS = ["name", "survey", "lcfit_passed", "ra", "dec", "z_cmb",
         "z_heliocentric", "mwebv", "mass", "mass_err_lower",
         "mass_err_upper", "color", "color_err", "x1", "x1_err",
         "restframemag_0_b", "restframemag_0_b_err",
         "covrestframemag_0_bx1", "covcolorrestframemag_0_b", "covx1x1",
         "covcolorx1", "covcolorcolor", "firstphase", "lastphase"]


def read_lcfits():
    """All released fits (before selection), one row per supernova."""
    import pyarrow.parquet as pq
    frames = []
    for f in sorted(LCFITS.glob("*.parquet")):
        frames.append(pq.read_table(f, columns=_COLS).to_pandas())
    return pd.concat(frames, ignore_index=True)


def unity_selection(a):
    """UNITY 1.8 imputation + default filters (loaders.py)."""
    a = a.copy()
    fill = a.z_cmb.isna() & (a.z_heliocentric > 0.1)
    a.loc[fill, "z_cmb"] = a.loc[fill, "z_heliocentric"]
    merr = np.sqrt(a.mass_err_lower.abs() * a.mass_err_upper.abs())
    bad = (a.mass.isna() | (a.mass < 1) | merr.isna() | (merr <= 0)
           | ~np.isfinite(merr))
    a["mass"] = np.where(bad, 10.0, a.mass)
    a["mass_err"] = np.where(bad, 1.0, merr)
    weird = [re.sub(r"\s*#.*", "", ln.split("-", 1)[1]).strip()
             for ln in WEIRD.read_text().splitlines()
             if ln.strip().startswith("-")]
    keep = (a.lcfit_passed.fillna(False).astype(bool)
            & a.z_cmb.between(0.01, 3.0)
            & a.restframemag_0_b.between(0, 50)
            & a.color.between(-0.3, 0.3)
            & a.color_err.between(0, 0.2)
            & a.mwebv.between(0, 0.3)
            & (a.firstphase <= 100.0) & (a.lastphase >= -100.0)
            & ~a.name.isin(weird)
            & a.x1_err.notna() & ((a.x1.abs() + a.x1_err) < 5))
    return a[keep].sort_values("name").reset_index(drop=True)


def load_inputs():
    """(DataFrame, [N, 3, 3] mB-x1-c covariance) for the selected SNe."""
    a = unity_selection(read_lcfits())
    ra = a.ra.to_numpy(float).copy()
    hours = a.name.isin(RA_IN_HOURS).to_numpy()
    ra[hours] *= 15.0
    cov = np.empty((len(a), 3, 3))
    cov[:, 0, 0] = a.restframemag_0_b_err ** 2
    cov[:, 1, 1] = a.covx1x1
    cov[:, 2, 2] = a.covcolorcolor
    cov[:, 0, 1] = cov[:, 1, 0] = a.covrestframemag_0_bx1
    cov[:, 0, 2] = cov[:, 2, 0] = a.covcolorrestframemag_0_b
    cov[:, 1, 2] = cov[:, 2, 1] = a.covcolorx1
    p_high = 0.5 * (1.0 + erf((a.mass - MASS_STEP_AT)
                              / (np.sqrt(2.0) * a.mass_err)))
    return pd.DataFrame({
        "CID": a.name, "sample": a.survey,
        "HOST_RA": ra, "HOST_DEC": a.dec.to_numpy(float),
        "zHD": a.z_cmb.to_numpy(float),
        "z_helio": a.z_heliocentric.to_numpy(float),
        "mB": a.restframemag_0_b.to_numpy(float),
        "x1": a.x1.to_numpy(float), "c": a.color.to_numpy(float),
        "HOST_LOGMASS": a.mass.to_numpy(float),
        "HOST_LOGMASS_ERR": a.mass_err.to_numpy(float),
        "P_HIGH_MASS": p_high.to_numpy(float),
    }), cov


def tripp_fit(df, cov, mask):
    """Iterative WLS Tripp fit with per-sample sigma_int.

    Returns (params dict, mu, muerr, resid) over ALL rows (mask selects
    the rows used in the fit)."""
    cosmo = FlatLambdaCDM(H0=70.0, Om0=OM_FID)
    mu_lcdm = cosmo.distmod(df.zHD.to_numpy()).value
    step = df.P_HIGH_MASS.to_numpy()
    x1 = df.x1.to_numpy(); cc = df.c.to_numpy(); mB = df.mB.to_numpy()
    samples = df["sample"].to_numpy()
    sig_pv = (5.0 / np.log(10.0)) * SIG_PV_KMS / (
        C_KMS * df.zHD.to_numpy())

    sig_int = {s: 0.12 for s in np.unique(samples)}
    alpha, beta = 0.14, 3.1
    for _ in range(8):
        sig_meas2 = (cov[:, 0, 0] + alpha**2 * cov[:, 1, 1]
                     + beta**2 * cov[:, 2, 2] + 2 * alpha * cov[:, 0, 1]
                     - 2 * beta * cov[:, 0, 2]
                     - 2 * alpha * beta * cov[:, 1, 2])
        s_int = np.array([sig_int[s] for s in samples])
        var = np.clip(sig_meas2, 1e-4, None) + s_int**2 + sig_pv**2
        w = np.where(mask, 1.0 / var, 0.0)
        # linear WLS: mB - mu_lcdm = -alpha x1 + beta c + M + gamma p
        X = np.column_stack([-x1, cc, np.ones_like(x1), step])
        y = mB - mu_lcdm
        A = X.T @ (X * w[:, None]); b = X.T @ (w * y)
        alpha, beta, M, gamma = np.linalg.solve(A, b)
        resid = y - X @ np.array([alpha, beta, M, gamma])
        # per-sample sigma_int: match unit reduced chi2
        for s in sig_int:
            m = mask & (samples == s)
            if m.sum() < 5:
                sig_int[s] = 0.12
                continue
            excess = np.mean(resid[m]**2 - sig_meas2[m] - sig_pv[m]**2)
            sig_int[s] = float(np.sqrt(np.clip(excess, 0.01**2, 0.35**2)))
    mu = mB + alpha * x1 - beta * cc - M - gamma * step
    muerr = np.sqrt(var + (SIG_LENS * df.zHD.to_numpy())**2)
    params = {"alpha": float(alpha), "beta": float(beta), "M": float(M),
              "gamma_mass_step": float(gamma),
              "sig_int_by_sample": {k: round(v, 3)
                                    for k, v in sig_int.items()}}
    return params, mu, muerr, resid / np.sqrt(var)


def main():
    df, cov = load_inputs()
    print(f"{len(df)} SNe from {df['sample'].nunique()} samples")
    mask = np.ones(len(df), dtype=bool)
    params, mu, muerr, pull = tripp_fit(df, cov, mask)
    clip = np.abs(pull) > CLIP_SIGMA
    print(f"pass 1: alpha={params['alpha']:.3f} beta={params['beta']:.2f} "
          f"gamma={params['gamma_mass_step']:+.3f}; "
          f"clipping {int(clip.sum())} outliers (> {CLIP_SIGMA} sigma)")
    params, mu, muerr, pull = tripp_fit(df, cov, mask & ~clip)
    print(f"pass 2: alpha={params['alpha']:.3f} beta={params['beta']:.2f} "
          f"gamma={params['gamma_mass_step']:+.3f}")

    out = df[["CID", "sample", "HOST_RA", "HOST_DEC", "zHD",
              "HOST_LOGMASS", "HOST_LOGMASS_ERR", "P_HIGH_MASS"]].copy()
    out["MU"] = mu
    out["MUERR"] = muerr
    out["PROBIA"] = 1.0
    out["clipped"] = clip
    out["cluster_targeted"] = df["sample"] == "SuzukiRubin"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    import json
    Path("output/union3/tripp_params.json").write_text(
        json.dumps(params, indent=2))
    hr = mu - FlatLambdaCDM(H0=70, Om0=OM_FID).distmod(
        out.zHD.to_numpy()).value
    keep = ~clip & (out.zHD > 0.1)
    print(f"usable (z>0.1, unclipped): {int(keep.sum())}; "
          f"HR rms = {hr[keep].std():.3f} mag; "
          f"median MUERR = {np.median(muerr[keep]):.3f}")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
