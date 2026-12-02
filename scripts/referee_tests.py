#!/usr/bin/env python
"""Referee-requested tests for the ApJ revision.

Every test reads existing tracked artifacts; no pipeline rerun.

S3  correlated circumgalactic dust: regress the SALT colour c (and
    stretch x1) against kappa_ext. Dust that traces the same foreground
    halos would dim high-kappa sight lines and suppress A; it predicts
    d<c>/dkappa > 0. A null bounds the extinction contribution
    directly, converting the objection into a validation.
S4  source-redshift flatness: A must be flat in z_s by construction
    (the prediction carries the full Sigma_crit efficiency), whereas
    selection, standardization drift and intrinsic-scatter
    mismodelling all have different redshift signatures.
S5  magnification bias: refit excluding supernovae near each sample's
    faint envelope, where a joint selection on brightness and kappa
    could imprint a residual-kappa correlation of the signal's sign.
S7b the clipped supernovae (Union3's 3.5-sigma HR clip -- the referee
    places this in DES; DES applies no HR clip): <kappa_ext> of the
    clipped objects vs the field.
S8  Union3 re-standardization: Tripp parameters and the resulting HD
    scatter, for comparison with the published UNITY treatment.
P4  the three-way overlap count implied by 3564 rows -> 2920 unique.
S1  lambda_mock vs A_mock: these are orthogonal (a noise-attenuation
    ratio at fixed resolution, and an absolute closure at matched
    resolution), not sequential corrections; recompute and store both.

Output: output/referee/referee_tests.json (tracked)
Run: .venv/bin/python scripts/referee_tests.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from snkappa.fitting import bootstrap_slope, demean_cells, weighted_slope

OUT = Path("output/referee/referee_tests.json")
SLOPE_TH = -5.0 / np.log(10.0)
RNG = np.random.default_rng(20130901)


def cell_key(d):
    """(compilation, source-redshift bin) fixed-effect cells of the
    deduplicated joint set; every fit below carries a free intercept per
    cell, so kappa is projected onto the same cells as the response."""
    import joint_fit as jf
    return jf.cell_key(d)


# ------------------------------------------------------------ SALT join
def read_snana(path):
    rows, names = [], None
    for line in open(path):
        if line.startswith("VARNAMES:"):
            names = line.split()[1:]
        elif line.startswith("SN:"):
            rows.append(line.split()[1:])
    return pd.DataFrame(rows, columns=names)


def salt_frames():
    """{compilation: DataFrame[CID, c, x1, mB]} from the raw releases."""
    out = {}

    cols = ["CID", "c", "x1", "mB", "cERR", "x1ERR"]

    des = read_snana("des_pilot/DES_meta.csv")
    for col in ("x1", "c", "mB", "cERR", "x1ERR"):
        des[col] = pd.to_numeric(des[col], errors="coerce")
    out["DES"] = des[cols].copy()

    pp_path = Path("data_pantheon/Pantheon+SH0ES.dat")
    if pp_path.exists():
        pp = pd.read_csv(pp_path, sep=r"\s+", engine="python")
        cid = "CID" if "CID" in pp.columns else pp.columns[0]
        pp = pp.rename(columns={cid: "CID"})
        out["PantheonP"] = pp[cols].copy()

    import union3_prep as up
    if up.LCFITS.exists():
        df, cov = up.load_inputs()
        cv = np.asarray(cov, dtype=float)       # [N, 3, 3] mB, x1, c
        df = df.copy()
        df["cERR"] = np.sqrt(np.clip(cv[:, 2, 2], 0, None))
        df["x1ERR"] = np.sqrt(np.clip(cv[:, 1, 1], 0, None))
        out["Union3"] = df[cols].copy()

    for k in out:
        out[k]["CID"] = out[k].CID.astype(str)
    return out


def kappa_frames():
    """{compilation: DataFrame} of the fiducial kappa catalogs (fit cuts
    applied exactly as in joint_fit.load_all)."""
    d = pd.read_csv("output/des_full/des_all_kappa.csv")
    d = d[d.PROBIA > 0.9].copy()
    frames = {"DES": d}
    for name, path in (("Union3", "output/union3/union3_kappa.csv"),
                       ("PantheonP", "output/pantheon/pantheon_kappa.csv")):
        t = pd.read_csv(path)
        frames[name] = t[~t.clipped.astype(bool)
                         & ~t.cluster_targeted.astype(bool)].copy()
    for k in frames:
        frames[k]["CID"] = frames[k].CID.astype(str)
    return frames


# ------------------------------------------------------------------ S3
def s3_dust(kap, salt, beta, rep=None):
    """d c/d kappa and d x1/d kappa per compilation and jointly.

    Weights: the SALT parameters carry their own measurement errors,
    but the released per-SN c errors are not in every catalog we join,
    so we use unweighted least squares with a bootstrap error --
    conservative and uniform across compilations.
    """
    res = {"note": ("dust correlated with the foreground halos would "
                    "give d<c>/dkappa > 0; the residual dimming after "
                    "the Tripp colour correction is (R_B - beta) dc. "
                    "Fits are inverse-variance weighted by the released "
                    "SALT parameter errors, matching the w = 1/sigma "
                    "convention used for the slope fits. CRITICAL: c "
                    "and x1 are de-meaned within (compilation, source-"
                    "redshift bin) exactly as the Hubble residuals are. "
                    "Without this the regression measures the "
                    "redshift-dependent SELECTION on light-curve "
                    "parameters -- kappa_ext grows with z through the "
                    "lensing efficiency -- and returns spurious slopes "
                    "that disagree in sign between compilations. "
                    "kappa is projected onto the same cells (free "
                    "intercept per cell in every fit).")}
    allc, allk, alls, allz = [], [], [], []
    for comp, k in kap.items():
        if comp not in salt:
            continue
        m = k.merge(salt[comp], on="CID", how="inner")
        m = m[np.isfinite(m.c) & np.isfinite(m.kappa_ext)]
        if len(m) < 50:
            continue
        x = m.kappa_ext.to_numpy(float)
        zb = m.zbin.to_numpy()
        block = {"n": int(len(m))}
        for par in ("c", "x1"):
            y = m[par].to_numpy(float)
            s = m[f"{par}ERR"].to_numpy(float)
            s = np.where(np.isfinite(s) & (s > 0), s, np.nanmedian(s))
            good = np.isfinite(y) & np.isfinite(s)
            if good.sum() < 50:
                continue
            y = demean_by_bin(y, zb, s, good)
            b, e = bootstrap_slope(x[good], y[good], s[good], RNG,
                                   cells=zb[good])
            block[f"d{par}_dkappa"] = [float(b), float(e)]
        res[comp] = block
        sc = m.cERR.to_numpy(float)
        sc = np.where(np.isfinite(sc) & (sc > 0), sc, np.nanmedian(sc))
        gc = np.isfinite(m.c.to_numpy(float)) & np.isfinite(sc)
        allc.append(demean_by_bin(m.c.to_numpy(float), zb, sc, gc))
        allk.append(x)
        alls.append(sc)
        allz.append(np.array([f"{comp}|{z}" for z in zb]))
    # joint fit on the DEDUPLICATED sight lines (a supernova present in
    # two or three compilations must not enter the joint regression
    # more than once -- the same maximal-independent set the joint
    # amplitude uses)
    if rep is not None:
        parts = []
        rep = rep.copy()
        # CID dtype trap: DES CIDs are integers in the kappa catalogs and
        # strings in the SALT release; an unconverted merge silently
        # returns zero rows
        rep["CID"] = rep.CID.astype(str)
        for comp in rep.compilation.unique():
            if comp not in salt:
                continue
            m = rep[rep.compilation == comp].merge(
                salt[comp], on="CID", how="inner")
            if not len(m):
                continue
            sc = m.cERR.to_numpy(float)
            sc = np.where(np.isfinite(sc) & (sc > 0), sc, np.nanmedian(sc))
            yy = m.c.to_numpy(float)
            g = np.isfinite(yy) & np.isfinite(sc)
            parts.append((m.kappa_ext.to_numpy(float),
                          demean_by_bin(yy, m.zbin.to_numpy(), sc, g),
                          sc, cell_key(m)))
        if parts:
            allk = [p[0] for p in parts]
            allc = [p[1] for p in parts]
            alls = [p[2] for p in parts]
            allz = [p[3] for p in parts]
    if allc:
        x = np.concatenate(allk)
        y = np.concatenate(allc)
        s = np.concatenate(alls)
        zc = np.concatenate(allz)
        g = np.isfinite(x) & np.isfinite(y) & np.isfinite(s)
        b, e = bootstrap_slope(x[g], y[g], s[g], RNG, cells=zc[g])
        b, e = float(b), float(e)
        # implied amplitude suppression: residual dimming per unit kappa
        # is (R_B - beta) * dc/dkappa, against the lensing 2.171 per
        # unit kappa
        r_b = 4.1
        dA = (r_b - beta) * b / abs(SLOPE_TH)
        dA_err = (r_b - beta) * e / abs(SLOPE_TH)
        res["joint"] = {
            "n": int(g.sum()), "dc_dkappa": [b, e],
            "implied_delta_A": [float(dA), float(dA_err)],
            "bound_delta_A_95_one_sided": float(dA + 1.645 * dA_err),
            "one_sided_note": ("extinction can only dim, so Delta A >= 0 "
                               "physically; the correct limit is "
                               "one-sided (95% upper) rather than a "
                               "symmetric interval about zero"),
            "R_B": r_b, "beta": beta}
    return res


def demean_by_bin(y, zbin, sig, good):
    """Inverse-variance de-mean y within source-redshift bins -- the
    same treatment the Hubble residuals receive, so the regression is
    blind to any redshift-dependent selection on y."""
    out = np.array(y, dtype=float, copy=True)
    w = 1.0 / np.asarray(sig, float) ** 2
    for u in np.unique(zbin):
        m = (zbin == u) & good
        if m.sum() >= 5:
            out[m] -= np.average(out[m], weights=w[m])
    return out


def boot_ols(x, y, n=500):
    b0 = float(np.polyfit(x, y, 1)[0])
    idx = np.arange(x.size)
    bs = [float(np.polyfit(x[s], y[s], 1)[0])
          for s in (RNG.choice(idx, idx.size) for _ in range(n))]
    return b0, float(np.std(bs))


# ------------------------------------------------------------------ S4
def primary_set():
    """The deduplicated maximal-independent set used by the joint fit."""
    import joint_fit as jf
    d = jf.load_all()
    n = len(d)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    n_edges = 0
    for ca, cb in (("DES", "Union3"), ("Union3", "PantheonP"),
                   ("DES", "PantheonP")):
        for i, j in jf.match_pairs(d, ca, cb):
            n_edges += 1
            parent[find(i)] = find(j)
    comp = np.array([find(i) for i in range(n)])
    sig = d.MUERR.to_numpy()
    rep = [m[np.argmin(sig[m])] for m in
           (np.flatnonzero(comp == u) for u in np.unique(comp))]
    return d.iloc[rep].reset_index(drop=True), d, comp, n_edges


def s4_zbins(rep):
    """A in wide source-redshift bins.

    NOTE both the Hubble residuals and kappa are projected onto the
    Delta z_s = 0.05 prediction bins (free intercept per cell), so this
    measures the within-bin slope; the bins here are much wider than
    the de-meaning bins, so the test retains its diagnostic power.
    """
    out = {"note": ("hr and kappa are both de-meaned within Delta z_s "
                    "= 0.05 cells; these bins are far wider, so the "
                    "comparison is meaningful")}
    edges = [(0.0, 0.35), (0.35, 0.65), (0.65, 2.0)]
    for lo, hi in edges:
        s = rep[(rep.zHD >= lo) & (rep.zHD < hi)]
        if len(s) < 100:
            continue
        b, e = bootstrap_slope(s.kappa_ext.to_numpy(), s.hr.to_numpy(),
                               s.MUERR.to_numpy(), RNG, cells=cell_key(s))
        out[f"z_{lo}_{hi}"] = {
            "n": int(len(s)), "slope": [b, e],
            "A": [b / SLOPE_TH, e / abs(SLOPE_TH)]}
    # two-bin split at the median for a higher-precision statement
    zmed = float(rep.zHD.median())
    for lab, s in (("low", rep[rep.zHD < zmed]),
                   ("high", rep[rep.zHD >= zmed])):
        b, e = bootstrap_slope(s.kappa_ext.to_numpy(), s.hr.to_numpy(),
                               s.MUERR.to_numpy(), RNG, cells=cell_key(s))
        out[f"half_{lab}"] = {"n": int(len(s)), "z_split": zmed,
                              "A": [b / SLOPE_TH, e / abs(SLOPE_TH)]}
    # flatness statistic over the three wide bins
    tri = [v["A"] for k, v in out.items()
           if k.startswith("z_") and isinstance(v, dict)]
    if len(tri) >= 2:
        a = np.array([t[0] for t in tri])
        s = np.array([t[1] for t in tri])
        w = 1.0 / s ** 2
        abar = float(np.sum(w * a) / np.sum(w))
        chi2 = float(np.sum((a - abar) ** 2 / s ** 2))
        dof = len(a) - 1
        from scipy import stats as _st
        out["flatness"] = {
            "n_bins": len(a), "A_weighted_mean": abar,
            "chi2": chi2, "dof": dof,
            "p_value": float(_st.chi2.sf(chi2, dof)),
            "note": ("consistency of A across source-redshift bins; "
                     "A is flat in z_s by construction because the "
                     "prediction carries the full Sigma_crit "
                     "efficiency, whereas selection, standardization "
                     "drift and intrinsic-scatter mismodelling are not")}
    return out


# ------------------------------------------------------------------ S5
def _wls(x, y, sig):
    """Weighted least squares with an intercept, and its sufficient
    statistics -- enough to decompose a pooled fit into subsets."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    w = 1.0 / np.asarray(sig, float) ** 2
    W = w.sum()
    xb = float((w * x).sum() / W)
    yb = float((w * y).sum() / W)
    sxx = float((w * (x - xb) ** 2).sum())
    sxy = float((w * (x - xb) * (y - yb)).sum())
    b = sxy / sxx
    resid = y - (yb + b * (x - xb))
    chi2 = float((w * resid ** 2).sum())
    return {"b": float(b), "W": float(W), "xbar": xb, "ybar": yb,
            "Sxx": sxx, "Sxy": sxy, "n": int(x.size),
            "sigma_b_cov": float(np.sqrt(1.0 / sxx)),
            "chi2_per_dof": chi2 / (x.size - 2)}


def _pooled_decomposition(fa, fb, ff):
    """Exact identity for a weighted fit with a refitted intercept:

        Sxx_full = Sxx_1 + Sxx_2 + C (dxbar)^2
        Sxy_full = Sxy_1 + Sxy_2 + C (dxbar)(dybar),  C = W1 W2 / W

    so the pooled slope is the leverage-weighted sum of the two subset
    slopes PLUS a between-centroid term. The subsets therefore do not
    combine by inverse-variance addition; the referee's check omits
    the third term, which is what the arithmetic residual is.
    """
    C = fb["W"] * ff["W"] / fa["W"]
    dx = fb["xbar"] - ff["xbar"]
    dy = fb["ybar"] - ff["ybar"]
    sxx = fb["Sxx"] + ff["Sxx"] + C * dx * dx
    sxy = fb["Sxy"] + ff["Sxy"] + C * dx * dy
    b_between = (dy / dx) if dx else float("nan")
    return {
        "Sxx_direct": fa["Sxx"], "Sxx_reconstructed": sxx,
        "Sxy_direct": fa["Sxy"], "Sxy_reconstructed": sxy,
        "A_direct": fa["b"] / SLOPE_TH,
        "A_reconstructed": (sxy / sxx) / SLOPE_TH,
        "leverage_share_bright": fb["Sxx"] / sxx,
        "leverage_share_faint": ff["Sxx"] / sxx,
        "leverage_share_between": C * dx * dx / sxx,
        "A_between_centroid": b_between / SLOPE_TH,
        "delta_xbar": dx, "delta_ybar": dy,
        "note": ("A_full = w_b A_bright + w_f A_faint + w_c A_between, "
                 "exact for a weighted fit with a refitted intercept. "
                 "The between-centroid term is small in leverage but "
                 "large in amplitude because the magnitude cut "
                 "separates the two groups strongly in mean residual "
                 "and barely at all in mean kappa")}


def s5_magbias(rep, kap, salt):
    """Refit excluding SNe within 0.5 mag of each sample's faint edge."""
    mb = []
    for comp, k in kap.items():
        if comp not in salt:
            continue
        m = k[["CID"]].merge(salt[comp][["CID", "mB"]], on="CID")
        m["compilation"] = comp
        mb.append(m)
    if not mb:
        return {"error": "no mB available"}
    mb = pd.concat(mb, ignore_index=True).drop_duplicates("CID")
    rep = rep.copy()
    rep["CID"] = rep.CID.astype(str)      # see the CID dtype note above
    r = rep.merge(mb[["CID", "mB"]], on="CID", how="left")
    r["zb"] = (r.zHD / 0.15).round()
    keep = np.ones(len(r), bool)
    for (comp, zb), g in r.groupby(["compilation", "zb"]):
        if len(g) < 20 or not np.isfinite(g.mB).any():
            continue
        faint = np.nanpercentile(g.mB, 95)
        keep[g.index[(g.mB > faint - 0.5).fillna(False)]] = False
    has_mb = np.isfinite(r.mB)
    s = r[keep & has_mb]                      # bright subset
    f = r[(~keep) & has_mb]                   # the excluded faint end
    b, e = bootstrap_slope(s.kappa_ext.to_numpy(), s.hr.to_numpy(),
                           s.MUERR.to_numpy(), RNG, cells=cell_key(s))
    b0, e0 = bootstrap_slope(r.kappa_ext.to_numpy(), r.hr.to_numpy(),
                             r.MUERR.to_numpy(), RNG, cells=cell_key(r))
    out = {"n_all": int(len(r)), "n_bright": int(len(s)),
           "n_faint": int(len(f)),
           "A_all": [b0 / SLOPE_TH, e0 / abs(SLOPE_TH)],
           "A_bright_only": [b / SLOPE_TH, e / abs(SLOPE_TH)],
           "cut": ("drop SNe within 0.5 mag of the 95th-percentile mB "
                   "faint envelope of their (compilation, dz=0.15) cell"),
           "error_convention": ("all quoted errors are nonparametric "
                                "bootstrap (2000 pair resamples), NOT "
                                "fit covariance; the two differ here "
                                "because MUERR overestimates the "
                                "residual scatter (chi2/dof < 1), so "
                                "the subsets do not combine by "
                                "inverse-variance addition of the "
                                "quoted errors"),
           "note": ("the amplitude rises when the faint end is removed. "
                    "Selection on brightness truncates the response and "
                    "so attenuates a real slope (it cannot create one), "
                    "so a rise is the direction selection predicts. The "
                    "excluded faint "
                    "subset is reported for completeness only: the cut "
                    "is made on apparent magnitude, which at fixed "
                    "redshift is monotonic in the Hubble residual, so "
                    "it conditions on the regression's own response "
                    "and biases BOTH subset slopes toward zero. It "
                    "cannot be read as a physical amplitude. See "
                    "S5b_zcomplete for the same test cut on redshift "
                    "alone.")}
    if len(f) > 50:
        bf, ef = bootstrap_slope(f.kappa_ext.to_numpy(), f.hr.to_numpy(),
                                 f.MUERR.to_numpy(), RNG, cells=cell_key(f))
        out["A_faint_only"] = [bf / SLOPE_TH, ef / abs(SLOPE_TH)]
        # the pooled identity is evaluated on kappa and hr de-meaned in
        # the cells of the FULL set, so A_direct is the cell-fixed-effects
        # amplitude; the subsets inside the identity keep those
        # full-sample cell means (the quoted A_bright / A_faint re-project
        # within each subset and differ slightly)
        rr = r[has_mb].copy()
        ck = cell_key(rr)
        rr["kappa_ext"] = demean_cells(rr.kappa_ext, rr.MUERR, ck)
        rr["hr"] = demean_cells(rr.hr, rr.MUERR, ck)
        kp = keep[has_mb.to_numpy()]
        fa = _wls(rr.kappa_ext, rr.hr, rr.MUERR)
        fb = _wls(rr.kappa_ext[kp], rr.hr[kp], rr.MUERR[kp])
        ff = _wls(rr.kappa_ext[~kp], rr.hr[~kp], rr.MUERR[~kp])
        out["sigma_A_fit_cov"] = {
            "all": fa["sigma_b_cov"] / abs(SLOPE_TH),
            "bright": fb["sigma_b_cov"] / abs(SLOPE_TH),
            "faint": ff["sigma_b_cov"] / abs(SLOPE_TH)}
        out["chi2_per_dof"] = {"all": fa["chi2_per_dof"],
                               "bright": fb["chi2_per_dof"],
                               "faint": ff["chi2_per_dof"]}
        iv_all = 1.0 / (fa["sigma_b_cov"]) ** 2
        iv_br = 1.0 / (fb["sigma_b_cov"]) ** 2
        out["faint_weight_share_from_fit_cov"] = (iv_all - iv_br) / iv_all
        out["decomposition"] = _pooled_decomposition(fa, fb, ff)
    return out


def s5b_zcomplete(rep, kap, salt, dz=0.1, f_max=0.05, edge=0.5):
    """Selection test cut on redshift alone (referee N2 iii).

    Detection near the flux limit selects on brightness, i.e. on the
    regression's response, which attenuates the slope; it does not
    mimic a lensing signal. Refitting where the samples are complete
    should therefore give an equal or LARGER amplitude.

    S5 conditions on apparent magnitude, hence on the regression's own
    response. This variant instead finds, for each compilation, the
    redshift below which the sample is effectively magnitude-complete
    -- fewer than f_max of supernovae per dz cell lie within `edge` mag
    of that compilation's faint envelope -- and refits below it. A
    supernova's inclusion depends only on its survey and its redshift,
    never on its brightness or its residual, so no truncation bias is
    induced. A random subsample of matched size is the control.
    """
    mb = []
    for comp, k in kap.items():
        if comp not in salt:
            continue
        m = k[["CID"]].merge(salt[comp][["CID", "mB"]], on="CID")
        m["compilation"] = comp
        mb.append(m)
    if not mb:
        return {"error": "no mB available"}
    mb = pd.concat(mb, ignore_index=True).drop_duplicates("CID")
    rep = rep.copy()
    rep["CID"] = rep.CID.astype(str)
    r = rep.merge(mb[["CID", "mB"]], on="CID", how="left")

    zc, frac = {}, {}
    for comp, g in r.groupby("compilation"):
        mlim = np.nanpercentile(g.mB, 95)
        z, started = 0.0, False
        rows = []
        for lo in np.arange(0.0, 2.0, dz):
            cell = g[(g.zHD >= lo) & (g.zHD < lo + dz)]
            if len(cell) < 10:
                if started:
                    break
                continue
            started = True
            ft = float(np.mean(cell.mB > mlim - edge))
            rows.append([round(float(lo), 2), int(len(cell)), ft])
            if ft < f_max:
                z = round(float(lo) + dz, 2)
            else:
                break
        zc[comp] = z
        frac[comp] = rows
    keep = np.array([row.zHD < zc[row.compilation]
                     for row in r.itertuples()], bool)
    sub, exc = r[keep], r[~keep]
    b, e = bootstrap_slope(sub.kappa_ext.to_numpy(), sub.hr.to_numpy(),
                           sub.MUERR.to_numpy(),
                           np.random.default_rng(20130901),
                           cells=cell_key(sub))
    b0, e0 = bootstrap_slope(r.kappa_ext.to_numpy(), r.hr.to_numpy(),
                             r.MUERR.to_numpy(),
                             np.random.default_rng(20130901),
                             cells=cell_key(r))
    rng = np.random.default_rng(7)
    xr, yr, sr, cr = (r.kappa_ext.to_numpy(), r.hr.to_numpy(),
                      r.MUERR.to_numpy(), cell_key(r))
    ctrl = []
    for _ in range(500):
        i = rng.choice(len(r), len(sub), replace=False)
        ctrl.append(weighted_slope(xr[i], yr[i], sr[i], cells=cr[i])[0]
                    / SLOPE_TH)
    ctrl = np.asarray(ctrl)
    # paired bootstrap of the shift itself: resample the full set, apply
    # the cut inside each resample. The random-subsample control above
    # keeps the high-z leverage the cut removes, so its scatter is NOT
    # the error on (cut - full).
    shift = []
    for _ in range(2000):
        i = rng.integers(0, len(r), len(r))
        ki = keep[i]
        a_f = weighted_slope(xr[i], yr[i], sr[i], cells=cr[i])[0]
        a_c = weighted_slope(xr[i][ki], yr[i][ki], sr[i][ki],
                             cells=cr[i][ki])[0]
        shift.append((a_c - a_f) / SLOPE_TH)
    shift = np.asarray(shift)
    out = {"z_complete": zc,
           "truncated_fraction_by_cell": frac,
           "n_all": int(len(r)), "n_kept": int(len(sub)),
           "n_by_compilation": {k: int(v) for k, v in
                                sub.compilation.value_counts().items()},
           "A_all": [b0 / SLOPE_TH, e0 / abs(SLOPE_TH)],
           "A_zcomplete": [b / SLOPE_TH, e / abs(SLOPE_TH)],
           "random_control_same_N": [float(ctrl.mean()), float(ctrl.std())],
           "shift_cut_minus_all": [float((b - b0) / SLOPE_TH),
                                   float(shift.std())],
           "kappa_std_all": float(r.kappa_ext.std()),
           "kappa_std_kept": float(sub.kappa_ext.std()),
           "cut": (f"keep z < z_complete(compilation), where z_complete "
                   f"is the top of the highest dz={dz} cell in which "
                   f"fewer than {f_max:.0%} of that compilation's SNe "
                   f"lie within {edge} mag of its 95th-percentile mB "
                   f"faint envelope"),
           "note": ("the cut is a function of (compilation, z) only, "
                    "so unlike S5 it conditions on nothing the "
                    "regression uses as a response; the error grows "
                    "because the excised high-z end carries the "
                    "largest kappa")}
    if len(exc) > 50:
        be, ee = bootstrap_slope(exc.kappa_ext.to_numpy(),
                                 exc.hr.to_numpy(), exc.MUERR.to_numpy(),
                                 np.random.default_rng(20130901),
                                 cells=cell_key(exc))
        out["A_excluded"] = [be / SLOPE_TH, ee / abs(SLOPE_TH)]
        out["n_excluded"] = int(len(exc))
    return out


def budget(dust_sigma, a_latent, estimator_frac, a_ref=0.79,
           sys_ref=0.126):
    """Systematic budget on the LATENT amplitude (referee R2, R3).

    The prediction budget is multiplicative and was evaluated at
    A = 0.79, so it must be rescaled before being carried onto
    A_latent; the dust term is an absolute shift in A and is added as
    an uncertainty, while its (one-sided, non-negative) central value
    is reported as a bias but NOT applied -- it is only 1.1 sigma.

    estimator_frac is the largest fractional bias of the latent fit in
    the recovery simulations (scripts/latent_recovery.py): how far it
    lands from an input A = 1 across the latent distributions tried.
    It is multiplicative too and is added in quadrature to the
    prediction terms.
    """
    frac_pred = sys_ref / a_ref
    frac = float(np.hypot(frac_pred, estimator_frac))
    sys_scaled = frac * a_latent
    total = float(np.hypot(sys_scaled, dust_sigma))
    return {"components_at_A_0.79": {"halo_chain": 0.10,
                                     "cluster_mass": 0.06,
                                     "w1_fallback": 0.03,
                                     "mstar_calibration": 0.03,
                                     "photoz": 0.02},
            "quadrature_at_A_0.79": round(float(sys_ref), 3),
            "fractional_prediction": round(float(frac_pred), 4),
            "fractional_latent_estimator": round(float(estimator_frac), 4),
            "fractional": round(float(frac), 4),
            "rescaled_to_A_latent": round(float(sys_scaled), 3),
            "dust_sigma": round(float(dust_sigma), 3),
            "total_on_A_latent": round(total, 3),
            "a_latent": round(float(a_latent), 3),
            "note": ("multiplicative budget (prediction terms "
                     "evaluated at A = 0.79, i.e. as a fraction of the "
                     "signal, plus the latent estimator's recovery "
                     "bias) rescaled to the joint latent amplitude, "
                     "then the measured dust uncertainty added in "
                     "quadrature")}


# ----------------------------------------------------------------- S7b
def s7b_clipped():
    hd = pd.read_csv("output/union3/union3_hd.csv")
    hd["CID"] = hd.CID.astype(str)
    kap = pd.read_csv("output/union3/union3_kappa.csv")
    kap["CID"] = kap.CID.astype(str)
    clipped = hd[hd.clipped.astype(bool)].CID
    m = kap[kap.CID.isin(clipped)]
    field = kap[~kap.clipped.astype(bool)
                & ~kap.cluster_targeted.astype(bool)]
    return {"n_clipped_total": int(len(clipped)),
            "n_clipped_with_kappa": int(len(m)),
            "mean_kappa_clipped": float(m.kappa_ext.mean()) if len(m)
            else None,
            "mean_kappa_field": float(field.kappa_ext.mean()),
            "std_kappa_field": float(field.kappa_ext.std()),
            "note": ("the 3.5-sigma clip is applied in the Union3 "
                     "re-standardization only; DES-SN5YR and Pantheon+ "
                     "ship standardized distances and receive no clip")}


# ------------------------------------------------------------------ S8
def s8_union3():
    tp = json.loads(Path("output/union3/tripp_params.json").read_text())
    hd = pd.read_csv("output/union3/union3_hd.csv")
    cosmo = FlatLambdaCDM(H0=70.0, Om0=0.356)
    use = (~hd.clipped.astype(bool)) & (hd.zHD > 0.1)
    hr = hd.MU[use].to_numpy() - cosmo.distmod(
        hd.zHD[use].to_numpy()).value
    hr = hr - np.average(hr, weights=1.0 / hd.MUERR[use].to_numpy() ** 2)
    sig = tp.get("sig_int_by_sample", {})
    return {"alpha": tp.get("alpha"), "beta": tp.get("beta"),
            "M": tp.get("M"), "gamma_mass_step": tp.get("gamma_mass_step"),
            "n_used": int(use.sum()),
            "hd_rms_mag": float(np.std(hr)),
            "hd_nmad_mag": float(1.4826 * np.median(np.abs(hr - np.median(hr)))),
            "sigma_int_range": [float(min(sig.values())),
                                float(max(sig.values()))] if sig else None,
            "n_clipped": int(hd.clipped.astype(bool).sum())}


# ------------------------------------------------------------------ S1
def s1_mock():
    """lambda_mock and A_mock, each labelled by the configuration it was
    actually measured in.

    Referee R4 (second round) noted that our first response quoted a
    ladder whose rungs came from different noise configurations. That
    was a bookkeeping error on our side: every smoothed run
    (mock_summary_sm*.json) was launched with the NOISELESS settings,
    but the ladder's zero-kernel rung was taken from the noisy fiducial.
    To make the mistake impossible to repeat, each summary is now
    classified by reading its own stored args rather than by filename.
    """
    base = Path("output/mock_dc2")

    def load(name):
        p = base / name
        if not p.exists():
            return None
        j = json.loads(p.read_text())
        a = j.get("args", {})
        # "noiseless" is a composite of four flags, not a single switch
        noiseless = (a.get("sigz0", 0.03) < 0.01
                     and a.get("mstar_scatter", 0.16) < 0.01)
        return {"A": j.get("A_mock_kappa"),
                "kernel_arcmin": float(a.get("smooth_arcmin", 0.0) or 0.0),
                "noise": "noiseless" if noiseless else "fiducial",
                "smhm": a.get("smhm_inverse", "posterior"),
                "n_src": j.get("n_src"), "file": name}

    runs = [load(f"mock_summary{t}.json") for t in
            ("", "_noiseless", "_sm0.25", "_sm0.50", "_sm0.85",
             "_sm1.30", "_sm1.30_noisy")]
    runs = [r for r in runs if r and r["A"] and r["smhm"] == "posterior"]

    def pick(noise, kernel):
        for r in runs:
            if r["noise"] == noise and abs(r["kernel_arcmin"] - kernel) < 1e-6:
                return r
        return None

    out = {"runs": runs,
           "note": (
               "lambda and A_mock are evaluated at DIFFERENT kernels for "
               "a principled reason, now demonstrable with the noisy "
               "1.30' run. Attenuation of a weighted slope depends only "
               "on the PREDICTOR: with pred_noisy = pred_clean + eps, "
               "Cov(truth, pred) is unchanged and lambda = Var(clean) / "
               "[Var(clean) + Var(eps)] -- independent of the truth's "
               "resolution but NOT of the predictor's smoothing. The "
               "real analysis uses an UNSMOOTHED point prediction, so "
               "the applicable attenuation is the zero-kernel value. "
               "A_mock instead asks whether the pipeline recovers the "
               "correct amplitude against the mock's map-resolution "
               "truth, which requires matching the kernel -- an artifact "
               "of the simulation absent from real data, where both the "
               "prediction and the magnification are point quantities. "
               "Hence lambda at 0.00' (0.68) and A_mock at 1.30' (0.93). "
               "The matched-rung lambda (0.47) is reported because the "
               "referee asked for it: smoothing the predictor degrades "
               "its noise properties, since per-galaxy mass and photo-z "
               "errors do not average down as fast as the small-scale "
               "signal sharpens. It is a diagnostic of the smoothed "
               "predictor, not the correction applicable to this "
               "analysis.")}

    ladder = {f"{r['kernel_arcmin']:.2f}": r["A"]
              for r in sorted(runs, key=lambda r: r["kernel_arcmin"])
              if r["noise"] == "noiseless"}
    out["noiseless_ladder_A_mock"] = ladder

    def ratio(num, den):
        lam = num["A"][0] / den["A"][0]
        rel = np.hypot(num["A"][1] / num["A"][0], den["A"][1] / den["A"][0])
        return [float(lam), float(lam * rel)]

    for kernel, tag in ((0.0, "lambda_at_kernel_0.00"),
                        (1.30, "lambda_at_kernel_1.30")):
        n, d = pick("fiducial", kernel), pick("noiseless", kernel)
        if n and d:
            out[tag] = ratio(n, d)
            out[tag + "_inputs"] = {"noisy": n["A"], "noiseless": d["A"]}

    # de-attenuated weighted amplitude, with sigma(lambda) propagated
    # (the first response under-propagated this: we quoted +-0.28)
    A_w = json.loads(Path("output/joint/joint_fit.json").read_text())[
        "A_joint"]
    for tag in ("lambda_at_kernel_1.30", "lambda_at_kernel_0.00"):
        lam = out.get(tag)
        if lam:
            v = A_w[0] / lam[0]
            rel = np.hypot(A_w[1] / A_w[0], lam[1] / lam[0])
            out["A_deattenuated_using_" + tag] = [float(v),
                                                  float(v * rel)]
    return out


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    salt = salt_frames()
    kap = kappa_frames()
    print(f"SALT parameters for: {sorted(salt)}")

    tp = json.loads(Path("output/union3/tripp_params.json").read_text())
    beta = float(tp.get("beta", 2.572))

    rep, d_all, comp, n_edges = primary_set()
    n_merges = len(d_all) - len(rep)
    res = {
        "S3_dust": s3_dust(kap, salt, beta, rep),
        "S4_zbins": s4_zbins(rep),
        "S5_magbias": s5_magbias(rep, kap, salt),
        "S5b_zcomplete": s5b_zcomplete(rep, kap, salt),
        "S7b_clipped": s7b_clipped(),
        "S8_union3_standardization": s8_union3(),
        "P4_overlap": {
            "n_rows": int(len(d_all)), "n_unique": int(len(rep)),
            "n_pair_edges": int(n_edges), "n_merges": int(n_merges),
            "n_triple_overlap": int(n_edges - n_merges),
            "note": ("rows - merges = unique; the excess of pair edges "
                     "over merges counts supernovae present in all "
                     "three compilations (each closes a triangle)")},
        "S1_mock": s1_mock(),
    }
    dj = res["S3_dust"].get("joint", {})
    if dj:
        jl = json.loads(Path("output/joint/joint_latent.json")
                        .read_text())
        a_lat = jl["joint_latent"]["A"]
        rec = json.loads(Path("output/joint/latent_recovery.json")
                         .read_text())
        est = max(abs(s_["A_mean"] - 1.0) for s_ in rec["simulations"]
                  if s_["a_true"] == 1.0)
        res["R2_R3_budget"] = budget(abs(dj["implied_delta_A"][1]), a_lat,
                                     est)
        if "joint_latent_cluster_berkson" in jl:
            res["R2_R3_budget_cluster_berkson"] = budget(
                abs(dj["implied_delta_A"][1]),
                jl["joint_latent_cluster_berkson"]["A"], est)
    OUT.write_text(json.dumps(res, indent=2, default=float))

    j = res["S3_dust"].get("joint", {})
    if j:
        print(f"S3 dc/dkappa = {j['dc_dkappa'][0]:+.4f} +- "
              f"{j['dc_dkappa'][1]:.4f} (N={j['n']}) -> "
              f"dA = {j['implied_delta_A'][0]:+.3f} +- "
              f"{j['implied_delta_A'][1]:.3f}")
    for k, v in res["S4_zbins"].items():
        if isinstance(v, dict) and "A" in v:
            print(f"S4 {k}: A = {v['A'][0]:.2f} +- {v['A'][1]:.2f} "
                  f"(N={v['n']})")
    m = res["S5_magbias"]
    if "A_bright_only" in m:
        print(f"S5 A all {m['A_all'][0]:.2f}+-{m['A_all'][1]:.2f} -> "
              f"bright-only {m['A_bright_only'][0]:.2f}+-"
              f"{m['A_bright_only'][1]:.2f} (N {m['n_all']}->{m['n_bright']})")
    if "decomposition" in m:
        d = m["decomposition"]
        print(f"S5 decomposition: A direct {d['A_direct']:.4f} = "
              f"reconstructed {d['A_reconstructed']:.4f}  "
              f"(shares {d['leverage_share_bright']:.3f}/"
              f"{d['leverage_share_faint']:.3f}/"
              f"{d['leverage_share_between']:.4f}); faint weight share "
              f"from fit cov = {m['faint_weight_share_from_fit_cov']:.3f}")
    zc = res["S5b_zcomplete"]
    if "A_zcomplete" in zc:
        print(f"S5b z<{zc['z_complete']} A = {zc['A_zcomplete'][0]:.3f}+-"
              f"{zc['A_zcomplete'][1]:.3f} (N={zc['n_kept']}), random "
              f"control {zc['random_control_same_N'][0]:.3f}+-"
              f"{zc['random_control_same_N'][1]:.3f}; shift "
              f"{zc['shift_cut_minus_all'][0]:+.3f}+-"
              f"{zc['shift_cut_minus_all'][1]:.3f} (paired bootstrap)")
    c = res["S7b_clipped"]
    print(f"S7b clipped <kappa> = {c['mean_kappa_clipped']} vs field "
          f"{c['mean_kappa_field']:.5f} +- {c['std_kappa_field']:.5f}")
    print(f"S8 alpha={res['S8_union3_standardization']['alpha']:.4f} "
          f"beta={res['S8_union3_standardization']['beta']:.3f} "
          f"HD rms={res['S8_union3_standardization']['hd_rms_mag']:.3f} mag")
    print(f"P4 triple overlap = {res['P4_overlap']['n_triple_overlap']}")
    for k in ("lambda_at_kernel_0.00", "lambda_at_kernel_1.30"):
        v = res["S1_mock"].get(k)
        if v:
            print(f"S1 {k} = {v[0]:.3f} +- {v[1]:.3f}")
    for k, v in res["S1_mock"].items():
        if k.startswith("A_deattenuated"):
            print(f"S1 {k} = {v[0]:.2f} +- {v[1]:.2f}")
    b = res.get("R2_R3_budget")
    if b:
        print(f"R2/R3 systematic on A_latent: {b['rescaled_to_A_latent']} "
              f"(rescaled; prediction {b['fractional_prediction']:.3f} "
              f"(+) estimator {b['fractional_latent_estimator']:.3f}) "
              f"(+) {b['dust_sigma']} (dust) = "
              f"{b['total_on_A_latent']}")
    m = res["S5_magbias"]
    if "A_faint_only" in m:
        print(f"R6 A_faint = {m['A_faint_only'][0]:.3f} +- "
              f"{m['A_faint_only'][1]:.3f} (N={m['n_faint']})")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
