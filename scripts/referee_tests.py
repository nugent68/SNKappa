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

from snkappa.fitting import bootstrap_slope

OUT = Path("output/referee/referee_tests.json")
SLOPE_TH = -5.0 / np.log(10.0)
RNG = np.random.default_rng(20130901)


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

    u3_pickle = Path("data_union3/inputs_union3.pickle")
    if u3_pickle.exists():
        import union3_prep as up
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
                    "that disagree in sign between compilations.")}
    allc, allk, alls = [], [], []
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
            b, e = bootstrap_slope(x[good], y[good], s[good], RNG)
            block[f"d{par}_dkappa"] = [float(b), float(e)]
        res[comp] = block
        sc = m.cERR.to_numpy(float)
        sc = np.where(np.isfinite(sc) & (sc > 0), sc, np.nanmedian(sc))
        gc = np.isfinite(m.c.to_numpy(float)) & np.isfinite(sc)
        allc.append(demean_by_bin(m.c.to_numpy(float), zb, sc, gc))
        allk.append(x)
        alls.append(sc)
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
                          sc, g))
        if parts:
            allk = [p[0] for p in parts]
            allc = [p[1] for p in parts]
            alls = [p[2] for p in parts]
    if allc:
        x = np.concatenate(allk)
        y = np.concatenate(allc)
        s = np.concatenate(alls)
        g = np.isfinite(x) & np.isfinite(y) & np.isfinite(s)
        b, e = bootstrap_slope(x[g], y[g], s[g], RNG)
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
            "bound_delta_A_95": float(2.0 * abs(dA_err) + abs(dA)),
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

    NOTE the Hubble residuals are already de-meaned within the
    Delta z_s = 0.05 prediction bins upstream, so this measures the
    within-bin slope; the bins here are much wider than the de-meaning
    bins, so the test retains its diagnostic power.
    """
    out = {"note": ("hr is de-meaned within Delta z_s = 0.05 bins "
                    "upstream; these bins are far wider, so the "
                    "comparison is meaningful")}
    edges = [(0.0, 0.35), (0.35, 0.65), (0.65, 2.0)]
    for lo, hi in edges:
        s = rep[(rep.zHD >= lo) & (rep.zHD < hi)]
        if len(s) < 100:
            continue
        b, e = bootstrap_slope(s.kappa_ext.to_numpy(), s.hr.to_numpy(),
                               s.MUERR.to_numpy(), RNG)
        out[f"z_{lo}_{hi}"] = {
            "n": int(len(s)), "slope": [b, e],
            "A": [b / SLOPE_TH, e / abs(SLOPE_TH)]}
    # two-bin split at the median for a higher-precision statement
    zmed = float(rep.zHD.median())
    for lab, s in (("low", rep[rep.zHD < zmed]),
                   ("high", rep[rep.zHD >= zmed])):
        b, e = bootstrap_slope(s.kappa_ext.to_numpy(), s.hr.to_numpy(),
                               s.MUERR.to_numpy(), RNG)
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
    s = r[keep & np.isfinite(r.mB)]
    b, e = bootstrap_slope(s.kappa_ext.to_numpy(), s.hr.to_numpy(),
                           s.MUERR.to_numpy(), RNG)
    b0, e0 = bootstrap_slope(r.kappa_ext.to_numpy(), r.hr.to_numpy(),
                             r.MUERR.to_numpy(), RNG)
    return {"n_all": int(len(r)), "n_bright": int(len(s)),
            "A_all": [b0 / SLOPE_TH, e0 / abs(SLOPE_TH)],
            "A_bright_only": [b / SLOPE_TH, e / abs(SLOPE_TH)],
            "cut": ("drop SNe within 0.5 mag of the 95th-percentile mB "
                    "faint envelope of their (compilation, dz=0.15) cell")}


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
    base = Path("output/mock_dc2")
    def amp(name):
        p = base / name
        if not p.exists():
            return None
        j = json.loads(p.read_text())
        for k in ("A_mock_kappa", "A_mock", "amplitude"):
            if k in j:
                return j[k]
        return None
    fid, nl = amp("mock_summary.json"), amp("mock_summary_noiseless.json")
    ladder = {}
    for tag in ("", "_sm0.25", "_sm0.50", "_sm0.85", "_sm1.30"):
        a = amp(f"mock_summary{tag}.json")
        if a:
            ladder[tag or "_sm0.00"] = a
    out = {"smoothing_ladder_A_mock_kappa": ladder,
           "note": ("lambda_mock is the NOISE attenuation at fixed "
                    "resolution (fiducial / noiseless); A_mock is the "
                    "ABSOLUTE closure once the map-resolution kernel is "
                    "matched. They are orthogonal, not sequential: the "
                    "de-attenuated amplitude is not divided by A_mock.")}
    if fid and nl:
        lam = fid[0] / nl[0]
        rel = np.hypot(fid[1] / fid[0], nl[1] / nl[0])
        out["lambda_mock"] = [float(lam), float(lam * rel)]
        out["A_fiducial"] = fid
        out["A_noiseless"] = nl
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
    c = res["S7b_clipped"]
    print(f"S7b clipped <kappa> = {c['mean_kappa_clipped']} vs field "
          f"{c['mean_kappa_field']:.5f} +- {c['std_kappa_field']:.5f}")
    print(f"S8 alpha={res['S8_union3_standardization']['alpha']:.4f} "
          f"beta={res['S8_union3_standardization']['beta']:.3f} "
          f"HD rms={res['S8_union3_standardization']['hd_rms_mag']:.3f} mag")
    print(f"P4 triple overlap = {res['P4_overlap']['n_triple_overlap']}")
    lm = res["S1_mock"].get("lambda_mock")
    if lm:
        print(f"S1 lambda_mock = {lm[0]:.3f} +- {lm[1]:.3f}")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
