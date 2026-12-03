#!/usr/bin/env python
"""Propagate the galaxy-galaxy lensing closure residuals to the amplitude.

The closure tests (validation v) compare the measured stacked Delta-Sigma
of BOSS and DESI lenses with the halo chain's prediction for the same
galaxies; the one-halo ratio A_1h = measured / predicted is tabulated per
lens bin in output/delta_sigma/{boss_closure_recal,desi_closure_summary}
.json. This script asks what those ratios, taken at face value as
corrections to the galaxy-tier prediction, do to the lensing amplitude.

Stage 1 (per survey): for every analysed sight line, the galaxy-tier
point prediction P and the same prediction with each foreground galaxy's
halo contribution multiplied by f(log M*, z_lens), for several models of
f built from the closure bins (common random numbers; photo-z draws
only). Written to output/<survey>/closure_propagation.csv.

  z        f interpolated in lens redshift through all closure bins
           (galaxies with log M* >= 10.4, the validated range)
  z_all    the same, applied to every galaxy
  z_noLRGhi  as z, without the single-survey DESI LRG z = 0.6-0.8 bin
  mass     f interpolated in stellar mass through the bins (z ignored)
  plus10   f = 1.10 for every galaxy (what a uniform 10% means for A)

Mass and redshift are degenerate in the closure samples (low-z BGS is
lower-mass, LRG/CMASS are massive and at z > 0.4), so "z" and "mass" are
two readings of the same residuals, not independent tests.

Stage 2 (--fit): weighted and latent amplitudes with the corrected
predictor, per compilation and jointly -> output/joint/
closure_propagation.json. The closure ratio is measured against the
POINT prediction and so already contains the conditional-mean (Jensen)
term; in the latent fit the closure correction therefore REPLACES the
conditional-mean correction rather than adding to it.

Run:  SNKAPPA_TAP_OFFLINE=1 .venv/bin/python scripts/closure_propagation.py --survey des
      (also union3, pantheon)
      .venv/bin/python scripts/closure_propagation.py --fit
"""

import argparse
import copy
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from snkappa import catalog, clusters as clu, montecarlo
from snkappa.datalab import TapClient
from snkappa.fitting import bootstrap_slope
from snkappa.halos import HaloModel
from snkappa.kappa import KappaEngine, angular_sep_arcsec
from snkappa.latent import SLOPE_TH, fit_amplitude
from snkappa.stellar import make_estimator
import des_full
import union3_full as uf

warnings.filterwarnings("ignore")
OUT_JSON = Path("output/joint/closure_propagation.json")
LOGMS_MIN = 10.4
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


def closure_bins():
    """All closure bins: (sample, z_mid, logM*_med, A_1h, err)."""
    rows = []
    b = json.loads(Path("output/delta_sigma/boss_closure_recal.json")
                   .read_text())
    for x in b["bins"]:
        w = x["windows"]["one_halo"]
        rows.append({"sample": f"BOSS {x['sample']}",
                     "z": 0.5 * (x["zmin"] + x["zmax"]),
                     "logms": x["logms_med"], "A": w["A_ds"],
                     "err": w["A_ds_err"]})
    d = json.loads(Path("output/delta_sigma/desi_closure_summary.json")
                   .read_text())
    for x in d["fiducial_nir1um_fsf"]:
        a = np.array([v[0] for v in x["A_1h"].values()])
        e = np.array([v[1] for v in x["A_1h"].values()])
        wt = 1.0 / e ** 2
        mean = float((wt * a).sum() / wt.sum())
        # source surveys disagree by more than their errors: use the
        # larger of the formal error and the scatter of the mean
        err = float(max(np.sqrt(1.0 / wt.sum()),
                        a.std() / np.sqrt(max(a.size - 1, 1))
                        if a.size > 1 else e[0]))
        rows.append({"sample": f"DESI {x['sample']}",
                     "z": 0.5 * (x["zmin"] + x["zmax"]),
                     "logms": x["logms_med"], "A": mean, "err": err,
                     "n_src": int(a.size)})
    return pd.DataFrame(rows)


def _interp_nodes(t, col):
    """Inverse-variance average of bins sharing (nearly) the same node,
    then nodes for linear interpolation with flat extrapolation."""
    t = t.sort_values(col)
    key = np.round(t[col] / 0.06) if col == "z" else np.round(t[col] / 0.15)
    xs, ys = [], []
    for _, g in t.groupby(key):
        w = 1.0 / g.err.to_numpy() ** 2
        xs.append(float((w * g[col]).sum() / w.sum()))
        ys.append(float((w * g.A).sum() / w.sum()))
    return np.array(xs), np.array(ys)


def build_models():
    t = closure_bins()
    zx, zy = _interp_nodes(t, "z")
    hi = t[(t["sample"] == "DESI LRG") & (t.z > 0.6)]
    zx2, zy2 = _interp_nodes(t.drop(hi.index), "z")
    mx, my = _interp_nodes(t, "logms")

    def f_z(logms, z):
        return np.where(logms >= LOGMS_MIN, np.interp(z, zx, zy), 1.0)

    def f_z_all(logms, z):
        return np.full(np.shape(logms), np.interp(z, zx, zy))

    def f_z_nohi(logms, z):
        return np.where(logms >= LOGMS_MIN, np.interp(z, zx2, zy2), 1.0)

    def f_mass(logms, z):
        return np.where(logms >= LOGMS_MIN, np.interp(logms, mx, my), 1.0)

    def f_plus10(logms, z):
        return np.full(np.shape(logms), 1.10)

    models = {"z": f_z, "z_all": f_z_all, "z_noLRGhi": f_z_nohi,
              "mass": f_mass, "plus10": f_plus10}
    nodes = {"z": [zx.tolist(), zy.tolist()],
             "z_noLRGhi": [zx2.tolist(), zy2.tolist()],
             "mass": [mx.tolist(), my.tolist()]}
    return models, nodes, t


def passes(cfg, eng, memb, seed, hm, models, n_mc):
    cfg.montecarlo.n_mc = n_mc
    keep = eng.mstar_scatter
    eng.mstar_scatter = 1e-4
    c = copy.deepcopy(cfg)
    c.halo_model.smhm_scatter_dex = 1e-4
    c.halo_model.c_scatter_dex = 1e-4
    out = {"P": float(montecarlo.mc_kappa_raw(
        c, eng, np.random.default_rng(seed), memb).mean())}
    for name, f in models.items():
        out[f"P_{name}"] = float(montecarlo.mc_kappa_raw(
            c, eng, np.random.default_rng(seed), memb,
            amp_scale=lambda lm, b, f=f: f(lm, float(hm.zbins[b]))).mean())
    eng.mstar_scatter = keep
    return out


def run_sn(cfg, hm, est, df, members, sn, models, n_mc, k):
    theta = angular_sep_arcsec(sn.HOST_RA, sn.HOST_DEC,
                               df.ra.to_numpy(), df.dec.to_numpy())
    in_ap = theta < des_full.APERTURE_ARCMIN * 60.0 + 30.0
    cfg.source.ra_src = float(sn.HOST_RA)
    cfg.source.dec_src = float(sn.HOST_DEC)
    cfg.source.z_src = float(sn.zHD)
    eng = KappaEngine(cfg, cfg.cosmo, hm, est, df[in_ap].reset_index(drop=True))
    r = passes(cfg, eng, members[in_ap], 77000 + k, hm, models, n_mc)
    r.update(CID=sn.CID, zHD=float(sn.zHD))
    return r


def stage_des(args, models):
    full = pd.read_csv("output/des_full/des_all_kappa.csv")
    res = full[full.PROBIA > 0.9]
    rows = []
    for gname, (fields, center) in des_full.FIELD_GROUPS.items():
        gall = full[full.GROUP == gname]
        gsn = res[res.GROUP == gname]
        if len(gsn) == 0:
            continue
        rad = angular_sep_arcsec(center[0], center[1],
                                 gall.HOST_RA.to_numpy(),
                                 gall.HOST_DEC.to_numpy()).max() / 3600.0
        if args.limit:
            gsn = gsn.iloc[:args.limit]

        class A:
            smhm_inverse = "posterior"; logmh_max = 13.8; n_rand = 500
        cfg0 = des_full.make_cfg(A, center, rad + 0.25)
        tap = TapClient(cfg0.data.tap_url, cfg0.data.cache_dir)
        df = catalog.clean_and_merge(cfg0, *catalog.fetch_regional(cfg0, tap))
        cl = clu.fetch_clusters(cfg0,
                                lambda u: TapClient(u, cfg0.data.cache_dir))
        hm = HaloModel(cfg0.halo_model, cfg0.cosmo, 1.15)
        members = clu.assign_members(cfg0, df, cl, hm)
        est = make_estimator("nir1um_fsf", cfg0.cosmo)
        log(f"{gname}: catalog {len(df)}, {len(gsn)} SNe")
        for _, sn in gsn.iterrows():
            cfg = des_full.make_cfg(A, (sn.HOST_RA, sn.HOST_DEC), rad + 0.25)
            rows.append(run_sn(cfg, hm, est, df, members, sn, models,
                               args.n_mc, len(rows)))
            if len(rows) % 200 == 0:
                log(f"  {len(rows)} SNe")
    out = Path("output/des_full/closure_propagation.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    log(f"saved {out} ({len(rows)} SNe)")


def stage_survey(args, models):
    outdir = Path(f"output/{args.survey}")
    res = pd.read_csv(outdir / f"{args.survey}_kappa.csv")
    res = res[~res.clipped.astype(bool) & ~res.cluster_targeted.astype(bool)]
    reg = pd.read_csv(outdir / "regions.csv").set_index("region")
    cosmo = uf.make_cfg((0.0, 0.0), 1.0, 200).cosmo
    hm = HaloModel(uf.HaloModelConfig(), cosmo, uf.Z_SRC_MAX)
    est = make_estimator("nir1um_fsf", cosmo)
    rows = []
    groups = list(res.groupby("region"))
    if args.limit:
        groups = groups[:args.limit]
    for rid, grp in groups:
        rrow = reg.loc[rid]
        cfg0 = uf.make_cfg((rrow.ra, rrow.dec),
                           max(rrow.radius_deg + 0.25, 0.45), 200)
        tap = TapClient(cfg0.data.tap_url, cfg0.data.cache_dir)
        df = catalog.clean_and_merge(cfg0,
                                     *catalog.fetch_regional(cfg0, tap))
        cl = uf.local_clusters((rrow.ra, rrow.dec),
                               catalog.region_radius_deg(cfg0))
        members = (clu.assign_members(cfg0, df, cl, hm) if len(cl)
                   else np.zeros(len(df), dtype=bool))
        for _, sn in grp.iterrows():
            rows.append(run_sn(cfg0, hm, est, df, members, sn, models,
                               args.n_mc, len(rows)))
        if len(rows) % 200 < len(grp):
            log(f"  {args.survey}: {len(rows)}/{len(res)} SNe")
    out = outdir / "closure_propagation.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    log(f"saved {out} ({len(rows)} SNe)")


def stage_fit(args, models, nodes, bins):
    from latent_fit import load_merged, prep_arrays, sky_blocks, survey_paths
    from joint_fit import match_pairs
    rng = np.random.default_rng(1212)
    names = list(models)
    frames = []
    for survey, tag in (("des", "DES"), ("union3", "Union3"),
                        ("pantheon", "PantheonP")):
        kcsv, ncsv, _ = survey_paths(survey)
        d = load_merged(kcsv, noise_csv=ncsv)
        c = pd.read_csv(kcsv.parent / "closure_propagation.csv")
        c["CID"] = c.CID.astype(str)
        c = c.rename(columns={"P": "Pc"})
        d = d.merge(c.drop(columns=["zHD"]), on="CID").reset_index(drop=True)
        f = {"compilation": tag, "zbin": [f"{tag}|{z}" for z in d.zbin],
             "kext": d.kappa_ext.to_numpy(), "y": d.hr.to_numpy(),
             "MUERR": d.MUERR.to_numpy(), "HOST_RA": d.HOST_RA,
             "HOST_DEC": d.HOST_DEC, "zHD": d.zHD,
             "cm": (d.Tpost - d.P).to_numpy()}
        for cs in ("classical", "berkson"):
            _, _, _, s2c, s2b, sig2y, _ = prep_arrays(d, 0.79,
                                                      cluster_scatter=cs)
            f[f"s2c_{cs}"], f[f"s2b_{cs}"] = s2c, s2b
            f[f"sig2y_{cs}"] = sig2y
        for m in names:
            f[f"d_{m}"] = (d[f"P_{m}"] - d.Pc).to_numpy()
        frames.append(pd.DataFrame(f))
    d = pd.concat(frames, ignore_index=True)
    n = len(d); parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for ca, cb in (("DES", "Union3"), ("Union3", "PantheonP"),
                   ("DES", "PantheonP")):
        for i, j in match_pairs(d, ca, cb):
            parent[find(i)] = find(j)
    comp = np.array([find(i) for i in range(n)])
    sig = d.MUERR.to_numpy()
    rep = d.iloc[[np.flatnonzero(comp == u)[np.argmin(sig[comp == u])]
                  for u in np.unique(comp)]].reset_index(drop=True)

    def amplitudes(s, label):
        zb = s.zbin.to_numpy()
        out = {"n": int(len(s))}

        def one(x, tag):
            b, e = bootstrap_slope(x, s.y.to_numpy(), s.MUERR.to_numpy(),
                                   rng, n_boot=400, cells=zb)
            r = {"weighted": [b / SLOPE_TH, e / abs(SLOPE_TH)]}
            for cs in ("classical", "berkson"):
                f = fit_amplitude(x, s[f"s2c_{cs}"].to_numpy(), zb,
                                  s.y.to_numpy(),
                                  s[f"sig2y_{cs}"].to_numpy(),
                                  s2_berk=s[f"s2b_{cs}"].to_numpy())
                r[f"latent_{cs}"] = [f["A"], f["A_err_post"]]
            out[tag] = r
            return r

        k = s.kext.to_numpy()
        one(k, "point_prediction")
        base = one(k + s.cm.to_numpy(), "conditional_mean")
        for m in names:
            r = one(k + s[f"d_{m}"].to_numpy(), m)
            r["mean_factor_on_galaxy_tier"] = float(
                1.0 + s[f"d_{m}"].sum() / s.Pc.sum()) if "Pc" in s else None
        log(f"{label:10s} weighted: point {out['point_prediction']['weighted'][0]:.3f}"
            f" | cond-mean {base['weighted'][0]:.3f} | "
            + " | ".join(f"{m} {out[m]['weighted'][0]:.3f}" for m in names))
        log(f"{'':10s} latent (classical / Berkson): cond-mean "
            f"{base['latent_classical'][0]:.3f} / {base['latent_berkson'][0]:.3f} | "
            + " | ".join(f"{m} {out[m]['latent_classical'][0]:.3f} / "
                         f"{out[m]['latent_berkson'][0]:.3f}" for m in names))
        return out

    res = {"closure_bins": bins.to_dict(orient="records"), "nodes": nodes,
           "logms_min": LOGMS_MIN,
           "note": ("closure-corrected rows replace the conditional-mean "
                    "correction: the closure ratio is measured against the "
                    "point prediction and already contains it")}
    for tag in ("DES", "Union3", "PantheonP"):
        res[tag] = amplitudes(d[d.compilation == tag], tag)
    res["joint"] = amplitudes(rep, "JOINT")
    OUT_JSON.write_text(json.dumps(res, indent=2, default=float))
    log(f"saved {OUT_JSON}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--survey", default="des",
                    choices=("des", "union3", "pantheon"))
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--n-mc", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    models, nodes, bins = build_models()
    if args.fit:
        stage_fit(args, models, nodes, bins)
    elif args.survey == "des":
        stage_des(args, models)
    else:
        stage_survey(args, models)


if __name__ == "__main__":
    main()
