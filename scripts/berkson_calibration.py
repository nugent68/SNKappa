#!/usr/bin/env python
"""Is the point prediction the conditional mean convergence?

The latent regression treats SMHM and concentration scatter as Berkson
error: scatter the prediction has already marginalized, which adds
variance but does not bias the slope. That holds only if the point
prediction -- an NFW profile at the posterior-mean log halo mass and the
mean concentration -- equals the mean convergence over the halo
distributions. The profile is nonlinear in mass, so it need not.

For every analysed sight line this script evaluates, with common random
numbers (same photo-z draws; M* measurement error switched off):

  P      point prediction: SMHM and concentration scatter off
  T18    mean over the Gaussian 0.18 dex log M_h draw + concentration
         scatter that the noise Monte Carlo (latent_fit.py --noise) uses
  Tpost  mean over draws of log M_h from the full posterior
         P(log M_h | log M*) ∝ N(log M*; f(log M_h), sigma_SMHM) n(M_h)
         (mass-dependent width, skewed) + concentration scatter

and writes them, with the per-draw variances (plain and the robust
16-84 form used by the noise table), to
output/<survey>/berkson_calibration.csv. The fit stage regresses T on P
with the cells and weights of the amplitude fits and reports the
calibration factor c = dT/dP: the amplitude the data would give against
the conditional-mean prediction is A / c.

Run:  SNKAPPA_TAP_OFFLINE=1 .venv/bin/python scripts/berkson_calibration.py --survey des
      (also union3, pantheon; ~0.5 h each)
      .venv/bin/python scripts/berkson_calibration.py --fit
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
from snkappa.fitting import bootstrap_slope, demean_cells
from snkappa.halos import HaloModel
from snkappa.kappa import KappaEngine, angular_sep_arcsec
from snkappa.stellar import make_estimator
import des_full
import union3_full as uf

warnings.filterwarnings("ignore")
OUT_JSON = Path("output/joint/berkson_calibration.json")
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


class PosteriorSampler:
    """Quantile tables of P(log M_h | log M*) per halo-model z bin,
    built exactly as HaloModel._build_smhm_inverse builds its mean."""

    def __init__(self, hm):
        self.hm = hm
        self.g = np.linspace(9.5, 15.8, 500)
        self.ms = np.linspace(6.8, 12.6, 300)
        self.q = (np.arange(400) + 0.5) / 400
        self._tab = {}

    def _table(self, b):
        if b not in self._tab:
            from colossus.lss import mass_function
            hm = self.hm
            z = float(hm.zbins[b])
            f = hm._forward(self.g, z)
            hmf = mass_function.massFunction(
                10.0 ** self.g * hm._h, z, mdef="200c", model="despali16",
                q_out="dndlnM")
            sig = getattr(hm.cfg, "smhm_scatter_dex", 0.18)
            w = np.exp(-0.5 * ((self.ms[:, None] - f[None, :]) / sig) ** 2) \
                * hmf[None, :]
            w /= np.clip(w.sum(axis=1, keepdims=True), 1e-300, None)
            mean = (w * self.g[None, :]).sum(axis=1)
            cdf = np.cumsum(w, axis=1)
            quant = np.array([np.interp(self.q, cdf[i], self.g)
                              for i in range(self.ms.size)])
            self._tab[b] = quant - mean[:, None]
        return self._tab[b]

    def __call__(self, logms, b, zscore):
        from scipy.special import ndtr
        tab = self._table(int(b))
        i = np.clip(np.rint((np.asarray(logms) - self.ms[0])
                            / (self.ms[1] - self.ms[0])).astype(int),
                    0, self.ms.size - 1)
        u = ndtr(np.asarray(zscore))
        j = np.clip((u * self.q.size).astype(int), 0, self.q.size - 1)
        return tab[i, j]


def three_passes(cfg, eng, memb, seed, sampler, n_mc):
    """(mean, variance) of the P, T18 and Tpost draws for one sight line."""
    cfg.montecarlo.n_mc = n_mc
    keep = eng.mstar_scatter
    eng.mstar_scatter = 1e-4            # no classical (measurement) noise
    out = {}
    for tag, scatter_on, smp in (("P", False, None), ("T18", True, None),
                                 ("Tpost", True, sampler)):
        c = copy.deepcopy(cfg)
        if not scatter_on:
            c.halo_model.smhm_scatter_dex = 1e-4
            c.halo_model.c_scatter_dex = 1e-4
        d = montecarlo.mc_kappa_raw(c, eng, np.random.default_rng(seed),
                                    memb, smhm_draw=smp)
        out[tag] = float(d.mean())
        out[f"var_{tag}"] = float(d.var())
        # the robust (16-84) variance the noise table uses
        p16, p84 = np.percentile(d, [16, 84])
        out[f"rvar_{tag}"] = float((0.5 * (p84 - p16)) ** 2)
    eng.mstar_scatter = keep
    return out


def run_sn(cfg, hm, est, df, members, sn, sampler, n_mc, k):
    theta = angular_sep_arcsec(sn.HOST_RA, sn.HOST_DEC,
                               df.ra.to_numpy(), df.dec.to_numpy())
    in_ap = theta < des_full.APERTURE_ARCMIN * 60.0 + 30.0
    cfg.source.ra_src = float(sn.HOST_RA)
    cfg.source.dec_src = float(sn.HOST_DEC)
    cfg.source.z_src = float(sn.zHD)
    eng = KappaEngine(cfg, cfg.cosmo, hm, est, df[in_ap].reset_index(drop=True))
    r = three_passes(cfg, eng, members[in_ap], 77000 + k, sampler, n_mc)
    r.update(CID=sn.CID, zHD=float(sn.zHD))
    return r


def stage_des(args):
    res = pd.read_csv("output/des_full/des_all_kappa.csv")
    res = res[res.PROBIA > 0.9]
    rows = []
    for gname, (fields, center) in des_full.FIELD_GROUPS.items():
        gall = pd.read_csv("output/des_full/des_all_kappa.csv")
        gall = gall[gall.GROUP == gname]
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
        sampler = PosteriorSampler(hm)
        log(f"{gname}: catalog {len(df)}, {len(gsn)} SNe")
        for _, sn in gsn.iterrows():
            cfg = des_full.make_cfg(A, (sn.HOST_RA, sn.HOST_DEC), rad + 0.25)
            rows.append(run_sn(cfg, hm, est, df, members, sn, sampler,
                               args.n_mc, len(rows)))
            if len(rows) % 200 == 0:
                log(f"  {len(rows)} SNe")
    out = Path("output/des_full/berkson_calibration.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    log(f"saved {out} ({len(rows)} SNe)")


def stage_survey(args):
    outdir = Path(f"output/{args.survey}")
    res = pd.read_csv(outdir / f"{args.survey}_kappa.csv")
    res = res[~res.clipped.astype(bool) & ~res.cluster_targeted.astype(bool)]
    reg = pd.read_csv(outdir / "regions.csv").set_index("region")
    cosmo = uf.make_cfg((0.0, 0.0), 1.0, 200).cosmo
    hm = HaloModel(uf.HaloModelConfig(), cosmo, uf.Z_SRC_MAX)
    est = make_estimator("nir1um_fsf", cosmo)
    sampler = PosteriorSampler(hm)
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
            rows.append(run_sn(cfg0, hm, est, df, members, sn, sampler,
                               args.n_mc, len(rows)))
        if len(rows) % 200 < len(grp):
            log(f"  {args.survey}: {len(rows)}/{len(res)} SNe")
    out = outdir / "berkson_calibration.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    log(f"saved {out} ({len(rows)} SNe)")


def stage_fit(args):
    """Calibration factors c = dT/dP within the fit cells, per compilation
    and on the deduplicated joint set."""
    import joint_fit as jf
    rng = np.random.default_rng(4242)
    paths = {"DES": ("output/des_full/des_all_kappa.csv",
                     "output/des_full/berkson_calibration.csv"),
             "Union3": ("output/union3/union3_kappa.csv",
                        "output/union3/berkson_calibration.csv"),
             "PantheonP": ("output/pantheon/pantheon_kappa.csv",
                           "output/pantheon/berkson_calibration.csv")}
    frames, out = [], {}
    for comp, (kcsv, bcsv) in paths.items():
        if not Path(bcsv).exists():
            continue
        k = pd.read_csv(kcsv); b = pd.read_csv(bcsv)
        k["CID"] = k.CID.astype(str); b["CID"] = b.CID.astype(str)
        m = k.merge(b.drop(columns=["zHD"]), on="CID")
        m["compilation"] = comp
        frames.append(m)
    d = pd.concat(frames, ignore_index=True)

    def factors(s, label):
        cells = jf.cell_key(s)
        sig = s.MUERR.to_numpy()
        r = {"n": int(len(s))}
        for tag in ("T18", "Tpost"):
            b_, e_ = bootstrap_slope(s.P.to_numpy(), s[tag].to_numpy(), sig,
                                     rng, n_boot=500, cells=cells)
            # scatter of T about c*P within cells, relative to P's
            pd_ = demean_cells(s.P.to_numpy(), sig, cells)
            td_ = demean_cells(s[tag].to_numpy(), sig, cells)
            resid = td_ - b_ * pd_
            r[tag] = {"c": b_, "c_err": e_,
                      "resid_rms": float(resid.std()),
                      "corr": float(np.corrcoef(pd_, td_)[0, 1]),
                      "mean_ratio": float(s[tag].mean() / s.P.mean()),
                      "var_berkson_median": float(
                          np.median(s[f"var_{tag}"] - s.var_P))}
        r["P_vs_catalog_corr"] = float(np.corrcoef(
            s.P, s.kappa_gal_ext)[0, 1]) if "kappa_gal_ext" in s else None
        log(f"{label:10s} N={r['n']:4d}  c(T18)={r['T18']['c']:.3f}+-"
            f"{r['T18']['c_err']:.3f}  c(Tpost)={r['Tpost']['c']:.3f}+-"
            f"{r['Tpost']['c_err']:.3f}  corr={r['Tpost']['corr']:.3f}")
        return r

    for comp in d.compilation.unique():
        out[comp] = factors(d[d.compilation == comp], comp)
    # joint, deduplicated as in joint_fit.py
    n = len(d); parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for ca, cb in (("DES", "Union3"), ("Union3", "PantheonP"),
                   ("DES", "PantheonP")):
        if ca in out and cb in out:
            for i, j in jf.match_pairs(d, ca, cb):
                parent[find(i)] = find(j)
    comp_id = np.array([find(i) for i in range(n)])
    sig = d.MUERR.to_numpy()
    rep = d.iloc[[np.flatnonzero(comp_id == u)[np.argmin(sig[comp_id == u])]
                  for u in np.unique(comp_id)]]
    out["joint"] = factors(rep, "JOINT")
    # the cluster tier is marginalized in the prediction itself, so the
    # factor applies to the galaxy tier only: total = c*gal + cl
    g, c_ = rep.kappa_gal_ext.to_numpy(), rep.kappa_cl_ext.to_numpy()
    cells = jf.cell_key(rep); s_ = rep.MUERR.to_numpy()
    for tag in ("T18", "Tpost"):
        cc = out["joint"][tag]["c"]
        x_new = cc * g + c_
        b_, _ = bootstrap_slope(rep.kappa_ext.to_numpy(), x_new, s_, rng,
                                n_boot=50, cells=cells)
        out["joint"][tag]["c_total_prediction"] = b_
    log(f"joint: factor on the TOTAL prediction: T18 "
        f"{out['joint']['T18']['c_total_prediction']:.3f}, Tpost "
        f"{out['joint']['Tpost']['c_total_prediction']:.3f}")
    OUT_JSON.write_text(json.dumps(out, indent=2, default=float))
    log(f"saved {OUT_JSON}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--survey", default="des",
                    choices=("des", "union3", "pantheon"))
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--n-mc", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0,
                    help="SNe per DES group / number of regions (timing)")
    args = ap.parse_args()
    if args.fit:
        stage_fit(args)
    elif args.survey == "des":
        stage_des(args)
    else:
        stage_survey(args)


if __name__ == "__main__":
    main()
