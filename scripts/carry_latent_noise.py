#!/usr/bin/env python
"""Latent-noise table for a re-released compilation without redrawing the
Monte Carlo for unchanged sight lines.

The per-SN classical/Berkson noise variances depend on the sight line and
the source redshift only, not on the supernova distances. When a
compilation is re-released (Union3 -> Union3.1) almost every sight line is
unchanged, so the existing rows are carried over by position
(< 1.5 arcsec, |dz| <= 0.005) and only the remaining sight lines are
computed, with the same code path as latent_fit.stage_noise_survey. This
keeps the comparison free of Monte Carlo reseeding.

Run (after union3_full.py) with the previous catalogue and noise table,
e.g. extracted with git show <commit>:output/union3/union3_kappa.csv:
    SNKAPPA_TAP_OFFLINE=1 .venv/bin/python scripts/carry_latent_noise.py \\
        OLD_union3_kappa.csv OLD_latent_noise.csv
Writes output/union3/latent_noise.csv.
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter("ignore")
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import latent_fit as lf, union3_full as uf
from snkappa import catalog, clusters as clu
from snkappa.datalab import TapClient
from snkappa.halos import HaloModel
from snkappa.stellar import make_estimator
old_k, old_n = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
old_n["CID"] = old_n.CID.astype(str)
res = pd.read_csv("output/union3/union3_kappa.csv")
reg = pd.read_csv("output/union3/regions.csv").set_index("region")
idx = []
for r, d in zip(res.HOST_RA.values, res.HOST_DEC.values):
    sep = np.hypot((old_k.HOST_RA.values - r) * np.cos(np.radians(d)), old_k.HOST_DEC.values - d) * 3600
    j = int(np.argmin(sep)); idx.append(j if sep[j] < 1.5 else -1)
idx = np.array(idx)
dz = np.array([abs(res.zHD.values[i] - old_k.zHD.values[j]) if j >= 0 else np.inf for i, j in enumerate(idx)])
carry = dz <= 0.005
on = old_n.set_index("CID")
rows = {}
for i in np.flatnonzero(carry):
    r = on.loc[str(old_k.CID.values[idx[i]])].to_dict()
    r["CID"] = res.CID.values[i]; r["zHD"] = float(res.zHD.values[i])
    # the zero-point term is a property of the new run's randoms
    r["var_zp"] = res.rand_sig.values[i] ** 2 / max(int(res.n_rand_ok.values[i]), 1)
    rows[i] = r
need = res[~carry]
print(f"carried {int(carry.sum())}; computing {len(need)} fresh in regions {sorted(need.region.unique())}", flush=True)
rng = np.random.default_rng(27182)
cosmo = uf.make_cfg((0.0, 0.0), 1.0, 200).cosmo
hm = HaloModel(uf.HaloModelConfig(), cosmo, uf.Z_SRC_MAX)
est = make_estimator("nir1um_fsf", cosmo)
for rid, grp in need.groupby("region"):
    rrow = reg.loc[rid]
    cfg0 = uf.make_cfg((rrow.ra, rrow.dec), max(rrow.radius_deg + 0.25, 0.45), 200)
    tap = TapClient(cfg0.data.tap_url, cfg0.data.cache_dir)
    df = catalog.clean_and_merge(cfg0, *catalog.fetch_regional(cfg0, tap))
    cl = uf.local_clusters((rrow.ra, rrow.dec), catalog.region_radius_deg(cfg0))
    members = clu.assign_members(cfg0, df, cl, hm) if len(cl) else np.zeros(len(df), dtype=bool)
    for i, sn in grp.iterrows():
        rows[i] = lf.noise_for_sn(cfg0, hm, est, df, members, cl, sn, rng, 64)
    print(f"  region {rid}: {len(grp)} done", flush=True)
out = pd.DataFrame([rows[i] for i in range(len(res))])[list(old_n.columns)]
assert len(out) == len(res) and (out.CID.values == res.CID.values).all()
out.to_csv("output/union3/latent_noise.csv", index=False)
fresh = out[~carry]
print("fresh rows vs carried medians:", {c: (float(fresh[c].median()), float(out[carry][c].median())) for c in ["rvar_gal_cl","rvar_gal_tot","rvar_cl_cl","rvar_cl_tot"]})
print("saved output/union3/latent_noise.csv", len(out))
