#!/usr/bin/env python
"""Does the latent-variable regression recover a known amplitude, and
does its quoted error cover the truth?

Simulated data are built on the REAL design of the joint fit: the same
2917 sight lines, cells, per-SN classical and Berkson noise variances and
residual variances. Only the latent convergence, the noise realizations
and the residuals are drawn, from the generative model the fit assumes:

    xi_i      = latent deviation from the cell mean, variance tau_b^2
    x_i       = xi_i + N(0, s2_classical_i)      the prediction
    kappa_i   = xi_i + N(0, s2_berkson_i)        what lenses the SN
    y_i       = alpha_b - (5/ln10) A_true kappa_i + N(0, sigma_y_i^2)

with tau_b^2 the value the fit estimates from the data. Three latent
distributions: Gaussian; "empirical" (the real, positively skewed
within-cell kappa distribution, reshuffled among sight lines and rescaled
to variance tau_b^2); and "matched" (each sight line keeps its own
shrunk real kappa, rescaled to variance tau_b^2, so the real association
between a large convergence and a large noise variance is preserved --
the realistic case, and the one whose error should match the data's).

Reported per configuration: mean and scatter of the recovered amplitude,
the mean posterior error and its 1- and 2-sigma coverage, the coverage an
error with a bootstrap term added in quadrature would have (it
over-covers, which is why the fit does not do that), the weighted-fit
attenuation, and the amplitude when the Berkson variance is misclassified
as classical.

Also: the 0.5-degree spatial block bootstrap of the real joint latent
fit against independent resampling. Their ratio is the inflation the fit
applies to its posterior width for prediction noise shared between
neighbouring sight lines (overlapping apertures), which the simulations,
with independent noise, do not contain.

Run: .venv/bin/python scripts/latent_recovery.py
Output: output/joint/latent_recovery.json (tracked)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from snkappa.fitting import weighted_slope
from snkappa.latent import (SLOPE_TH, bin_codes, bin_tau2, center_in_bins,
                            fit_amplitude)
from joint_latent import joint_frame
from latent_fit import sky_blocks

OUT = Path("output/joint/latent_recovery.json")
N_SIM = 400          # fits per configuration
N_SIM_BOOT = 100     # of which also get a bootstrap scatter
N_BOOT = 60
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


def simulate(r, tau2, codes, a_true, kind, rng):
    n = len(r)
    if kind == "gauss":
        xi = rng.standard_normal(n) * np.sqrt(tau2)
    elif kind == "matched":
        xc = center_in_bins(r.x.to_numpy(), codes)
        sh = tau2 / (tau2 + r.s2c.to_numpy()) * xc
        xi = np.empty(n)
        for c in np.unique(codes):
            m = codes == c
            sd = sh[m].std()
            xi[m] = (sh[m] - sh[m].mean()) * (np.sqrt(tau2[m][0]) / sd
                                              if sd > 0 else 0.0)
    else:
        # real within-cell shape (skewed), rescaled to variance tau_b^2
        xc = center_in_bins(r.x.to_numpy(), codes)
        xi = np.empty(n)
        for c in np.unique(codes):
            m = np.flatnonzero(codes == c)
            pick = xc[rng.choice(m, m.size, replace=True)]
            sd = pick.std()
            xi[m] = (pick - pick.mean()) * (np.sqrt(tau2[m][0]) / sd
                                            if sd > 0 else 0.0)
    x = xi + rng.standard_normal(n) * np.sqrt(r.s2c.to_numpy())
    kappa = xi + rng.standard_normal(n) * np.sqrt(r.s2b.to_numpy())
    alpha = rng.normal(0.0, 0.02, codes.max() + 1)[codes]
    y = alpha + SLOPE_TH * a_true * kappa \
        + rng.standard_normal(n) * np.sqrt(r.sig2y.to_numpy())
    return x, y


def configuration(r, tau2, codes, a_true, kind, rng):
    zb = r.zbin.to_numpy()
    s2c, s2b, sig2y = (r.s2c.to_numpy(), r.s2b.to_numpy(),
                       r.sig2y.to_numpy())
    grid = np.linspace(-3.0, 5.0, 801)
    A, e_post, e_tot, A_w, A_mis = [], [], [], [], []
    for k in range(N_SIM):
        x, y = simulate(r, tau2, codes, a_true, kind, rng)
        boot = k < N_SIM_BOOT
        f = fit_amplitude(x, s2c, zb, y, sig2y, rng=rng if boot else None,
                          n_boot=N_BOOT, s2_berk=s2b, grid=grid)
        A.append(f["A"]); e_post.append(f["A_err_post"])
        if boot:
            e_tot.append(np.hypot(f["A_err_post"], f["A_err_boot"]))
        A_w.append(weighted_slope(x, y, np.sqrt(sig2y), cells=zb)[0]
                   / SLOPE_TH)
        if k < 100:
            A_mis.append(fit_amplitude(x, s2c + s2b, zb, y, sig2y,
                                       grid=grid)["A"])
    A, e_post, e_tot = np.array(A), np.array(e_post), np.array(e_tot)
    out = {
        "a_true": a_true, "latent": kind, "n_sim": N_SIM,
        "A_mean": float(A.mean()),
        "A_mean_err": float(A.std() / np.sqrt(N_SIM)),
        "A_scatter": float(A.std()),
        "err_posterior_mean": float(e_post.mean()),
        "coverage_posterior": float(np.mean(np.abs(A - a_true) < e_post)),
        "coverage_posterior_2sigma": float(np.mean(
            np.abs(A - a_true) < 2 * e_post)),
        "err_with_bootstrap_added_mean": float(e_tot.mean()),
        "coverage_with_bootstrap_added": float(np.mean(
            np.abs(A[:N_SIM_BOOT] - a_true) < e_tot)),
        "weighted_A_mean": float(np.mean(A_w)),
        "weighted_A_scatter": float(np.std(A_w)),
        "A_all_classical_mean": float(np.mean(A_mis)),
    }
    log(f"A_true={a_true} {kind:9s}: A = {out['A_mean']:.3f} +- "
        f"{out['A_mean_err']:.3f} (scatter {out['A_scatter']:.3f}; "
        f"posterior err {out['err_posterior_mean']:.3f}, cover "
        f"{out['coverage_posterior']:.2f} / "
        f"{out['coverage_posterior_2sigma']:.2f}; with bootstrap added "
        f"{out['err_with_bootstrap_added_mean']:.3f}, cover "
        f"{out['coverage_with_bootstrap_added']:.2f})"
        f" | weighted {out['weighted_A_mean']:.3f} | all-classical "
        f"{out['A_all_classical_mean']:.3f}")
    return out


def main():
    rng = np.random.default_rng(20261202)
    r = joint_frame()
    zb = r.zbin.to_numpy()
    codes = bin_codes(zb)
    tau2 = bin_tau2(center_in_bins(r.x.to_numpy(), codes),
                    r.s2c.to_numpy(), zb)
    real = fit_amplitude(r.x.to_numpy(), r.s2c.to_numpy(), zb,
                         r.y.to_numpy(), r.sig2y.to_numpy(), rng=rng,
                         n_boot=400, s2_berk=r.s2b.to_numpy(),
                         blocks=sky_blocks(r))
    out = {"n": int(len(r)), "n_cells": int(codes.max() + 1),
           "real_fit": real,
           "mean_tau2": float(tau2.mean()),
           "mean_s2_classical": float(r.s2c.mean()),
           "mean_s2_berkson": float(r.s2b.mean()),
           "simulations": [], "note": (
               "simulations use the real design (cells, per-SN noise and "
               "residual variances) and the generative model the fit "
               "assumes; they test the estimator and its error, not the "
               "noise model itself")}
    log(f"real fit A = {real['A']:.3f} +- {real['A_err']:.3f} (posterior "
        f"{real['A_err_post']:.3f}; bootstrap scatter: independent "
        f"{real['A_err_boot']:.3f}, 0.5-deg blocks {real['A_err_block']:.3f}"
        f" -> x{real['shared_noise_inflation']:.2f}); N = {len(r)}, "
        f"cells = {out['n_cells']}")
    for a_true in (1.0, 0.0):
        for kind in ("gauss", "empirical", "matched"):
            out["simulations"].append(
                configuration(r, tau2, codes, a_true, kind, rng))
    OUT.write_text(json.dumps(out, indent=2, default=float))
    log(f"saved {OUT}")


if __name__ == "__main__":
    main()
