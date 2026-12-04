# %% [markdown]
# # Stale `v_cut`: synthetic-xo posterior samples
#
# Same paired comparison as `0_vcut_comparison.py`, on posterior samples for the 25 synthetic
# observations. These come from the merged CSV, which holds the samples that were simulated for
# the paper together with their seeds, so the "shipped" re-runs should reproduce the stored
# summary statistics.

# %%
from __future__ import annotations

import copy
import pickle
from multiprocessing import get_context
from pathlib import Path
from time import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from automind.utils import data_utils, analysis_utils
from automind.sim import b2_interface, runners

REPO = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path("../..")
plt.style.use(REPO / "assets/matplotlibrc")

# %%
data_dir = REPO / "datasets/discovered_posterior_samples/synthetic"
params_dict = data_utils.load_pickled(data_dir / "7149324_MK1_params_dict_analysis_updated.pickle")
prior = data_utils.load_pickled(data_dir / "7149324_prior.pickle")
csv = data_dir / "7149324_MK1_summary_data_merged.csv"

cols_features = ["burst_interval_mean", "burst_interval_cv", "burst_width_mean", "burst_offset_time_mean"]
header = pd.read_csv(csv, nrows=0).columns
cols_psd = [c for c in header if c.startswith("psd_")]
usecols = ["x_o", "inference.type"] + [c for c in header if c.startswith("params_")] + cols_features + cols_psd
df_post = pd.read_csv(csv, usecols=usecols)
df_post = df_post[df_post["inference.type"] == "NPE_samples_prune_50"].reset_index(drop=True)
print(f"{len(df_post)} posterior samples over {df_post['x_o'].nunique()} synthetic xos")

# %% [markdown]
# ## How much posterior mass is affected

# %%
vt, dT = df_post["params_Epop.v_thresh"], df_post["params_Epop.delta_T"]
vcut_correct = vt + 5 * dT
print(f"P(v_thresh > -40 mV) = {(vt > -40).mean():.2f}")
print(f"P(correct v_cut > -40 mV) = {(vcut_correct > -40).mean():.2f}")

fig, axs = plt.subplots(1, 2, figsize=(4, 1.6))
axs[0].plot(vt, dT, ".", ms=1, color="0.3", alpha=0.3)
vv = np.linspace(-50, -30, 2)
axs[0].plot(vv, (-40 - vv) / 5, "r-", lw=1)
axs[0].set(xlabel="v_thresh (mV)", ylabel="delta_T (mV)", title="Posterior samples; red: v_cut correct")
axs[1].hist(vcut_correct + 40, bins=40, color="0.3")
axs[1].axvline(0, color="r", lw=1)
axs[1].set(xlabel="correct v_cut - (-40) (mV)", ylabel="Samples")

# %% [markdown]
# ## Paired simulations
# One sample with `v_thresh > -40 mV` from each of `n_sims` synthetic xos, with its original seeds.

# %%
n_sims = 10
rng = np.random.default_rng(20261204)
xos = rng.choice(df_post["x_o"].unique(), n_sims, replace=False)
df_aff = df_post[df_post["params_Epop.v_thresh"] > -40]
df_sel = pd.concat([df_aff[df_aff["x_o"] == x].sample(1, random_state=rng.integers(1e9)) for x in xos])
df_sel = df_sel.reset_index(drop=True)

seed_cols = ["params_settings.batch_seed", "params_settings.random_seed"]
param_cols = seed_cols + [c for c in df_sel.columns if c in prior.as_dict]
runs_shipped = data_utils.fill_params_dict(params_dict, df_sel[param_cols], prior.as_dict, n_sims)
runs_fixed = copy.deepcopy(runs_shipped)
for p in runs_fixed:
    b2_interface.set_adaptive_vcut(p["params_Epop"])
    b2_interface.set_adaptive_vcut(p["params_Ipop"])

df_sel["v_cut_fixed"] = [float(p["params_Epop"]["v_cut"] / runners.b2.mV) for p in runs_fixed]
print(df_sel[["x_o", "params_Epop.v_thresh", "params_Epop.delta_T", "v_cut_fixed"]].round(2))

# %%
CACHE_DIR = REPO / "datasets/vcut_sim_cache"  # gitignored via /datasets/**
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def run_or_load(tag: str, runs: list[dict], force: bool = False) -> list[tuple]:
    cache_file = CACHE_DIR / f"{tag}_n{len(runs)}.pkl"
    if cache_file.exists() and not force:
        with open(cache_file, "rb") as f:
            return pickle.load(f)
    b2_cache = str(CACHE_DIR / f".b2cache_{tag}")
    b2_interface.clear_b2_cache(b2_cache)
    b2_interface.set_b2_cache(b2_cache, True)
    t0 = time()
    with get_context("fork").Pool(len(runs)) as pool:
        sims = pool.map(runners.run_simulator, runs)
    print(f"\n{tag}: {time() - t0:.0f} s")
    b2_interface.clear_b2_cache(b2_cache)
    sims = [(s[0], s[1]) for s in sims]  # drop unused rate-monitor timeseries
    with open(cache_file, "wb") as f:
        pickle.dump(sims, f, protocol=5)
    return sims


sims = {
    "shipped": run_or_load("synthetic_shipped", runs_shipped),
    "fixed": run_or_load("synthetic_fixed", runs_fixed),
}

# %%
results = {k: [analysis_utils.compute_summary_features(s[1], s[0]) for s in v] for k, v in sims.items()}


def burst_stats(res: list[dict]) -> np.ndarray:
    out = np.full((len(res), len(cols_features)), np.nan)
    for i, rc in enumerate(res):
        if not rc["summary_bursts"][cols_features].empty:
            out[i] = rc["summary_bursts"][cols_features].values
    return out


def mean_rate(res: list[dict]) -> np.ndarray:
    return np.array([np.mean(rc["pop_rates"]["avgpop_rate"]) for rc in res])


stats = {k: burst_stats(v) for k, v in results.items()}
rates = {k: mean_rate(v) for k, v in results.items()}
print("bursting sims (shipped, fixed):", [int(np.isfinite(s).all(1).sum()) for s in stats.values()])

# Reproduction check: shipped re-runs vs the statistics stored in the CSV for the same seeds
stored = df_sel[cols_features].values.astype(float)
print("max |log10 rerun - log10 stored| per feature:")
print(np.nanmax(np.abs(np.log10(stats["shipped"]) - np.log10(stored)), axis=0).round(3))

# %%
shift = df_sel["v_cut_fixed"].values + 40
fig, axs = plt.subplots(1, len(cols_features) + 1, figsize=(7, 1.6))
panels = [(rates, "Mean population rate (Hz)")] + [
    ({k: v[:, j] for k, v in stats.items()}, c.replace("_", " ")) for j, c in enumerate(cols_features)
]
for ax, (d, label) in zip(axs, panels):
    x, y = d["shipped"], d["fixed"]
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    sc = ax.scatter(x[ok], y[ok], c=shift[ok], cmap="viridis", s=10, vmin=0, vmax=shift.max())
    if ok.any():
        lim = [min(x[ok].min(), y[ok].min()) / 1.5, max(x[ok].max(), y[ok].max()) * 1.5]
        ax.plot(lim, lim, "k-", lw=0.5)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim)
    ax.set(title=label, xlabel="v_cut = -40 mV")
axs[0].set_ylabel("v_cut recomputed")
fig.colorbar(sc, ax=axs[-1], label="v_cut shift (mV)")

# %%
order = np.argsort(shift)
fig, axs = plt.subplots(n_sims, 1, figsize=(5, 0.5 * n_sims), sharex=True)
for ax, i in zip(axs, order):
    for k, col in [("shipped", "0.6"), ("fixed", "k")]:
        pr = results[k][i]["pop_rates"]
        ax.plot(pr["t_ds"], pr["avgpop_rate"], color=col, lw=0.4, label=k)
    ax.set_ylabel(f"{shift[i]:.0f}", rotation=0, labelpad=8)
axs[0].legend(loc="upper right", fontsize=4, frameon=False)
axs[-1].set_xlabel("Time (s)")
fig.supylabel("Population rate per sim; label: v_cut shift (mV)")

# %% [markdown]
# ## PSDs
# Excitatory population-rate PSDs (the row stored in the CSV), restricted to the band the synthetic posterior was trained on.

# %%
f_axis = data_utils.decode_df_float_axis(cols_psd)
f_lo, f_hi = 0.5, 495  # freq_bounds of the synthetic posterior
f_sel = (f_axis >= f_lo) & (f_axis <= f_hi)


def log_psd(res: list[dict]) -> np.ndarray:
    return np.log10(np.vstack([rc["summary_psd"].loc["exc_rate", cols_psd].values.astype(float) for rc in res]))[:, f_sel]


lpsd = {k: log_psd(v) for k, v in results.items()}
lpsd_stored = np.log10(df_sel[cols_psd].values.astype(float))[:, f_sel]
print("PSD reproduction, max |log10 rerun - log10 stored|:", np.abs(lpsd["shipped"] - lpsd_stored).max().round(3))

fig, axs = plt.subplots(2, n_sims // 2, figsize=(7, 2.6), sharex=True)
for ax, i in zip(axs.flat, order):
    ax.semilogx(f_axis[f_sel], lpsd["shipped"][i], color="0.6", lw=0.6, label="v_cut = -40 mV")
    ax.semilogx(f_axis[f_sel], lpsd["fixed"][i], color="k", lw=0.6, label="v_cut recomputed")
    ax.set_title(f"{df_sel['x_o'][i]}, shift {shift[i]:.0f} mV", fontsize=5)
for ax in axs[-1]:
    ax.set_xlabel("Frequency (Hz)")
for ax in axs[:, 0]:
    ax.set_ylabel("log10 power")
axs[0, 0].legend(fontsize=4, frameon=False)

# %% [markdown]
# Scale for the differences: RMS log-PSD distance between the shipped re-run and the other posterior
# predictive samples for the same xo, which were also simulated with `v_cut = -40 mV`.

# %%
rms = lambda a, b: np.sqrt(np.nanmean((a - b) ** 2, axis=-1))
rows = []
for i in range(n_sims):
    pp = np.log10(df_post.loc[df_post["x_o"] == df_sel["x_o"][i], cols_psd].values.astype(float))[:, f_sel]
    pp = pp[np.isfinite(pp).all(1)]
    rows.append(
        {
            "x_o": df_sel["x_o"][i],
            "v_cut_shift": shift[i],
            "rms_fixed_vs_shipped": rms(lpsd["fixed"][i], lpsd["shipped"][i]),
            "rms_pp_median": np.median(rms(pp, lpsd["shipped"][i])),
            "rms_pp_90pct": np.percentile(rms(pp, lpsd["shipped"][i]), 90),
        }
    )
pd.DataFrame(rows).sort_values("v_cut_shift").round(2)

# %%
if __name__ == "__main__" and "__file__" in globals():
    print(pd.DataFrame(rows).sort_values("v_cut_shift").round(2).to_string())
    for i, num in enumerate(plt.get_fignums()):
        plt.figure(num).savefig(CACHE_DIR / f"synthetic_fig{i}.png", dpi=200)
