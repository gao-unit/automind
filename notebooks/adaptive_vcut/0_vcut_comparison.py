# %% [markdown]
# # Effect of the stale `v_cut` on organoid posterior samples
#
# `construct_experiment_settings_adex` sets `v_cut = v_thresh + 5 * delta_T` on the template
# (-40 mV), and `fill_params_dict` never recomputes it, so every simulation behind the trained
# posterior used `v_cut = -40 mV` for E cells regardless of the sampled `v_thresh`, `delta_T`.
#
# Paired comparison: organoid posterior samples, each simulated twice with the same random
# seed, once as shipped (`v_cut = -40 mV`) and once with `v_cut` recomputed per sample.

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
import torch
from torch import Tensor

from automind.utils import data_utils, analysis_utils, dist_utils
from automind.sim import b2_interface, runners
from automind.inference import inferer

REPO = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path("../..")
plt.style.use(REPO / "assets/matplotlibrc")
torch.set_num_threads(1)

# %%
data_dir = str(REPO / "datasets/discovered_posterior_samples/organoids") + "/"
path_dict = data_utils.extract_data_files(
    data_dir, ["posterior.pickle", "params_dict_analysis_updated.pickle"]
)
posterior = data_utils.load_pickled(data_dir + path_dict["posterior"])
params_dict = data_utils.load_pickled(data_dir + path_dict["params_dict_analysis_updated"])
cols_features = list(posterior.x_bounds_and_transforms.keys())

df_real = pd.read_csv(REPO / "datasets/observations/organoid_summary.csv", index_col=0)[
    cols_features
].dropna()
print(f"{len(df_real)} organoid recordings, features: {cols_features}")
print("template v_cut (E, I):", params_dict["params_Epop"]["v_cut"], params_dict["params_Ipop"]["v_cut"])


# %%
def target_to_tensor(df_xo: pd.DataFrame) -> Tensor:
    df_pre, _, _, _ = dist_utils.preproc_dataframe(
        df_xo, posterior.x_bounds_and_transforms, drop_nans=False, replace_infs=True
    )
    xo = df_pre.iloc[0][cols_features].values.astype(float)
    return posterior.x_standardizing_func(Tensor(xo[None, :]))


def sample_posterior(df_xo: pd.DataFrame, n: int) -> pd.DataFrame:
    cfg = {"name": "vcut_NPE", "oversample_factor": 200, "do_sample_map": False, "do_sample_pmean": False}
    df_s, _ = inferer.sample_from_posterior(
        posterior=posterior, prior=posterior, num_samples=n, x_o=target_to_tensor(df_xo), cfg_algorithm=cfg
    )
    return df_s


# %% [markdown]
# ## How much posterior mass is affected
# Pool posterior samples over a random subset of organoid recordings.

# %%
batch_seed = 20261204
data_utils.set_all_seeds(batch_seed)
n_targets, n_per_target = 20, 100
target_idx = np.random.choice(len(df_real), n_targets, replace=False)

pooled = []
for i in target_idx:
    try:
        df_s = sample_posterior(df_real.iloc[[i]].reset_index(drop=True), n_per_target)
    except AssertionError:  # nflows spline inverse fails numerically for some targets
        print(f"sampling failed for target {df_real.index[i]}, skipped")
        continue
    pooled.append(df_s.assign(target=df_real.index[i]))
df_pool = pd.concat(pooled, ignore_index=True)
vt, dT = df_pool["params_Epop.v_thresh"], df_pool["params_Epop.delta_T"]
vcut_correct = vt + 5 * dT
print(f"P(v_thresh > -40 mV) = {(vt > -40).mean():.2f}")
print(f"P(correct v_cut > -40 mV) = {(vcut_correct > -40).mean():.2f}")

fig, axs = plt.subplots(1, 2, figsize=(4, 1.6))
axs[0].plot(vt, dT, ".", ms=1.5, color="0.3", alpha=0.5)
vv = np.linspace(-50, -30, 2)
axs[0].plot(vv, (-40 - vv) / 5, "r-", lw=1)
axs[0].set(xlabel="v_thresh (mV)", ylabel="delta_T (mV)", title="Posterior samples; red: v_cut correct")
axs[1].hist(vcut_correct + 40, bins=40, color="0.3")
axs[1].axvline(0, color="r", lw=1)
axs[1].set(xlabel="correct v_cut - (-40) (mV)", ylabel="Samples")

# %% [markdown]
# ## Paired simulations
# One sample with `v_thresh > -40 mV` from each of the first `n_sims` targets.

# %%
n_sims = 10
df_sel = (
    df_pool[df_pool["params_Epop.v_thresh"] > -40]
    .groupby("target", sort=False)
    .head(1)
    .iloc[:n_sims]
    .reset_index(drop=True)
)
seeds = np.sort(np.random.choice(n_sims * 100, n_sims, replace=False))
df_sel.insert(0, "params_settings.batch_seed", batch_seed)
df_sel.insert(1, "params_settings.random_seed", seeds)

pd_sim = copy.deepcopy(params_dict)
pd_sim["params_analysis"]["analysis_window"] = [0.1, None]
runs_shipped = data_utils.fill_params_dict(
    pd_sim, df_sel[[c for c in df_sel.columns if c.startswith("params")]], posterior.as_dict, n_sims
)
runs_fixed = copy.deepcopy(runs_shipped)
for p in runs_fixed:
    b2_interface.set_adaptive_vcut(p["params_Epop"])
    b2_interface.set_adaptive_vcut(p["params_Ipop"])

df_sel["v_cut_fixed"] = [float(p["params_Epop"]["v_cut"] / runners.b2.mV) for p in runs_fixed]
df_sel[["target", "params_Epop.v_thresh", "params_Epop.delta_T", "v_cut_fixed"]].round(2)

# %%
CACHE_DIR = REPO / "datasets/vcut_sim_cache"  # gitignored via /datasets/**
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def run_or_load(tag: str, runs: list[dict], force: bool = False) -> list[tuple]:
    cache_file = CACHE_DIR / f"{tag}_seed{batch_seed}_n{len(runs)}.pkl"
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


sims = {"shipped": run_or_load("shipped", runs_shipped), "fixed": run_or_load("fixed", runs_fixed)}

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
fig, axs = plt.subplots(n_sims, 1, figsize=(5, 0.5 * n_sims), sharex=True)
for i, ax in enumerate(axs):
    for k, col in [("shipped", "0.6"), ("fixed", "k")]:
        pr = results[k][i]["pop_rates"]
        ax.plot(pr["t_ds"], pr["avgpop_rate"], color=col, lw=0.4, label=k)
    ax.set_ylabel(f"{shift[i]:.0f}", rotation=0, labelpad=8)
axs[0].legend(loc="upper right", fontsize=4, frameon=False)
axs[-1].set_xlabel("Time (s)")
fig.supylabel("Population rate per sim; label: v_cut shift (mV)")

# %%
if __name__ == "__main__" and "__file__" in globals():
    out = REPO / "datasets/vcut_sim_cache"
    for i, num in enumerate(plt.get_fignums()):
        plt.figure(num).savefig(out / f"fig{i}.png", dpi=200)
