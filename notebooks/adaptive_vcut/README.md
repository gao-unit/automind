# Stale E-cell spike cutoff (`v_cut`) in AutoMIND simulations

Status as of 2026-12-04. Branch `adaptive_vcut` (from `main` @ `36624ef`), pushed to `gao-unit/automind`.

## The bug

- `runners.construct_experiment_settings_adex` calls `b2_interface.set_adaptive_vcut` on the **template** params dict: `v_cut = v_thresh + 5*delta_T` = −40 mV at the defaults (−50, 2 mV).
- Sampled parameters are then inserted with `data_utils.fill_params_dict` (`runners.py` l. 284, l. 425, and the demo notebooks). It overwrites `v_thresh` and `delta_T` but never recomputes `v_cut`.
- `b2_models.py` uses `threshold="v > v_cut"` (l. 54, 86, 319, 359). Every simulation therefore ran with **E-cell `v_cut` = −40 mV**, while the prior has `v_thresh ~ U(−50, −30)` and `delta_T ~ U(0, 5)`.
- I cells are unaffected: their `v_thresh` and `delta_T` are not in the prior, so −40 mV is correct for them.
- No code path avoids it, in this repo or anywhere in the history of the original research repo `sbi-automind` (all 493 commits, back to the first AdEx experiment on 2021-06-23). Only fixed values passed through the constructor's `update_dict` get a correct `v_cut`, and no config fixes `v_thresh` or `delta_T`.
- All distributed params dicts (organoids, synthetic, mouse-hc, mouse-vis, heldout) contain `v_cut` = −40 mV.

## What the simulated model actually is

E cells follow AdEx dynamics with a **fixed spike cutoff at −40 mV**. When `v_thresh` > −40 mV, a cell spikes and resets before the exponential upstroke develops. It is then approximately adaptive LIF with threshold −40 mV, plus a subthreshold exponential depolarizing current. At the cutoff, that current relative to the leak current has median 0.02, 90th percentile 0.11 and maximum 0.32 across synthetic posterior samples. When `v_thresh` ≤ −40 mV, the cell is AdEx with an early cutoff: at `v_thresh + k·delta_T` with median k = 2.35, where the intended k is 5. When `delta_T` = 0 (AdLIF branch), `v_thresh` has no effect at all.

## Evidence (paired re-simulations, same seed, `v_cut` −40 vs. recomputed)

| | Organoid posterior | Synthetic posterior |
|---|---|---|
| P(`v_thresh` > −40) | 0.57 | 0.38 |
| P(correct `v_cut` > −40) | 0.87 | 0.84 |
| Pairs simulated (all with `v_thresh` > −40) | 10 | 10 |
| Main effect of the fix | lower rates in 9/10; regime changes for shifts ≳ 20 mV | 4/10 networks silent or nearly silent; log-PSD change exceeds the 90th-percentile posterior-predictive spread in 7/10 |

- The corrected model is less excitable.
- The size of the effect is not monotonic in the `v_cut` shift.
- Shipped re-runs of the synthetic samples reproduce the stored CSV burst features and PSDs exactly, which confirms that the released results used −40 mV.

## Assessment and decisions

- The inference is internally consistent: the training data, the NPE and the posterior predictives all come from the same simulator. What is wrong is the written model description and any biophysical reading of the `v_thresh` and `delta_T` posteriors.
- The paper makes no claims that depend on these two parameters; it only plots their marginals. **Decision: handle it as a correction notice.** Describe E cells as adaptive IF neurons with a fixed −40 mV spike threshold and an exponential subthreshold current. Rename `v_thresh` and `delta_T`, or state that `v_thresh` is not the spike threshold. Add a note to the figure captions showing their marginals.
- The main risk is to downstream users of the released checkpoints, who may infer a "threshold" and get a misleading answer.

## Open plan (not started)

1. Gated fix: in `b2_models.py`, `threshold = "v > v_thresh + 5*delta_T"` if `params_settings.get("adaptive_vcut", False)`, else `"v > v_cut"`. Set `adaptive_vcut: True` in `SIM_SETTINGS_DEFAULTS`. Old pickles lack the key and so keep the old behavior, and the released results stay reproducible.
2. A warning in `run_simulator` when `adaptive_vcut` is missing; a release note for the checkpoints; a public issue or changelog entry; credit to the person who reported the bug.
3. Correct database and estimators: pilot a few hundred prior samples with the fix, checking:
   - the silent and early-stopped fraction;
   - coverage of the summary features on target data;
   - Euler stability up to `v_cut` = −5 mV.

   Then re-simulate the full prior batch, reusing the old θ draws and seeds so the old and new databases are paired, and retrain.

## Files and running

- `0_vcut_comparison.py`: organoid posterior. Draws fresh samples for organoid recordings from `datasets/observations/organoid_summary.csv`; recordings where the nflows sampler fails numerically are skipped.
- `1_vcut_synthetic.py`: synthetic xos. Reuses the stored posterior samples and seeds from `7149324_MK1_summary_data_merged.csv`; burst features, rates and PSDs (0.5–495 Hz).
- `fig*.png` and `synthetic_fig*.png`: outputs as committed. The scripts write new figures to `datasets/vcut_sim_cache/`.
- The simulation caches (`datasets/vcut_sim_cache/*.pkl`) are gitignored. Without them, each script re-simulates 20 runs, about 5 minutes on 10 cores.
- To run: use the `automind_mini` env (Python 3.8) from the repo root, with `MPLBACKEND=Agg PYTHONPATH=$PWD python notebooks/adaptive_vcut/<script>.py`. `PYTHONPATH` is needed because an installed `automind` from `sbi-automind` would otherwise shadow this repo. Import `data_utils` before `analysis_utils` to avoid a circular import. Simulations run in a `fork` multiprocessing pool.
