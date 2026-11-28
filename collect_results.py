"""Collect per-MDP scaled returns saved by the authors' evaluation script into CSV files.

Writes
  results/per_mdp_scaled_returns.csv : seed, condition, num_prefs, method, mdp, scaled_return, near_optimal
  results/my_results.csv             : one row per (condition, num_prefs, method) with the paper value
                                       (read from Fig. 3 of the paper), our per-seed values, mean and std.
A policy is near-optimal when its scaled return is >= 0.9 (same threshold as the authors' code).
"""
import glob, os, re
import numpy as np
import pandas as pd

MDP_START, MDP_END = int(os.environ.get("MDP_START", 100)), int(os.environ.get("MDP_END", 105))
METHODS = {"argmax(A*_hat(s,a))": "greedy A*hat", "r_hat=A*_hat(s,a)": "greedy Q* (r = A*hat)"}
# Values read from Fig. 3 (noiseless preferences, 30 MDPs) of Knox et al., AAAI 2024; approximate (+/- 2 pp).
PAPER = {
    ("with_abs", 1000, "greedy A*hat"): 43.3, ("no_abs", 1000, "greedy A*hat"): 50.0,
    ("with_abs", 1000, "greedy Q* (r = A*hat)"): 26.7, ("no_abs", 1000, "greedy Q* (r = A*hat)"): 0.0,
    ("with_abs", 3000, "greedy A*hat"): 66.7, ("no_abs", 3000, "greedy A*hat"): 80.0,
    ("with_abs", 3000, "greedy Q* (r = A*hat)"): 56.7, ("no_abs", 3000, "greedy Q* (r = A*hat)"): 0.0,
}

rows = []
for f in sorted(glob.glob("data/results/scaled_returns/_fig3_seed*_n_epochs=1000_*.npy")):
    name = os.path.basename(f)
    m = re.match(r"_fig3_seed(\d+)_(with_abs|no_abs)_n_epochs=1000_regret_pr_mode=deterministic_(.+)_scaled_returns_num_prefs=(\d+)\.npy", name)
    if not m:
        continue
    seed, cond, method_key, n = int(m.group(1)), m.group(2), m.group(3), int(m.group(4))
    vals = np.load(f, allow_pickle=True)
    for k, v in enumerate(vals):
        rows.append(dict(seed=seed, condition=cond, num_prefs=n, method=METHODS[method_key],
                         mdp=MDP_START + k, scaled_return=float(v), near_optimal=int(float(v) >= 0.9)))

per = pd.DataFrame(rows).sort_values(["condition", "num_prefs", "method", "seed", "mdp"])
os.makedirs("results", exist_ok=True)
per.to_csv("results/per_mdp_scaled_returns.csv", index=False)

pct = (per.groupby(["condition", "num_prefs", "method", "seed"])["near_optimal"].mean() * 100).rename("pct").reset_index()
out = []
for (cond, n, meth), g in pct.groupby(["condition", "num_prefs", "method"]):
    seeds = g.sort_values("seed")["pct"].to_numpy()
    paper = PAPER[(cond, n, meth)]
    mean, std = seeds.mean(), seeds.std(ddof=1) if len(seeds) > 1 else 0.0
    out.append(dict(condition=cond, num_prefs=n, method=meth, paper_pct=paper,
                    my_pct_seed0=seeds[0] if len(seeds) > 0 else np.nan,
                    my_pct_seed1=seeds[1] if len(seeds) > 1 else np.nan,
                    my_pct_seed2=seeds[2] if len(seeds) > 2 else np.nan,
                    my_pct_mean=round(mean, 1), my_pct_std=round(std, 1),
                    diff_pp=round(mean - paper, 1), n_seeds=len(seeds), n_mdps=MDP_END - MDP_START))
summary = pd.DataFrame(out)
summary.to_csv("results/my_results.csv", index=False)
print(summary.to_string(index=False))
