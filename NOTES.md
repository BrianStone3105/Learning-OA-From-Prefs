# Reproduction notes

A log of everything tried, in order, including what failed. Nothing has been deleted. The full terminal output of each step is in `logs/`.

Environment: Google Colab free tier, CPU runtime (no GPU was assigned or needed), Python 3.13, 2 vCPUs, 12 GB RAM. Date: 28 Nov 2026. See SETUP.md.

## Chosen result

Fig. 3 of the paper (noiselessly generated preferences): percentage of MDPs in which the derived policy is near-optimal (scaled return >= 0.9), for *greedy Â\** and *greedy Q\* with r = Â\**, trained on preference datasets that do or do not include segments with transitions from the absorbing state. The paper's claim is that greedy Â\* works in both cases, while using Â\* as a reward only works when absorbing-state transitions are included (0% near-optimal without them).

## Attempt 1: install exactly as the README says (failed)

`pip install -r requirements.txt` (log: `logs/01_pip_install_attempt1.log`)

```
ERROR: Ignored the following versions that require a different python version: 2.0.0 Requires-Python >=3.9,<3.13
ERROR: Could not find a version that satisfies the requirement mkl-fft==1.3.1 (from versions: 2.1.1, ... 2.4.0)
ERROR: No matching distribution found for mkl-fft==1.3.1
```

Cause: `requirements.txt` is a `pip freeze` of a 2023 Anaconda environment. It pins conda-only builds (`mkl-fft`, `mkl-random`, `mkl-service`, `brotlipy`) and `torch==2.0.0`, which has no wheels for Python 3.13 (the current Colab Python). The README gives no Python version.

## Fix 1 / Attempt 2: use Colab's preinstalled packages (worked)

Checked which third-party packages the code imports (`grep` over `learn_advantage/`): only `numpy`, `scipy`, `torch` and `matplotlib`. All are preinstalled on Colab (numpy 2.4.6, scipy 1.16.3, torch 2.14.1+cpu, matplotlib 3.10.0). Skipped the pinned install. A timing probe on 2 MDPs with 1,000 preferences ran without errors in 60 s (`logs/02_attempt2_probe.log`). A probe with 3,000 preferences on 1 MDP took 82 s (`logs/03_probe_3000prefs.log`). No numpy-2 or torch-2.x incompatibility appeared in the training or evaluation code.

## Fix 2: evaluation script crashed with FileNotFoundError (fixed with a flag)

Running the evaluation step from the authors' script (`learn_advantage.analysis.get_scaled_returns`) on the probe failed (`logs/04_probe_scaled_returns.log`):

```
FileNotFoundError: ... probe_100_True_regret_pr_mode=sigmoid_extended_SF=True_..._num_prefs=1000_rew_vects.npy
```

Cause: by default the evaluator loops over both preference generators (`deterministic` and `sigmoid` = stochastic). The authors' script trains both before evaluating, but this reproduction trains only the noiseless (deterministic) one. Fix: pass `--modes deterministic` to the evaluator. After this it ran (`logs/05_probe_scaled_returns_modes_fix.log`, `logs/06_probe3000_scaled_returns.log`).

## Fix 3: no way to vary the random seed (code patch, two lines)

The training code fixes its seeds (`np.random.seed(n_runs)` per MDP in `advantage_learning_exp_handler.py`, and `torch.manual_seed(0)` in `algorithms/advantage_learning.py`). Running 3 seeds needed an optional `SEED` environment variable:

```diff
-            np.random.seed(n_runs)
+            np.random.seed(n_runs + 1000 * int(os.environ.get("SEED", "0")))
-    torch.manual_seed(0)  # for exact reproducibility
+    torch.manual_seed(int(os.environ.get("SEED", "0")))  # for exact reproducibility (SEED env var added for this reproduction)
```

`SEED=0` (or unset) is identical to the original code. The seed changes which preference pairs are sampled and the weight initialisation. The MDPs stay the same.

## Issue 4: printed "% near optimal" is wrong in the authors' evaluator (worked around, code not changed)

The evaluator prints e.g. `Greedy A*_hat model % near optimal: 0.01` when 1 of 1 MDPs is near-optimal. The cause is operator precedence in `get_scaled_returns.py`:

```python
oaf_num_near_opts /= (end_MDP - start_MDP) * 100   # divides by N*100 instead of computing count/N*100
```

The printed percentages are therefore 100^2 times too small, divided by N. The saved per-MDP scaled returns are correct, so `collect_results.py` recomputes the percentages from the saved `.npy` files using the same 0.9 threshold. The authors' file was not edited.

## Issue 5: runtime longer than the TEST flag suggests

The README says the `TEST` flag needs "a few hours on a CPU" for the full figure set. Probes showed about 30 s per MDP at 1,000 preferences and 82 s per MDP at 3,000 (single process). To fit the assignment's budget:

- 5 MDPs instead of 30 (the authors' TEST mode uses 10).
- Preference set sizes 1,000 and 3,000 only.
- Noiseless preferences only.

MDP 102 turned out to be much slower than the others: about 7.5 min at 1,000 preferences and 9.5 min at 3,000, against about 40 s for the other MDPs. Running 2 jobs in parallel on the 2 vCPUs also slowed each job (torch uses several threads; load average about 2.7). In total, training plus evaluation for 3 seeds x 2 conditions took **2 h 09 min** of wall-clock time (14:51 to 17:01 UTC; `logs/run_reproduction_main.log`). That is above the assignment's 1-hour target. One seed takes about 40 min. MDP 102 was not dropped to save time, because removing an MDP for being slow could bias the result.

## Fix 6: my runner passed an unsupported flag to the evaluator (fixed)

`run_reproduction.sh` passed `--dont_include_absorbing_transitions` to `get_scaled_returns`, which does not accept it:

```
get_scaled_returns.py: error: unrecognized arguments: --dont_include_absorbing_transitions
```

This only affected the evaluation step of the three "no absorbing" jobs. Their training had already finished and saved the weights. The failed logs are kept as `logs/eval_fig3_seed{0,1,2}_no_abs_FAILED_unrecognized_flag.log`. The evaluations were re-run without the flag (`logs/eval_fig3_seed*_no_abs.log`), and the flag was removed from the evaluation call in `run_reproduction.sh`.

## Check 7: are the newer library versions to blame? (no)

Because the results were far below the paper, the authors' original core versions were rebuilt in a separate Python 3.10 environment with `uv` (numpy 1.22.4, scipy 1.10.1, torch 2.0.0+cpu, matplotlib 3.7.1; `logs/07_py310_env_install.log`). The seed-0 "with absorbing" weights were then re-evaluated there (`logs/08_eval_seed0_with_abs_py310_original_versions.log`). Every per-MDP scaled return was identical to 3 decimals, for example greedy Â\* at 3,000 preferences gave [0.601, -15.926, -6.886, 1.000, 0.921] in both environments. The evaluation is therefore not affected by numpy 2 / torch 2.14. Training was not repeated in the old environment because of time.

The saved weight vectors were also checked for NaNs: there are none.

## Results

| Condition | Prefs | Method | Paper (%) | Ours, mean ± SD (%) | Seeds 0 / 1 / 2 | Difference (pp) |
|---|---|---|---|---|---|---|
| with absorbing | 1,000 | greedy Â\* | 43.3 | 13.3 ± 11.5 | 20 / 0 / 20 | −30.0 |
| with absorbing | 1,000 | greedy Q\* (r = Â\*) | 26.7 | 20.0 ± 0.0 | 20 / 20 / 20 | −6.7 |
| with absorbing | 3,000 | greedy Â\* | 66.7 | 46.7 ± 11.5 | 40 / 60 / 40 | −20.0 |
| with absorbing | 3,000 | greedy Q\* (r = Â\*) | 56.7 | 33.3 ± 23.1 | 20 / 60 / 20 | −23.4 |
| no absorbing | 1,000 | greedy Â\* | 50.0 | 6.7 ± 11.5 | 0 / 0 / 20 | −43.3 |
| no absorbing | 1,000 | greedy Q\* (r = Â\*) | 0.0 | 0.0 ± 0.0 | 0 / 0 / 0 | 0.0 |
| no absorbing | 3,000 | greedy Â\* | 80.0 | 13.3 ± 11.5 | 0 / 20 / 20 | −66.7 |
| no absorbing | 3,000 | greedy Q\* (r = Â\*) | 0.0 | 0.0 ± 0.0 | 0 / 0 / 0 | 0.0 |

Percentage of MDPs (out of 5 per seed) whose policy reaches a scaled return of at least 0.9. Paper values are read from Fig. 3 (30 MDPs). The difference is given in percentage points (pp), because a relative % difference is undefined when the paper value is 0.

Per MDP (number of the 3 seeds in which the policy was near-optimal):

| Condition | Prefs | Method | MDP 100 | 101 | 102 | 103 | 104 |
|---|---|---|---|---|---|---|---|
| no absorbing | 1,000 | greedy Â\* | 0 | 0 | 1 | 0 | 0 |
| no absorbing | 3,000 | greedy Â\* | 0 | 0 | 2 | 0 | 0 |
| no absorbing | 1,000 / 3,000 | greedy Q\* | 0 | 0 | 0 | 0 | 0 |
| with absorbing | 1,000 | greedy Â\* | 0 | 0 | 0 | 2 | 0 |
| with absorbing | 1,000 | greedy Q\* | 0 | 0 | 0 | 3 | 0 |
| with absorbing | 3,000 | greedy Â\* | 1 | 0 | 0 | 3 | 3 |
| with absorbing | 3,000 | greedy Q\* | 1 | 0 | 0 | 3 | 1 |

MDP 101 is never solved, by any method or condition. MDP 103 is solved in every seed with absorbing-state transitions, but never without them, even by greedy Â\*.

## Outcome

**Partly reproduced.** The paper's 0% for using Â\* as a reward without absorbing-state transitions is reproduced exactly. So is the direction of the main effect: adding those transitions lets r = Â\* work, and more preferences help. The absolute success rates, however, are 7 to 67 percentage points lower than in the paper. The paper's claim that *greedy Â\** works equally well without absorbing transitions is not reproduced (7–13% vs. 50–80%).

Main reasons, from most to least likely:

1. **Small sample of MDPs.** With 5 MDPs, each seed's percentage moves in steps of 20 points. The 5 MDPs used (100–104) are the first 5 of the paper's 30 (the authors' full script uses MDPs 100–129). They include MDP 101, which no method solves, so this subset may simply be harder than the average of all 30.
2. **Greedy Â\* without absorbing transitions.** This is the largest gap, and it cannot be explained by sample size alone. In the paper, greedy Â\* reaches 50–80% in this condition. Here it solves MDP 103 only when absorbing transitions are included. Either the effect is weaker than reported, or the no-absorbing pipeline differs from what was used for the paper in a way the README does not describe. The code path was run exactly as in the authors' script (same flags), and the evaluation was ruled out as the cause (Check 7).
3. **Library versions** are ruled out for the evaluation step (Check 7).

A next step would be to run all 30 MDPs (100–129) for seed 0, which needs about 4–5 h of CPU time, and to ask the authors which commit and flags produced Fig. 3.
