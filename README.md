# Reproduction: Learning Optimal Advantage from Preferences and Mistaking It for Reward (Fig. 3, reduced)

This is a fork of the authors' code, made for a course reproduction assignment (Research Skills Lab, Assignment 2) by **Nazareth Remedios**. The authors' original README is kept unchanged in [`README_ORIGINAL.md`](README_ORIGINAL.md).

## Overview

- **Paper:** W. B. Knox, S. Hatgis-Kessell, S. O. Adalgeirsson, S. Booth, A. Dragan, P. Stone and S. Niekum, "Learning Optimal Advantage from Preferences and Mistaking It for Reward," *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 38, no. 9, 2024.
- **DOI:** [10.1609/aaai.v38i9.28870](https://doi.org/10.1609/aaai.v38i9.28870)
- **Original code:** <https://github.com/Stephanehk/Learning-OA-From-Prefs>
- **What was reproduced:** Fig. 3 (noiselessly generated preferences). It shows the percentage of random gridworld MDPs in which the policy derived from the learned function is near-optimal (scaled return >= 0.9), with and without segments that contain transitions from the absorbing state. Two policies are derived from the same learned function: *greedy Â\** (treat the learned function as an optimal advantage function, as the paper argues) and *greedy Q\* with r = Â\** (mistake it for a reward function, as RLHF usually does).
- **Outcome:** **Partly reproduced.** The paper's 0% for using Â\* as a reward without absorbing-state transitions is reproduced exactly. So is the direction of the main effect: adding those transitions lets r = Â\* work, and more preferences help. The absolute success rates, however, are 7 to 67 percentage points lower than in the paper. The paper's claim that *greedy Â\** works equally well without absorbing transitions is not reproduced (7–13% vs. 50–80%). Details are in [NOTES.md](NOTES.md) and `results/my_results.csv`.

## Setup

Tested on Google Colab (free tier, CPU runtime, Python 3.13, 2 vCPUs). Full details are in [SETUP.md](SETUP.md).

```bash
git clone https://github.com/BrianStone3105/Learning-OA-From-Prefs.git
cd Learning-OA-From-Prefs
pip install -r requirements.txt
```

`requirements.txt` was replaced with the package versions frozen from the Colab run (`pip freeze`). The authors' original pins (Python 3.9-era, including conda-only packages such as `mkl-fft==1.3.1` and `torch==2.0.0`) do not install on Python 3.13. They are kept in `requirements_original.txt`. In practice the code needs only `numpy`, `scipy`, `torch`, `matplotlib` and, for the added scripts, `pandas` and `Pillow`.

On Colab you can skip the install: every needed package is preinstalled. In a Colab cell, run the commands below with a leading `!`.

## How to run

```bash
# 1. Train and evaluate: 3 seeds x {with, without absorbing transitions}, MDPs 100-104, 1,000 and 3,000 preferences
bash run_reproduction.sh            # took 2 h 09 min of training + evaluation on 2 Colab vCPUs (see NOTES.md)
# quick check (about 3 min): one seed, one MDP, 1,000 preferences
SEEDS="0" MDP_END=101 PREFS="1000" bash run_reproduction.sh

# 2. Collect per-MDP scaled returns into CSV files (use the same MDP_START/MDP_END as in step 1)
python collect_results.py            # quick check: MDP_END=101 python collect_results.py

# 3. Draw the figure
python make_figure.py
```

`run_reproduction.sh` calls the authors' own modules (`learn_advantage.advantage_learning_exp_handler` and `learn_advantage.analysis.get_scaled_returns`) with the same hyper-parameters as the authors' `scripts/run_no_absorbing_transitions_exp.sh` (`--LR 2 --N_ITERS 1000 --preference_assum pr`, deterministic preferences, segment length 3).

## Expected output

- `logs/train_fig3_seed{0,1,2}_{with_abs,no_abs}.log` and `logs/eval_*.log`: full output of every run.
- `results/per_mdp_scaled_returns.csv`: scaled return of each policy in each MDP, seed and condition.
- `results/my_results.csv`: percentage of near-optimal MDPs per condition, next to the paper's value, with the mean and standard deviation over 3 seeds.
- `fig1.pdf`: paper values next to ours (vector, 3.5 in wide).

Result of the full run (3 seeds, MDPs 100–104):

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

![Figure 1](fig1_grayscale_check.png)

## Differences from the paper

| Item | Paper | This reproduction |
|---|---|---|
| MDPs | 30 random gridworlds | 5 (MDPs 100-104 from `data/input/random_MDPs/`) |
| Preference set sizes | 300, 1k, 3k, 10k, 30k, 100k | 1,000 and 3,000 |
| Preference generator | noiseless and stochastic | noiseless (deterministic) only, i.e. Fig. 3 (not Fig. 11) |
| Seeds | 1 (fixed in code) | 3 (seed 0 = the authors' default; seeds 1 and 2 added with a `SEED` env variable) |
| Software | Python 3.9-era, torch 2.0 | Python 3.13, numpy 2.4, torch 2.14 (CPU) |
| Paper values | exact plotted values | read off Fig. 3 by eye (about +/-2 percentage points) |

Because only 5 MDPs are used, each seed's percentage moves in steps of 20 percentage points. Small differences from the paper are therefore expected even if the method behaves identically.

Code changes to the authors' package (two lines; see NOTES.md, Fix 3):

- `learn_advantage/advantage_learning_exp_handler.py`: `np.random.seed(n_runs)` became `np.random.seed(n_runs + 1000 * SEED)`.
- `learn_advantage/algorithms/advantage_learning.py`: `torch.manual_seed(0)` became `torch.manual_seed(SEED)`.

With `SEED` unset or 0 the code behaves exactly as the original.

## Citation

Please cite the original paper:

```bibtex
@article{Knox_2024,
  title={Learning Optimal Advantage from Preferences and Mistaking It for Reward},
  author={Knox, W. Bradley and Hatgis-Kessell, Stephane and Adalgeirsson, Sigurdur Orn and Booth, Serena and Dragan, Anca and Stone, Peter and Niekum, Scott},
  journal={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={38}, number={9}, year={2024},
  doi={10.1609/aaai.v38i9.28870}
}
```

To cite this reproduction, see [`CITATION.cff`](CITATION.cff).
