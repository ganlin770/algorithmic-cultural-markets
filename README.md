# Chasing the algorithm: replication package

Code, results and figures for

> Lin Gan, *Chasing the algorithm: popularity bias, creator adaptation, and the collapse of
> consumption diversity in algorithmic content markets*. Revised manuscript, December 2026.

There are no empirical data. Every number and figure in the paper comes from the scripts below.
Released under the MIT license.

## Contents

| Path | What it does |
|---|---|
| `code/model.py` | agent-based model: allocation rule, engagement, popularity, imitation, innovation, turnover, outcome measures |
| `code/reduced.py` | reduced two-type model (Sects. 3.3, 4) and the supply-share variant (Appendix B) |
| `code/analytics.py` | curves for Figs. 2 and 5b, numerical checks of the proofs in Appendix A; writes `results/analytics.json` |
| `code/experiments.py` | all simulation experiments; writes one `.json` file per experiment to `results/` |
| `code/figures.py` | Figs. 1–8 (EPS, TIFF and PNG; EPS and PNG are included here) |
| `results/` | the result files used in the paper, with one value per seed |
| `figures/` | the figures as published in the manuscript |

## How to run

```bash
pip install -r requirements.txt
cd code
python experiments.py            # everything; or name single experiments, e.g. python experiments.py regimes policy
python analytics.py              # needs results/threshold.json
python figures.py                # or single figures, e.g. python figures.py 2 4
```

`python experiments.py --procs 8` sets the number of processes. The full suite needs about seven
to nine CPU hours, of which `threshold` takes roughly half.

## Which result comes from where

| Paper | Experiment in `experiments.py` |
|---|---|
| Fig. 2a, Result 1 | `composition` |
| Fig. 2d | `capture` |
| Fig. 3, Sect. 5.1, Table 5 | `regimes` |
| Fig. 4a–c | `transition` |
| Fig. 4d | `phase` |
| Fig. 5a–c | `threshold` |
| Fig. 5d | `audience` |
| Sect. 5.2, spread close to the transition | `fluctuations` |
| Sects. 5.7 and 6, imitation on a ring | `network` |
| Sect. 5.4, markets with different histories | `history`, `start` |
| Fig. 6, Table 3 | `ramps`; rare innovation: `rare` |
| Fig. 7 | `policy` |
| Fig. 8 | `incentives`, `switch` |
| Table 4 | `robustness` |
| Methods | `horizon`, `sensitivity` |

## Reproducibility

Runs are seeded with consecutive integers starting at 0. The stored results were produced with
Python 3.12, NumPy 2.2.6 and SciPy 1.14.1 on Linux (x86-64). On another platform, rounding in the
last digit can send an occasional run onto a different path. In a comparison of 480 runs between
Linux and macOS (arm64), 11 differed, and the averages over seeds changed by much less than their
sampling error.

## Changes since the version of July 2026

- `Hc` weights positions by the exposure of the same period (previously: positions after adaptation).
- A creator is viable if engagement exceeds half the average of the same period (previously: 1/(2N)).
- The heights of the audience modes are no longer described as audience shares, which are 0.72, 0.19 and 0.09.
- The ramp experiment draws new random numbers in every step (previously: the same ones in each step).
- New options: sampled impressions, unobserved creator quality, imitation on a ring, payoffs relative to the mean.
- The dynamics are unchanged. For the options that existed before, trajectories are identical to those of the first version.
