# Serial dependence in autism: a dual-trace circuit model

Code for the paper **"A dual-trace circuit model reconciles contradictory serial-dependence findings in autism"** (Xuejiao Zheng).

## Overview

Serial dependence — the systematic bias of perceptual reports by recent history — decomposes into two components carried by two distinct slow traces in a continuous-attractor circuit:

- **Attraction** (toward similar stimuli) — a slow excitatory trace (F).
- **Repulsion** (away from more different stimuli) — a slow parvalbumin (PV) interneuron-mediated inhibitory trace.

Two well-documented autism circuit themes map onto the two traces and predict **opposite** changes to the attraction component, reconciling the contradictory behavioral literature:

- **Hypo-prior / reduced prediction updating** → weakened excitatory trace (F↓) → selectively reduced attraction.
- **Excitation/inhibition (E/I) imbalance / PV hypofunction** → weakened PV trace (PV↓) → collapsed repulsion and enhanced attraction.

Scanning the PV strength reveals a **critical E/I ratio** (a fold-like bifurcation): below ~29% loss of PV-mediated inhibition, large-difference serial dependence flips discontinuously from repulsion to capture — a threshold comparable to post-mortem PV loss in the autistic prefrontal cortex (Hashemi et al., 2017).

## Repository structure

```
code/
  model.py                     # core dual-trace continuous-attractor model
  analysis_autism.py           # autism lesion analysis → results/autism_lesions.csv
  make_figures_autism.py       # Figures 1–10
  analysis_bifurcation.py      # fold-bifurcation sweep (coarse)
  analysis_bifurcation_fine.py # fold-bifurcation sweep (fine, around the critical point)
  analysis_critical_ratio.py   # critical E/I ratio vs. excitatory-trace strength
  make_figure_bifurcation.py   # Figure 9 (critical E/I ratio)
figures/                       # rendered figures (Figures 1–11)
results/                       # key result CSVs
empirical_fit/                 # replication of Tsujita et al. (2025) → Figure 11
  replicate_tsujita.py         # serial-effect analysis (linear regression, not DoG)
  data/tsujita_exp_data.xlsx   # public OSF dataset (DOI 10.17605/OSF.IO/8CG63)
```

## Requirements

- Python 3.8+
- [numpy](https://numpy.org/), [scipy](https://scipy.org/), [matplotlib](https://matplotlib.org/)
- [pandas](https://pandas.pydata.org/), [openpyxl](https://openpyxl.readthedocs.io/) (for the empirical replication)

```bash
pip install -r requirements.txt
```

## Usage

```bash
python code/model.py                 # quick sanity check
python code/analysis_autism.py       # autism lesion analysis
python code/make_figures_autism.py   # Figures 1–10
```

The model is deterministic (fixed seeds), so the figures reproduce as stored here.

## Key results (`results/autism_lesions.csv`)

| case | A_F | A_PV | attraction (Δ=0.3) | repulsion (Δ=0.9) |
|---|---|---|---|---|
| Intact | 2.0 | 1.5 | +0.040 | −0.009 |
| Hypo-prior (F↓) | 1.0 | 1.5 | +0.007 | −0.004 |
| E/I imbalance (PV↓) | 2.0 | 1.0 | +0.215 | +0.899 |
| E/I severe (PV↓) | 2.0 | 0.5 | +0.298 | +0.900 |

Critical PV strength: A_PV* ≈ 1.07 (≈71% of intact, i.e., ≈29% reduction in PV-mediated inhibition), where large-difference repulsion flips to capture.

## Empirical replication (Figure 11)

We reanalyzed the public dataset of Tsujita et al. (2025) (OSF, DOI 10.17605/OSF.IO/8CG63), reproducing their "serial effect" analysis exactly (linear regression, not a DoG fit; see `empirical_fit/README.md`). Serial dependence is selectively reduced at the perceptual stage in autism (0.033 vs 0.124, p = 0.036) and intact at the response stage (0.100 vs 0.100, p = 0.998), matching the weakened-F (hypo-prior) prediction:

```bash
python empirical_fit/replicate_tsujita.py   # → empirical_fit/results/fig_tsujita_serial_effect.png (Figure 11)
```

## Citation

If you use this code, please cite the associated paper. A bibliographic reference will be added upon publication.

## License

[MIT](LICENSE)
