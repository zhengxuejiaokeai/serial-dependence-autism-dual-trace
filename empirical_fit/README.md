# Empirical replication — Tsujita et al. (2025)

Supports **Section 3.10** ("Empirical replication of the hypo-prior phenotype") and **Figure 11** of the paper.

## Contents

| File | Purpose |
|---|---|
| `replicate_tsujita.py` | Exact replication of the "serial effect" analysis of Tsujita et al. (2025, *J Vis* 25(1):13) using the linear-regression method (not a DoG fit) |
| `data/tsujita_exp_data.xlsx` | Public dataset (see below) |

## Data source

- OSF public dataset: DOI **10.17605/OSF.IO/8CG63** (file `exp_data_for_archive.xlsx`, renamed here to `tsujita_exp_data.xlsx`)
- Download: https://osf.io/download/ngj79/

## Method (matches the paper's "Data analysis" verbatim)

1. Subdivide trials by current orientation (`stimulus_tilt`).
2. Within each subdivision, fit a linear regression of the current response (`response_tilt`) on the previous orientation (`pre_tilt`); the slope, averaged across subdivisions, is the **serial effect**.
3. Exclusions: `|dif_prenow| > 18°` (following Cicchini et al., 2017), `|dif_stires| > 90°` (mirror-response mistakes), and Grubbs' (1950) outliers within subdivisions.
4. The reversal is already applied in the data (even-trial responses reversed in the similar-stimulus session; even-trial stimuli reversed in the similar-response session), so the previous-orientation regressor is `pre_tilt` in both sessions — the key to reproducing the published values.

## Run

```bash
pip install pandas numpy scipy matplotlib openpyxl
python replicate_tsujita.py
```

Output: fitted values in the console + `results/fig_tsujita_serial_effect.png` (Figure 11).

## Results (per-subject means)

| Stage | NT | ASD | Test |
|---|---|---|---|
| Perceptual | 0.124 | **0.033** | Welch t(34.1)=2.18, p=0.036, d=0.69 |
| Response | 0.100 | **0.100** | Welch t(32.0)=0.00, p=0.998 |

Serial dependence is selectively reduced at the perceptual stage in autism and intact at the response stage — matching the weakened-F (hypo-prior) prediction.

## Notes

- The published paper reports 23 neurotypical adults (one further excluded on an autism-spectrum-quotient criterion not available in the public data); here all 24 are used, which does not affect the conclusion.
- The data file is redistributed under the OSF public license; please cite DOI 10.17605/OSF.IO/8CG63 when reusing it.
