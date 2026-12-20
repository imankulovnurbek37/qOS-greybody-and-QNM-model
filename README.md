# Greybody factors and Hawking spectrum of the quantum Oppenheimer–Snyder black hole

Code accompanying the article

> **Imprints of loop quantum gravity on the greybody factors and Hawking spectrum of the quantum Oppenheimer–Snyder black hole: a Pöschl–Teller based homotopy approach**
> N. T. Imankulov, A. Abdullayev, H. K. Raimov, D. A. Bobonov

The notebook computes every table and figure of the article from scratch:

| Output | Content |
|---|---|
| Table I | horizon radius, Hawking temperature, photon sphere, critical impact parameter |
| Table II | height and curvature of the Pöschl–Teller reference barrier |
| Table III | convergence of the homotopy expansion vs WKB1, WKB6 + Padé [3/3] and direct integration |
| Table IV | greybody factors at fixed frequencies |
| Table V | Hawking emission: peak, luminosity, temperature-only and greybody-only effects |
| Figs. 1–6 | potentials, convergence, scalar and electromagnetic greybody factors, absorption cross sections, emission spectra |

Tables are printed as ready-to-paste LaTeX `tabular` blocks; figures are written to `figs/` (PDF and PNG).

## Method

* Metric $f(r)=1-2M/r+\alpha M^2/r^4$, massless scalar ($s=0$) and electromagnetic ($s=1$) perturbations, $M=1$.
* **Direct integration** (`gamma_exact`): regular expansion at the horizon, matched to the asymptotic series $e^{\pm i\omega x}\sum_k c_k r^{-k}$ at large $r$.
* **Homotopy perturbation method** (`hpm`): the Pöschl–Teller barrier fitted to the height and curvature of the potential is the zeroth-order problem; higher orders follow from quadratures with the Pöschl–Teller Green function (Volterra/Neumann series), up to $N=12$.
* **WKB** (`gamma_wkb`): sixth-order WKB with the Padé approximant [3/3].

## Usage

```bash
pip install -r requirements.txt
jupyter notebook qos_greybody.ipynb
```

`qos_core.py` is written by the notebook itself (first code cell after the setup), so the notebook is self-contained; the copy in the repository is the same file.

The production run (4 values of α × 15 multipoles × 120 frequencies, direct integration + HPM to N = 12) takes about 25 min on 4 cores and uses the multiprocessing pool (`NPROC` in the first cell). Results are cached in `qos_results.pkl`; later runs are instant. Delete the file to recompute.

## Files

```
qos_greybody.ipynb   main notebook (all tables and figures)
qos_core.py          numerical core: metric, potentials, exact integration, HPM, WKB6+Padé
requirements.txt
figs/                figures produced by the notebook
```
