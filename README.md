# Actuarial Loss Reserving Engine

[![CI](https://github.com/TurkeyKai/actuarial-loss-reserving-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/TurkeyKai/actuarial-loss-reserving-engine/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)

A zero-dependency, production-grade Python library and CLI for **Property & Casualty (P&C) actuarial loss reserving**, reserve variability estimation, and **Solvency II** reserve risk capital modeling.

Built as part of an actuarial science & quantitative risk portfolio by **Kai Teng** (Actuarial Science Specialist, University of Toronto).

---

## Key Capabilities

- **Loss Development Triangles (`LossTriangle`)**: Cumulative/incremental transforms, volume-weighted, simple, and medial age-to-age link ratios, plus exponential-decay tail factor extrapolation.
- **Mack (1993) Distribution-Free Chain-Ladder (`ChainLadder`)**: Exact per-origin-year and aggregate reserve standard errors ($\text{MSE}(\hat{R})$), including cross-accident-year parameter covariance.
- **Credibility-Weighted Reserving**:
  - **Bornhuetter-Ferguson (`BornhuetterFerguson`)** combining a priori Expected Loss Ratios (ELR) with development patterns.
  - **Cape Cod / Stanard-Bühlmann (`CapeCod`)** deriving implied ELR from used-up earned premium.
- **Stochastic Reserve Risk (`ODPBootstrap`)**: England & Verrall (2002) Over-Dispersed Poisson Bootstrap Monte Carlo simulation capturing both estimation error (scaled Pearson residuals) and process error (Gamma-approximated ODP incremental claims) to compute **Best Estimate, VaR(95%/99.5%), TVaR/CTE, and Solvency II 1-in-200 SCR proxy**.
- **Standalone HTML Reporting**: Generates an interactive, zero-CDN HTML actuarial reserving dashboard with SVG reserve distribution histograms (`docs/sample_report.html`).

---

## Verified Benchmark: Mack (1993) Taylor & Ashe GenIns

Running the engine on the classic Taylor & Ashe (1983) / Mack (1993) ASTIN Bulletin dataset reproduces published results to the dollar:

```bash
PYTHONPATH=src python3 -m reserving_engine --dataset mack1993 --bootstrap 2000 --seed 42 --report docs/sample_report.html
```

| Estimator | Total IBNR | Uncertainty / Metric |
| :--- | ---: | :--- |
| **Mack Chain-Ladder** | `18,680,855.61` | Mack S.E. `2,447,094.86` (CoV `13.10%`) |
| **Bornhuetter-Ferguson** (ELR = 72%) | `18,057,451.41` | Credibility-weighted |
| **Cape Cod** | `19,664,302.79` | Implied ELR `78.41%` |
| **ODP Bootstrap** (2,000 sims) | `18,870,778.31` | SD `3,015,793.09` · VaR 99.5% `28,577,646.68` · TVaR 99.5% `29,564,607.52` |

---

## Quick Start

```python
from reserving_engine import (
    BornhuetterFerguson,
    CapeCod,
    ChainLadder,
    ODPBootstrap,
    generate_html_report,
    load_mack_genins_triangle,
)

triangle, premiums = load_mack_genins_triangle()

cl = ChainLadder(method="volume").fit(triangle)
bf = BornhuetterFerguson().fit(triangle, premiums, apriori_elr=0.72)
cc = CapeCod().fit(triangle, premiums)
bs = ODPBootstrap(n_simulations=2000, seed=42).run(triangle)

print(f"Chain-Ladder IBNR: {cl.total_ibnr:,.2f} (Mack SE: {cl.total_std_error:,.2f})")
print(f"Solvency II VaR 99.5%: {bs.var_995:,.2f} (SCR proxy: {bs.solvency_ii_scr_proxy:,.2f})")

generate_html_report(triangle, cl, bf=bf, cc=cc, bootstrap=bs, output_path="docs/sample_report.html")
```

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## References

- Mack, T. (1993). *Distribution-free calculation of the standard error of chain ladder reserve estimates*. ASTIN Bulletin, 23(2), 213–225.
- Bornhuetter, R. L., & Ferguson, R. E. (1972). *The actuary and IBNR*. Proceedings of the Casualty Actuarial Society, 59, 181–195.
- England, P. D., & Verrall, R. J. (2002). *Stochastic claims reserving in general insurance*. British Actuarial Journal, 8(3), 443–518.


---

## Beginner-Friendly Step-by-Step Guide (EN + 中文详解)

> **New to Actuarial Loss Reserving? Start here! / 精算准备金零基础入门指南**

1. **Step 1 — Understand the Loss Triangle (理解赔付进展三角形)**  
   In P&C insurance, accidents happen in an **Origin Year** (rows), but claims are paid gradually over several **Development Years** (columns). The missing lower-right corner is what we must predict (**IBNR — Incurred But Not Reported / 已发生未报告赔款准备金**).
2. **Step 2 — Pick Your Estimator (选择估计方法)**  
   - **Chain-Ladder (`ChainLadder`)**: Multiplies latest paid claims by historical age-to-age link ratios $f_k$. Fast and pure data-driven, plus Mack's formula gives you the exact standard error!  
   - **Bornhuetter-Ferguson (`BornhuetterFerguson`)**: Blends historical development with an *a priori* Expected Loss Ratio (ELR) — much more stable for recent immature accident years.  
   - **ODP Bootstrap (`ODPBootstrap`)**: Simulates 2,000+ possible future loss outcomes to compute tail risk (**VaR 99.5% & Solvency II SCR**).
3. **Step 3 — Run & Open the Warm-Toned HTML Report (一键运行并查看暖色调可视化报告)**  
   ```bash
   PYTHONPATH=src python3 -m reserving_engine --dataset mack1993 --bootstrap 2000 --report docs/sample_report.html
   ```
   Then double-click `docs/sample_report.html` to inspect the full reserve summary table and Bootstrap histogram in your browser.
4. **Step 4 — Local LM Studio ASOP 43 Reserve Memo (可选：接入本地 LM Studio 生成精算备忘录)**  
   Start **LM Studio** local server (`http://localhost:1234/v1`) and pass `--lm-studio` (gracefully falls back to deterministic ASOP 43 / Solvency II commentary when offline):
   ```bash
   PYTHONPATH=src python3 -m reserving_engine --dataset mack1993 --bootstrap 1000 --lm-studio --lm-studio-url http://localhost:1234/v1 --model local-model
   ```
