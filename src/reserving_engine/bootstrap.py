"""Over-Dispersed Poisson (ODP) Bootstrap for stochastic reserve distributions."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .methods import ChainLadder
from .triangle import LossTriangle


@dataclass
class BootstrapResult:
    """Stochastic reserve distribution summary from ODP Bootstrap simulation."""

    n_simulations: int
    scale_phi: float
    simulated_totals: list[float]
    mean: float
    std_dev: float
    cv: float
    var_75: float
    var_90: float
    var_95: float
    var_99: float
    var_995: float
    tvar_95: float
    tvar_99: float
    tvar_995: float

    @property
    def solvency_ii_scr_proxy(self) -> float:
        """1-in-200 year reserve risk capital above Best Estimate: VaR(99.5%) - Mean."""
        return max(0.0, self.var_995 - self.mean)


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _tvar(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(math.floor(q * len(sorted_vals)))
    tail = sorted_vals[min(idx, len(sorted_vals) - 1) :]
    return sum(tail) / len(tail)


class ODPBootstrap:
    """England & Verrall (2002) Over-Dispersed Poisson Bootstrap reserving model.

    Captures both estimation error (via resampled Pearson residuals) and process
    error (via Gamma-approximated ODP future incremental claims).
    """

    def __init__(
        self,
        n_simulations: int = 2000,
        seed: int | None = 42,
    ) -> None:
        if n_simulations < 10:
            raise ValueError("n_simulations must be at least 10.")
        self.n_simulations = n_simulations
        self.seed = seed

    def run(self, triangle: LossTriangle) -> BootstrapResult:
        rng = random.Random(self.seed)
        cum = triangle.to_cumulative()
        inc = triangle.to_incremental()
        cl = ChainLadder(method="volume").fit(cum)

        n = cum.n_origin
        m = cum.n_dev
        f = cl.link_ratios
        diag = cum.latest_diagonal()

        # Backward-fitted cumulative triangle from the observed diagonal
        fitted_cum: list[list[float | None]] = [[None] * m for _ in range(n)]
        for i in range(n):
            last_j, last_val = diag[i]
            fitted_cum[i][last_j] = last_val
            for j in range(last_j - 1, -1, -1):
                fitted_cum[i][j] = (fitted_cum[i][j + 1] or 0.0) / f[j]

        # Fitted incremental triangle and scaled Pearson residuals
        fitted_inc: list[list[float | None]] = [[None] * m for _ in range(n)]
        raw_residuals: list[float] = []
        n_obs = 0
        for i in range(n):
            for j in range(m):
                obs_inc = inc.values[i][j]
                fc = fitted_cum[i][j]
                if obs_inc is None or fc is None:
                    continue
                n_obs += 1
                prev_fc = 0.0 if j == 0 else (fitted_cum[i][j - 1] or 0.0)
                mu = fc - prev_fc
                fitted_inc[i][j] = mu
                if mu > 1e-9:
                    raw_residuals.append((obs_inc - mu) / math.sqrt(mu))

        # Degrees of freedom p = n + m - 1
        dof = max(1, n_obs - (n + m - 1))
        phi = sum(r * r for r in raw_residuals) / dof
        adj_factor = math.sqrt(n_obs / dof)
        adj_residuals = [r * adj_factor for r in raw_residuals] if raw_residuals else [0.0]

        simulated_totals: list[float] = []

        for _ in range(self.n_simulations):
            # 1. Construct pseudo-incremental triangle by resampling Pearson residuals
            pseudo_cum: list[list[float | None]] = [[None] * m for _ in range(n)]
            for i in range(n):
                running = 0.0
                for j in range(m):
                    mu = fitted_inc[i][j]
                    if mu is None:
                        continue
                    r_star = rng.choice(adj_residuals)
                    inc_star = mu + r_star * math.sqrt(max(mu, 1e-9))
                    running += max(inc_star, 0.0)
                    pseudo_cum[i][j] = running

            # 2. Estimate link ratios on the pseudo-triangle
            f_star: list[float] = []
            for k in range(m - 1):
                num = 0.0
                den = 0.0
                for i in range(n):
                    c0 = pseudo_cum[i][k]
                    c1 = pseudo_cum[i][k + 1]
                    if c0 is not None and c1 is not None and c0 > 0:
                        num += c1
                        den += c0
                f_star.append(num / den if den > 0 else f[k])

            # 3. Project lower-right future incremental cells with ODP process error
            total_reserve = 0.0
            for i in range(n):
                last_j, _ = diag[i]
                prev_c = pseudo_cum[i][last_j]
                if prev_c is None:
                    continue
                for j in range(last_j + 1, m):
                    next_c = prev_c * f_star[j - 1]
                    expected_inc = max(0.0, next_c - prev_c)
                    if expected_inc > 0 and phi > 0:
                        # Gamma approximation to ODP: mean = mu, var = phi * mu
                        shape = expected_inc / phi
                        realized_inc = rng.gammavariate(shape, phi) if shape > 1e-6 else expected_inc
                    else:
                        realized_inc = expected_inc
                    total_reserve += realized_inc
                    prev_c = next_c

            simulated_totals.append(total_reserve)

        sorted_sims = sorted(simulated_totals)
        mean = sum(sorted_sims) / len(sorted_sims)
        var = sum((x - mean) ** 2 for x in sorted_sims) / max(1, len(sorted_sims) - 1)
        std = math.sqrt(max(0.0, var))

        return BootstrapResult(
            n_simulations=self.n_simulations,
            scale_phi=phi,
            simulated_totals=simulated_totals,
            mean=mean,
            std_dev=std,
            cv=std / mean if mean > 0 else 0.0,
            var_75=_quantile(sorted_sims, 0.75),
            var_90=_quantile(sorted_sims, 0.90),
            var_95=_quantile(sorted_sims, 0.95),
            var_99=_quantile(sorted_sims, 0.99),
            var_995=_quantile(sorted_sims, 0.995),
            tvar_95=_tvar(sorted_sims, 0.95),
            tvar_99=_tvar(sorted_sims, 0.99),
            tvar_995=_tvar(sorted_sims, 0.995),
        )
