"""Actuarial reserving estimators: Mack Chain-Ladder, Bornhuetter-Ferguson, Cape Cod."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .triangle import LinkRatioMethod, LossTriangle


@dataclass
class ChainLadderResult:
    """Results of Mack's distribution-free Chain-Ladder model."""

    origin_labels: list[str]
    link_ratios: list[float]
    tail_factor: float
    cdf_to_ultimate: list[float]
    latest_paid: list[float]
    ultimate: list[float]
    ibnr: list[float]
    sigma_sq: list[float]
    mack_std_error: list[float]
    total_latest: float
    total_ultimate: float
    total_ibnr: float
    total_std_error: float
    completed_triangle: list[list[float]]

    @property
    def total_cv(self) -> float:
        return self.total_std_error / self.total_ibnr if self.total_ibnr > 0 else 0.0


@dataclass
class BornhuetterFergusonResult:
    """Results of the Bornhuetter-Ferguson reserving method."""

    origin_labels: list[str]
    earned_premium: list[float]
    apriori_elr: list[float]
    expected_ultimate: list[float]
    percent_reported: list[float]
    latest_paid: list[float]
    ibnr: list[float]
    ultimate: list[float]
    total_latest: float
    total_ibnr: float
    total_ultimate: float


@dataclass
class CapeCodResult:
    """Results of the Cape Cod (Stanard-Buhlmann) reserving method."""

    origin_labels: list[str]
    earned_premium: list[float]
    used_up_premium: list[float]
    implied_elr: float
    percent_reported: list[float]
    latest_paid: list[float]
    ibnr: list[float]
    ultimate: list[float]
    total_latest: float
    total_ibnr: float
    total_ultimate: float


class ChainLadder:
    """Mack (1993) distribution-free Chain-Ladder reserving estimator."""

    def __init__(
        self,
        method: LinkRatioMethod = "volume",
        n_periods: int | None = None,
        tail_factor: float = 1.0,
    ) -> None:
        self.method: LinkRatioMethod = method
        self.n_periods = n_periods
        self.tail_factor = tail_factor

    def fit(self, triangle: LossTriangle) -> ChainLadderResult:
        cum = triangle.to_cumulative()
        n = cum.n_origin
        m = cum.n_dev
        f = cum.link_ratios(method=self.method, n_periods=self.n_periods)

        # Cumulative development factors to ultimate for each dev column j = 0 .. m-1
        cdf = [self.tail_factor] * m
        for j in range(m - 2, -1, -1):
            cdf[j] = f[j] * cdf[j + 1]

        # Complete the lower-right triangle
        completed: list[list[float]] = []
        diag = cum.latest_diagonal()
        latest_paid: list[float] = []
        ultimate: list[float] = []
        ibnr: list[float] = []

        for i in range(n):
            last_j, last_val = diag[i]
            latest_paid.append(last_val)
            row_full: list[float] = []
            for j in range(m):
                v = cum.values[i][j]
                if v is not None:
                    row_full.append(v)
                else:
                    row_full.append(row_full[j - 1] * f[j - 1])
            completed.append(row_full)
            ult = row_full[-1] * self.tail_factor
            ultimate.append(ult)
            ibnr.append(ult - last_val)

        # Mack (1993) variance parameters sigma_k^2 for k = 0 .. m-2
        sigma_sq: list[float] = [0.0] * (m - 1)
        for k in range(m - 1):
            obs: list[tuple[float, float]] = []
            for i in range(n):
                c0 = cum.values[i][k]
                c1 = cum.values[i][k + 1]
                if c0 is not None and c1 is not None and c0 > 0:
                    obs.append((c0, c1))
            if len(obs) >= 2:
                ss = sum(c0 * ((c1 / c0 - f[k]) ** 2) for c0, c1 in obs)
                sigma_sq[k] = ss / (len(obs) - 1)
            elif k >= 2:
                # Mack's standard extrapolation for the final column with 1 observation
                prev1 = sigma_sq[k - 1]
                prev2 = sigma_sq[k - 2]
                extrap = (prev1 ** 2) / prev2 if prev2 > 0 else prev1
                sigma_sq[k] = min(extrap, min(prev1, prev2)) if prev2 > 0 else prev1
            else:
                sigma_sq[k] = 0.0

        # Column sums of observed C_{i,k} where C_{i,k+1} is also observed
        s_k: list[float] = []
        for k in range(m - 1):
            col_sum = sum(
                cum.values[i][k]
                for i in range(n)
                if cum.values[i][k] is not None and cum.values[i][k + 1] is not None
            )
            s_k.append(col_sum)

        # Per-origin-year Mack MSE(R_i)
        mse_i: list[float] = [0.0] * n
        for i in range(n):
            last_j, _ = diag[i]
            if last_j >= m - 1:
                mse_i[i] = 0.0
                continue
            acc = 0.0
            for k in range(last_j, m - 1):
                c_ik = completed[i][k]
                if c_ik > 0 and f[k] > 0 and s_k[k] > 0:
                    acc += (sigma_sq[k] / (f[k] ** 2)) * (1.0 / c_ik + 1.0 / s_k[k])
            mse_i[i] = (completed[i][m - 1] ** 2) * acc

        # Total reserve MSE(R) including cross-origin parameter covariance
        total_mse = 0.0
        for i in range(n):
            last_j, _ = diag[i]
            cov_term = 0.0
            if last_j < m - 1:
                sum_later_ult = sum(completed[r][m - 1] for r in range(i + 1, n))
                if sum_later_ult > 0:
                    acc_cov = 0.0
                    for k in range(last_j, m - 1):
                        if f[k] > 0 and s_k[k] > 0:
                            acc_cov += (sigma_sq[k] / (f[k] ** 2)) / s_k[k]
                    cov_term = 2.0 * completed[i][m - 1] * sum_later_ult * acc_cov
            total_mse += mse_i[i] + cov_term

        return ChainLadderResult(
            origin_labels=cum.origin_labels[:],
            link_ratios=f,
            tail_factor=self.tail_factor,
            cdf_to_ultimate=cdf,
            latest_paid=latest_paid,
            ultimate=ultimate,
            ibnr=ibnr,
            sigma_sq=sigma_sq,
            mack_std_error=[math.sqrt(max(0.0, v)) for v in mse_i],
            total_latest=sum(latest_paid),
            total_ultimate=sum(ultimate),
            total_ibnr=sum(ibnr),
            total_std_error=math.sqrt(max(0.0, total_mse)),
            completed_triangle=completed,
        )


class BornhuetterFerguson:
    """Bornhuetter-Ferguson (1972) credibility-weighted reserving estimator."""

    def __init__(
        self,
        method: LinkRatioMethod = "volume",
        tail_factor: float = 1.0,
    ) -> None:
        self.method: LinkRatioMethod = method
        self.tail_factor = tail_factor

    def fit(
        self,
        triangle: LossTriangle,
        earned_premium: Sequence[float],
        apriori_elr: float | Sequence[float] = 0.70,
    ) -> BornhuetterFergusonResult:
        cl = ChainLadder(method=self.method, tail_factor=self.tail_factor).fit(triangle)
        n = triangle.n_origin
        if len(earned_premium) != n:
            raise ValueError("earned_premium length must match number of origin periods.")

        if isinstance(apriori_elr, (int, float)):
            elrs = [float(apriori_elr)] * n
        else:
            elrs = [float(x) for x in apriori_elr]
            if len(elrs) != n:
                raise ValueError("apriori_elr length must match number of origin periods.")

        diag = triangle.latest_diagonal()
        pct_reported: list[float] = []
        exp_ult: list[float] = []
        ibnr: list[float] = []
        ult: list[float] = []

        for i in range(n):
            last_j, latest = diag[i]
            pct = 1.0 / cl.cdf_to_ultimate[last_j]
            pct_reported.append(pct)
            eu = float(earned_premium[i]) * elrs[i]
            exp_ult.append(eu)
            res = eu * (1.0 - pct)
            ibnr.append(res)
            ult.append(latest + res)

        return BornhuetterFergusonResult(
            origin_labels=triangle.origin_labels[:],
            earned_premium=[float(p) for p in earned_premium],
            apriori_elr=elrs,
            expected_ultimate=exp_ult,
            percent_reported=pct_reported,
            latest_paid=cl.latest_paid,
            ibnr=ibnr,
            ultimate=ult,
            total_latest=sum(cl.latest_paid),
            total_ibnr=sum(ibnr),
            total_ultimate=sum(ult),
        )


class CapeCod:
    """Cape Cod (Stanard-Buhlmann) reserving method deriving ELR from used-up premium."""

    def __init__(
        self,
        method: LinkRatioMethod = "volume",
        tail_factor: float = 1.0,
    ) -> None:
        self.method: LinkRatioMethod = method
        self.tail_factor = tail_factor

    def fit(
        self,
        triangle: LossTriangle,
        earned_premium: Sequence[float],
    ) -> CapeCodResult:
        cl = ChainLadder(method=self.method, tail_factor=self.tail_factor).fit(triangle)
        n = triangle.n_origin
        if len(earned_premium) != n:
            raise ValueError("earned_premium length must match number of origin periods.")

        diag = triangle.latest_diagonal()
        pct_reported = [1.0 / cl.cdf_to_ultimate[last_j] for last_j, _ in diag]
        used_up = [float(earned_premium[i]) * pct_reported[i] for i in range(n)]
        total_used_up = sum(used_up)
        if total_used_up <= 0:
            raise ValueError("Total used-up premium must be positive.")

        implied_elr = cl.total_latest / total_used_up
        ibnr = [float(earned_premium[i]) * implied_elr * (1.0 - pct_reported[i]) for i in range(n)]
        ult = [cl.latest_paid[i] + ibnr[i] for i in range(n)]

        return CapeCodResult(
            origin_labels=triangle.origin_labels[:],
            earned_premium=[float(p) for p in earned_premium],
            used_up_premium=used_up,
            implied_elr=implied_elr,
            percent_reported=pct_reported,
            latest_paid=cl.latest_paid,
            ibnr=ibnr,
            ultimate=ult,
            total_latest=cl.total_latest,
            total_ibnr=sum(ibnr),
            total_ultimate=sum(ult),
        )
