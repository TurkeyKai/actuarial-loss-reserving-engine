"""Core Loss Development Triangle data structure and benchmark datasets."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

LinkRatioMethod = Literal["volume", "simple", "medial"]


@dataclass
class LossTriangle:
    """Represents a P&C insurance loss development triangle.

    Rows correspond to origin/accident periods and columns correspond to
    development lags. Missing (future) cells are represented as ``None``.
    """

    values: list[list[float | None]]
    origin_labels: list[str]
    dev_labels: list[str]
    is_cumulative: bool = True
    name: str = "Loss Triangle"

    def __post_init__(self) -> None:
        if not self.values:
            raise ValueError("Triangle values cannot be empty.")
        n_cols = len(self.values[0])
        if n_cols == 0:
            raise ValueError("Triangle must have at least one development column.")
        for row in self.values:
            if len(row) != n_cols:
                raise ValueError("All rows in the triangle must have equal length.")
        if len(self.origin_labels) != len(self.values):
            raise ValueError("origin_labels length must match number of rows.")
        if len(self.dev_labels) != n_cols:
            raise ValueError("dev_labels length must match number of columns.")

    @property
    def n_origin(self) -> int:
        return len(self.values)

    @property
    def n_dev(self) -> int:
        return len(self.values[0])

    def to_cumulative(self) -> LossTriangle:
        """Return a cumulative copy of the triangle."""
        if self.is_cumulative:
            return LossTriangle(
                values=[row[:] for row in self.values],
                origin_labels=self.origin_labels[:],
                dev_labels=self.dev_labels[:],
                is_cumulative=True,
                name=self.name,
            )
        cum_rows: list[list[float | None]] = []
        for row in self.values:
            running = 0.0
            out: list[float | None] = []
            for v in row:
                if v is None:
                    out.append(None)
                else:
                    running += v
                    out.append(running)
            cum_rows.append(out)
        return LossTriangle(
            values=cum_rows,
            origin_labels=self.origin_labels[:],
            dev_labels=self.dev_labels[:],
            is_cumulative=True,
            name=self.name,
        )

    def to_incremental(self) -> LossTriangle:
        """Return an incremental copy of the triangle."""
        if not self.is_cumulative:
            return LossTriangle(
                values=[row[:] for row in self.values],
                origin_labels=self.origin_labels[:],
                dev_labels=self.dev_labels[:],
                is_cumulative=False,
                name=self.name,
            )
        inc_rows: list[list[float | None]] = []
        for row in self.values:
            out: list[float | None] = []
            prev: float | None = None
            for v in row:
                if v is None:
                    out.append(None)
                elif prev is None:
                    out.append(v)
                    prev = v
                else:
                    out.append(v - prev)
                    prev = v
            inc_rows.append(out)
        return LossTriangle(
            values=inc_rows,
            origin_labels=self.origin_labels[:],
            dev_labels=self.dev_labels[:],
            is_cumulative=False,
            name=self.name,
        )

    def latest_diagonal(self) -> list[tuple[int, float]]:
        """Return (latest_dev_index, value) for each origin period."""
        cum = self.to_cumulative()
        diag: list[tuple[int, float]] = []
        for row in cum.values:
            last_idx = -1
            last_val = 0.0
            for j, v in enumerate(row):
                if v is not None:
                    last_idx = j
                    last_val = v
            if last_idx == -1:
                raise ValueError("Encountered origin period with no observed values.")
            diag.append((last_idx, last_val))
        return diag

    def link_ratios(
        self,
        method: LinkRatioMethod = "volume",
        n_periods: int | None = None,
    ) -> list[float]:
        """Compute age-to-age development factors f_k for k = 0 .. n_dev - 2."""
        cum = self.to_cumulative()
        factors: list[float] = []
        for k in range(self.n_dev - 1):
            pairs: list[tuple[float, float]] = []
            for i in range(self.n_origin):
                c0 = cum.values[i][k]
                c1 = cum.values[i][k + 1]
                if c0 is not None and c1 is not None and c0 > 0:
                    pairs.append((c0, c1))
            if n_periods is not None and n_periods > 0:
                pairs = pairs[-n_periods:]
            if not pairs:
                factors.append(1.0)
                continue

            if method == "volume":
                num = sum(c1 for _, c1 in pairs)
                den = sum(c0 for c0, _ in pairs)
                factors.append(num / den)
            elif method == "simple":
                ratios = [c1 / c0 for c0, c1 in pairs]
                factors.append(sum(ratios) / len(ratios))
            elif method == "medial":
                ratios = sorted(c1 / c0 for c0, c1 in pairs)
                if len(ratios) > 2:
                    ratios = ratios[1:-1]
                factors.append(sum(ratios) / len(ratios))
            else:
                raise ValueError(f"Unsupported link ratio method: {method}")
        return factors

    def estimate_tail_factor(self, link_ratios: Sequence[float] | None = None) -> float:
        """Estimate exponential-decay tail factor beyond the final development period.

        Fits log(f_k - 1) = a + b * k on positive excess factors and extrapolates
        the geometric series of excess factors beyond n_dev - 1.
        """
        factors = list(link_ratios) if link_ratios is not None else self.link_ratios()
        pts = [(k, math.log(f - 1.0)) for k, f in enumerate(factors) if f > 1.0]
        if len(pts) < 2:
            return 1.0

        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x_bar = sum(xs) / len(xs)
        y_bar = sum(ys) / len(ys)
        sxx = sum((x - x_bar) ** 2 for x in xs)
        if sxx <= 0:
            return 1.0
        slope = sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, ys)) / sxx
        intercept = y_bar - slope * x_bar
        if slope >= -1e-4:
            return 1.0

        tail = 1.0
        for k in range(len(factors), len(factors) + 20):
            excess = math.exp(intercept + slope * k)
            if excess < 1e-8:
                break
            tail *= 1.0 + excess
        return tail


def load_mack_genins_triangle() -> tuple[LossTriangle, list[float]]:
    """Classic Taylor & Ashe (1983) / Mack (1993) General Insurance cumulative triangle.

    Returns (triangle, illustrative_earned_premiums).
    """
    raw: list[list[float | None]] = [
        [357848, 1124788, 1735330, 2218270, 2745596, 3319994, 3466336, 3606286, 3833515, 3901463],
        [352118, 1236139, 2170033, 3353322, 3799067, 4120063, 4647867, 4914039, 5339085, None],
        [290507, 1292306, 2218525, 3235179, 3985995, 4132918, 4628910, 4909315, None, None],
        [310608, 1418858, 2195047, 3757447, 4029929, 4381982, 4588268, None, None, None],
        [443160, 1136350, 2128333, 2897821, 3402672, 3873311, None, None, None, None],
        [396132, 1333217, 2180715, 2985752, 3691712, None, None, None, None, None],
        [440832, 1288463, 2419861, 3483130, None, None, None, None, None, None],
        [359480, 1421128, 2864498, None, None, None, None, None, None, None],
        [376686, 1363294, None, None, None, None, None, None, None, None],
        [344014, None, None, None, None, None, None, None, None, None],
    ]
    origins = [str(2016 + i) for i in range(10)]
    devs = [f"{(j + 1) * 12}m" for j in range(10)]
    premiums = [
        5200000.0, 6600000.0, 6800000.0, 7100000.0, 6200000.0,
        6500000.0, 7200000.0, 7900000.0, 7600000.0, 7800000.0,
    ]
    tri = LossTriangle(
        values=[[float(x) if x is not None else None for x in row] for row in raw],
        origin_labels=origins,
        dev_labels=devs,
        is_cumulative=True,
        name="Mack (1993) Taylor & Ashe GenIns",
    )
    return tri, premiums


def load_uk_motor_triangle() -> tuple[LossTriangle, list[float]]:
    """UK Motor Claims cumulative triangle (Christofides / CAS benchmark)."""
    raw: list[list[float | None]] = [
        [3511, 6726, 8992, 10704, 11763, 12350, 12690],
        [4001, 7703, 9981, 11161, 12117, 12746, None],
        [4355, 8287, 10233, 11755, 12993, None, None],
        [4295, 7750, 9773, 11093, None, None, None],
        [4150, 7897, 10217, None, None, None, None],
        [5102, 9650, None, None, None, None, None],
        [6283, None, None, None, None, None, None],
    ]
    origins = [str(2019 + i) for i in range(7)]
    devs = [f"{(j + 1) * 12}m" for j in range(7)]
    premiums = [16000.0, 17200.0, 18100.0, 17600.0, 18300.0, 21000.0, 24500.0]
    tri = LossTriangle(
        values=[[float(x) if x is not None else None for x in row] for row in raw],
        origin_labels=origins,
        dev_labels=devs,
        is_cumulative=True,
        name="UK Motor Claims Triangle",
    )
    return tri, premiums
