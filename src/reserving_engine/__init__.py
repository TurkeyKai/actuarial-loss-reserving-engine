"""Actuarial Loss Reserving Engine."""

from .bootstrap import BootstrapResult, ODPBootstrap
from .methods import (
    BornhuetterFerguson,
    BornhuetterFergusonResult,
    CapeCod,
    CapeCodResult,
    ChainLadder,
    ChainLadderResult,
)
from .report import generate_html_report
from .triangle import LossTriangle, load_mack_genins_triangle, load_uk_motor_triangle

__all__ = [
    "LossTriangle",
    "load_mack_genins_triangle",
    "load_uk_motor_triangle",
    "ChainLadder",
    "ChainLadderResult",
    "BornhuetterFerguson",
    "BornhuetterFergusonResult",
    "CapeCod",
    "CapeCodResult",
    "ODPBootstrap",
    "BootstrapResult",
    "generate_html_report",
]
