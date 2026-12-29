"""Zero-dependency local LM Studio client for ASOP 43 / Solvency II Reserve Adequacy Memos."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

from .bootstrap import BootstrapResult
from .methods import BornhuetterFergusonResult, CapeCodResult, ChainLadderResult

DEFAULT_LM_STUDIO_URL = "http://localhost:1234/v1"
DEFAULT_MODEL = "local-model"


def build_deterministic_reserve_memo(
    triangle_name: str,
    cl: ChainLadderResult,
    bf: Optional[BornhuetterFergusonResult] = None,
    cc: Optional[CapeCodResult] = None,
    bootstrap: Optional[BootstrapResult] = None,
) -> str:
    """Generate a deterministic ASOP 43 & Solvency II actuarial reserving commentary offline."""
    lines = [
        f"[ASOP 43 / Solvency II Deterministic Reserve Memo — {triangle_name}]",
        f"- Mack Chain-Ladder Best Estimate IBNR: {cl.total_ibnr:,.2f} (Mack SE: {cl.total_std_error:,.2f}, CoV: {cl.total_cv:.2%}).",
    ]
    if bf is not None:
        spread = (bf.total_ibnr - cl.total_ibnr) / max(1.0, cl.total_ibnr)
        lines.append(
            f"- Bornhuetter-Ferguson IBNR: {bf.total_ibnr:,.2f} ({spread:+.1%} vs Chain-Ladder), stabilizing immature recent origin years."
        )
    if cc is not None:
        lines.append(
            f"- Cape Cod IBNR: {cc.total_ibnr:,.2f} (implied ELR: {cc.implied_elr:.2%})."
        )
    if bootstrap is not None:
        lines.append(
            f"- ODP Bootstrap Tail Risk: VaR 99.5% = {bootstrap.var_995:,.2f}, TVaR 99.5% = {bootstrap.tvar_995:,.2f}, "
            f"Solvency II 1-in-200 SCR Proxy = {bootstrap.solvency_ii_scr_proxy:,.2f}."
        )
    lines.append(
        "- Actuarial Governance Action: Reconcile BF vs Chain-Ladder divergence on the latest 2 accident years and monitor tail-factor decay."
    )
    return "\n".join(lines)


def generate_reserve_adequacy_memo(
    triangle_name: str,
    cl: ChainLadderResult,
    bf: Optional[BornhuetterFergusonResult] = None,
    cc: Optional[CapeCodResult] = None,
    bootstrap: Optional[BootstrapResult] = None,
    base_url: str = DEFAULT_LM_STUDIO_URL,
    model: str = DEFAULT_MODEL,
    timeout: float = 12.0,
) -> Dict[str, Any]:
    """Query local LM Studio for an actuarial reserve adequacy review with graceful offline fallback."""
    fallback = build_deterministic_reserve_memo(triangle_name, cl, bf=bf, cc=cc, bootstrap=bootstrap)
    summary = {
        "triangle": triangle_name,
        "cl_ibnr": round(cl.total_ibnr, 2),
        "mack_se": round(cl.total_std_error, 2),
        "mack_cv": round(cl.total_cv, 4),
        "bf_ibnr": round(bf.total_ibnr, 2) if bf else None,
        "cc_ibnr": round(cc.total_ibnr, 2) if cc else None,
        "var_995": round(bootstrap.var_995, 2) if bootstrap else None,
        "tvar_995": round(bootstrap.tvar_995, 2) if bootstrap else None,
        "scr_proxy": round(bootstrap.solvency_ii_scr_proxy, 2) if bootstrap else None,
    }
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 450,
        "messages": [
            {
                "role": "system",
                "content": "You are a Chief Actuary writing a concise ASOP 43 & Solvency II reserve adequacy memo.",
            },
            {
                "role": "user",
                "content": f"Draft a concise 3-bullet actuarial reserve review for: {json.dumps(summary)}",
            },
        ],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
        content = parsed["choices"][0]["message"]["content"].strip()
        if not content:
            raise ValueError("Empty response from LM Studio")
        return {
            "mode": "lm_studio_live",
            "endpoint": endpoint,
            "model": parsed.get("model", model),
            "memo": content,
        }
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, OSError) as exc:
        return {
            "mode": "offline_deterministic_fallback",
            "endpoint": endpoint,
            "model": model,
            "fallback_reason": str(exc),
            "memo": fallback,
        }
