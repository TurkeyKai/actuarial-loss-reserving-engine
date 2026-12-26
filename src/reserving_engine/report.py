"""Standalone HTML actuarial reserving report generator (zero external dependencies)."""

from __future__ import annotations

import html
from pathlib import Path

from .bootstrap import BootstrapResult
from .methods import BornhuetterFergusonResult, CapeCodResult, ChainLadderResult
from .triangle import LossTriangle


def _fmt(v: float) -> str:
    return f"{v:,.0f}"


def _build_histogram_svg(bs: BootstrapResult, width: int = 720, height: int = 240, bins: int = 32) -> str:
    vals = bs.simulated_totals
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, 1.0)
    counts = [0] * bins
    for v in vals:
        idx = min(bins - 1, int((v - lo) / span * bins))
        counts[idx] += 1
    max_c = max(counts) or 1

    pad_l, pad_r, pad_t, pad_b = 50, 20, 24, 38
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    bar_w = plot_w / bins

    bars = []
    for i, c in enumerate(counts):
        bh = (c / max_c) * plot_h
        x = pad_l + i * bar_w
        y = pad_t + (plot_h - bh)
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(1.0, bar_w - 1.5):.1f}" '
            f'height="{bh:.1f}" rx="2" fill="#f97316" fill-opacity="0.78" />'
        )

    def x_pos(val: float) -> float:
        return pad_l + max(0.0, min(1.0, (val - lo) / span)) * plot_w

    markers = [
        (bs.mean, "Mean", "#38bdf8"),
        (bs.var_95, "VaR 95%", "#facc15"),
        (bs.var_995, "VaR 99.5%", "#ef4444"),
    ]
    lines = []
    for val, label, color in markers:
        xp = x_pos(val)
        lines.append(
            f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{pad_t + plot_h}" '
            f'stroke="{color}" stroke-width="2" stroke-dasharray="4 3" />'
            f'<text x="{xp:.1f}" y="{pad_t - 6}" fill="{color}" font-size="11" '
            f'text-anchor="middle" font-weight="600">{label}</text>'
        )

    ticks = [lo, lo + span * 0.25, lo + span * 0.5, lo + span * 0.75, hi]
    axis_labels = [
        f'<text x="{x_pos(t):.1f}" y="{height - 10}" fill="#94a3b8" font-size="11" text-anchor="middle">{_fmt(t)}</text>'
        for t in ticks
    ]

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="auto" '
        f'style="background:#fffaf3;border-radius:12px;border:1px solid rgba(180,83,9,0.16)">'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#d6ccc2" />'
        + "".join(bars)
        + "".join(lines)
        + "".join(axis_labels)
        + "</svg>"
    )


def generate_html_report(
    triangle: LossTriangle,
    cl: ChainLadderResult,
    bf: BornhuetterFergusonResult | None = None,
    cc: CapeCodResult | None = None,
    bootstrap: BootstrapResult | None = None,
    output_path: str | Path | None = None,
) -> str:
    """Render a standalone HTML actuarial reserving dashboard."""
    rows_html = []
    for i, orig in enumerate(cl.origin_labels):
        bf_cell = f"<td>{_fmt(bf.ibnr[i])}</td>" if bf else ""
        cc_cell = f"<td>{_fmt(cc.ibnr[i])}</td>" if cc else ""
        rows_html.append(
            f"<tr><td><strong>{html.escape(orig)}</strong></td>"
            f"<td>{_fmt(cl.latest_paid[i])}</td>"
            f"<td>{_fmt(cl.ultimate[i])}</td>"
            f"<td>{_fmt(cl.ibnr[i])}</td>"
            f"<td>{_fmt(cl.mack_std_error[i])}</td>"
            f"{bf_cell}{cc_cell}</tr>"
        )

    bf_head = "<th>BF IBNR</th>" if bf else ""
    cc_head = "<th>Cape Cod IBNR</th>" if cc else ""
    bf_tot = f"<td><strong>{_fmt(bf.total_ibnr)}</strong></td>" if bf else ""
    cc_tot = f"<td><strong>{_fmt(cc.total_ibnr)}</strong></td>" if cc else ""

    bs_section = ""
    if bootstrap:
        hist_svg = _build_histogram_svg(bootstrap)
        bs_section = f"""
        <section class="card">
          <h2>ODP Bootstrap Reserve Distribution ({bootstrap.n_simulations:,} Simulations)</h2>
          <div class="kpi-grid">
            <div class="kpi"><span>Bootstrap Mean</span><strong>{_fmt(bootstrap.mean)}</strong></div>
            <div class="kpi"><span>Std Dev (CoV {bootstrap.cv:.1%})</span><strong>{_fmt(bootstrap.std_dev)}</strong></div>
            <div class="kpi"><span>VaR 95% / TVaR 95%</span><strong>{_fmt(bootstrap.var_95)} / {_fmt(bootstrap.tvar_95)}</strong></div>
            <div class="kpi"><span>Solvency II VaR 99.5% (SCR)</span><strong>{_fmt(bootstrap.var_995)} ({_fmt(bootstrap.solvency_ii_scr_proxy)})</strong></div>
          </div>
          <div style="margin-top:16px">{hist_svg}</div>
        </section>
        """

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Actuarial Reserving Report — {html.escape(triangle.name)}</title>
  <style>
    body {{ font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: linear-gradient(155deg, #fdfaf5 0%, #fff4e6 55%, #fae8d0 100%); color: #292524; margin: 0; padding: 32px; }}
    .wrap {{ max-width: 1080px; margin: 0 auto; }}
    h1 {{ font-size: 1.9rem; margin: 0 0 6px; color: #7c2d12; }}
    .sub {{ color: #78716c; margin-bottom: 24px; }}
    .card {{ background: rgba(255, 254, 251, 0.9); border: 1px solid rgba(180, 83, 9, 0.16); border-radius: 16px; padding: 24px; margin-bottom: 20px; box-shadow: 0 10px 26px rgba(124, 45, 18, 0.06); }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; }}
    .kpi {{ background: #fff7ed; border: 1px solid rgba(234, 88, 12, 0.16); border-radius: 12px; padding: 14px 16px; }}
    .kpi span {{ display: block; font-size: 0.8rem; color: #78716c; margin-bottom: 4px; }}
    .kpi strong {{ font-size: 1.2rem; color: #c2410c; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.92rem; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid rgba(180, 83, 9, 0.12); text-align: right; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ color: #78716c; font-weight: 600; }}
    tr.total td {{ border-top: 2px solid #ea580c; color: #7c2d12; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Actuarial Loss Reserving Report</h1>
    <div class="sub">Triangle: {html.escape(triangle.name)} · Generated by actuarial-loss-reserving-engine</div>

    <section class="card">
      <div class="kpi-grid">
        <div class="kpi"><span>Total Paid to Date</span><strong>{_fmt(cl.total_latest)}</strong></div>
        <div class="kpi"><span>Chain-Ladder Ultimate</span><strong>{_fmt(cl.total_ultimate)}</strong></div>
        <div class="kpi"><span>Chain-Ladder IBNR</span><strong>{_fmt(cl.total_ibnr)}</strong></div>
        <div class="kpi"><span>Mack Std Error (CoV {cl.total_cv:.1%})</span><strong>{_fmt(cl.total_std_error)}</strong></div>
      </div>
    </section>

    <section class="card">
      <h2>Reserve Summary by Origin Period</h2>
      <table>
        <thead>
          <tr><th>Origin</th><th>Latest Paid</th><th>CL Ultimate</th><th>CL IBNR</th><th>Mack S.E.</th>{bf_head}{cc_head}</tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
          <tr class="total">
            <td><strong>Total</strong></td>
            <td><strong>{_fmt(cl.total_latest)}</strong></td>
            <td><strong>{_fmt(cl.total_ultimate)}</strong></td>
            <td><strong>{_fmt(cl.total_ibnr)}</strong></td>
            <td><strong>{_fmt(cl.total_std_error)}</strong></td>
            {bf_tot}{cc_tot}
          </tr>
        </tbody>
      </table>
    </section>

    {bs_section}
  </div>
</body>
</html>
"""
    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(doc, encoding="utf-8")
    return doc
