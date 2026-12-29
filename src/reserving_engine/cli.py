"""Command-line interface for the Actuarial Loss Reserving Engine."""

from __future__ import annotations

import argparse
from typing import Sequence

from .bootstrap import ODPBootstrap
from .lm_studio import DEFAULT_LM_STUDIO_URL, DEFAULT_MODEL, generate_reserve_adequacy_memo
from .methods import BornhuetterFerguson, CapeCod, ChainLadder
from .report import generate_html_report
from .triangle import load_mack_genins_triangle, load_uk_motor_triangle


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="reserving-engine",
        description="P&C Actuarial Loss Reserving & Solvency II Reserve Risk CLI.",
    )
    parser.add_argument(
        "--dataset",
        choices=["mack1993", "uk_motor"],
        default="mack1993",
        help="Built-in actuarial benchmark triangle.",
    )
    parser.add_argument(
        "--link-method",
        choices=["volume", "simple", "medial"],
        default="volume",
        help="Age-to-age development factor estimator.",
    )
    parser.add_argument(
        "--elr",
        type=float,
        default=0.72,
        help="A priori Expected Loss Ratio for Bornhuetter-Ferguson.",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=2000,
        help="Number of ODP Bootstrap Monte Carlo simulations (0 to skip).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--report", type=str, default=None, help="Optional HTML report output path.")
    parser.add_argument("--lm-studio", action="store_true", help="Generate ASOP 43 reserve memo via local LM Studio.")
    parser.add_argument("--lm-studio-url", default=DEFAULT_LM_STUDIO_URL, help="Local LM Studio OpenAI-compatible URL.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Local LM Studio model identifier.")
    args = parser.parse_args(argv)

    tri, premiums = (
        load_mack_genins_triangle() if args.dataset == "mack1993" else load_uk_motor_triangle()
    )

    cl = ChainLadder(method=args.link_method).fit(tri)
    bf = BornhuetterFerguson(method=args.link_method).fit(tri, premiums, apriori_elr=args.elr)
    cc = CapeCod(method=args.link_method).fit(tri, premiums)
    bs = ODPBootstrap(n_simulations=args.bootstrap, seed=args.seed).run(tri) if args.bootstrap > 0 else None

    print(f"=== {tri.name} ===")
    print(f"Link ratios ({args.link_method}): " + ", ".join(f"{x:.4f}" for x in cl.link_ratios))
    print(f"Chain-Ladder IBNR : {cl.total_ibnr:,.2f}  (Mack SE: {cl.total_std_error:,.2f}, CoV: {cl.total_cv:.2%})")
    print(f"Bornhuetter-Ferg. : {bf.total_ibnr:,.2f}  (a priori ELR: {args.elr:.1%})")
    print(f"Cape Cod IBNR     : {cc.total_ibnr:,.2f}  (implied ELR: {cc.implied_elr:.2%})")

    if bs:
        print(
            f"ODP Bootstrap     : Mean={bs.mean:,.2f}, SD={bs.std_dev:,.2f}, "
            f"VaR95={bs.var_95:,.2f}, VaR99.5={bs.var_995:,.2f}, TVaR99.5={bs.tvar_995:,.2f}"
        )

    if args.lm_studio:
        memo_res = generate_reserve_adequacy_memo(
            tri.name, cl, bf=bf, cc=cc, bootstrap=bs, base_url=args.lm_studio_url, model=args.model
        )
        print(f"\n--- Reserve Adequacy Memo ({memo_res['mode']}) ---")
        print(memo_res["memo"])

    if args.report:
        generate_html_report(tri, cl, bf=bf, cc=cc, bootstrap=bs, output_path=args.report)
        print(f"Saved HTML report to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
