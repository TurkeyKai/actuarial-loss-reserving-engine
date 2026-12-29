"""Unit tests for the Actuarial Loss Reserving Engine."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reserving_engine import (
    BornhuetterFerguson,
    CapeCod,
    ChainLadder,
    ODPBootstrap,
    generate_html_report,
    generate_reserve_adequacy_memo,
    load_mack_genins_triangle,
    load_uk_motor_triangle,
)
from reserving_engine.cli import main as cli_main


class TestReservingEngine(unittest.TestCase):
    def test_cumulative_incremental_roundtrip(self) -> None:
        tri, _ = load_mack_genins_triangle()
        inc = tri.to_incremental()
        rebuilt = inc.to_cumulative()
        for r1, r2 in zip(tri.values, rebuilt.values):
            for v1, v2 in zip(r1, r2):
                if v1 is None:
                    self.assertIsNone(v2)
                else:
                    self.assertIsNotNone(v2)
                    self.assertAlmostEqual(v1, v2, places=6)

    def test_mack_1993_benchmark_exact(self) -> None:
        """Verify against Mack (1993) ASTIN Bulletin published GenIns results."""
        tri, _ = load_mack_genins_triangle()
        res = ChainLadder(method="volume").fit(tri)

        # Published Mack (1993) Table 2 total reserve = 18,680,856; total SE = 2,447,095
        self.assertAlmostEqual(res.total_ibnr, 18_680_856.0, delta=5.0)
        self.assertAlmostEqual(res.total_std_error, 2_447_095.0, delta=50.0)
        self.assertAlmostEqual(res.link_ratios[0], 3.490607, places=5)
        self.assertEqual(res.ibnr[0], 0.0)
        self.assertEqual(res.mack_std_error[0], 0.0)

    def test_bornhuetter_ferguson_and_cape_cod(self) -> None:
        tri, premiums = load_mack_genins_triangle()
        bf = BornhuetterFerguson().fit(tri, premiums, apriori_elr=0.75)
        cc = CapeCod().fit(tri, premiums)

        self.assertGreater(bf.total_ibnr, 0.0)
        self.assertAlmostEqual(bf.total_ultimate, bf.total_latest + bf.total_ibnr, places=6)
        self.assertGreater(cc.implied_elr, 0.5)
        self.assertLess(cc.implied_elr, 1.2)
        self.assertAlmostEqual(cc.total_ultimate, cc.total_latest + cc.total_ibnr, places=6)

    def test_odp_bootstrap_distribution_properties(self) -> None:
        tri, _ = load_uk_motor_triangle()
        cl = ChainLadder().fit(tri)
        bs = ODPBootstrap(n_simulations=1500, seed=123).run(tri)

        # Bootstrap mean should stay close to deterministic Chain-Ladder IBNR
        rel_err = abs(bs.mean - cl.total_ibnr) / cl.total_ibnr
        self.assertLess(rel_err, 0.12)
        # Tail risk monotonicity
        self.assertLessEqual(bs.var_75, bs.var_90)
        self.assertLessEqual(bs.var_90, bs.var_95)
        self.assertLessEqual(bs.var_95, bs.var_99)
        self.assertLessEqual(bs.var_99, bs.var_995)
        self.assertLessEqual(bs.var_995, bs.tvar_995)
        self.assertGreater(bs.solvency_ii_scr_proxy, 0.0)

    def test_tail_factor_and_html_report(self) -> None:
        tri, premiums = load_mack_genins_triangle()
        tail = tri.estimate_tail_factor()
        self.assertGreaterEqual(tail, 1.0)
        self.assertLess(tail, 1.25)

        cl = ChainLadder().fit(tri)
        bf = BornhuetterFerguson().fit(tri, premiums, apriori_elr=0.72)
        cc = CapeCod().fit(tri, premiums)
        bs = ODPBootstrap(n_simulations=200, seed=7).run(tri)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.html"
            html_doc = generate_html_report(tri, cl, bf=bf, cc=cc, bootstrap=bs, output_path=out)
            self.assertTrue(out.exists())
            self.assertIn("Actuarial Loss Reserving Report", html_doc)
            self.assertIn("<svg", html_doc)

    def test_simple_average_chain_ladder_and_uk_motor_identities(self) -> None:
        tri, premiums = load_uk_motor_triangle()
        cl_vol = ChainLadder(method="volume").fit(tri)
        cl_sim = ChainLadder(method="simple").fit(tri)

        self.assertGreater(cl_vol.total_ibnr, 0.0)
        self.assertGreater(cl_sim.total_ibnr, 0.0)
        self.assertAlmostEqual(cl_sim.total_ultimate, cl_sim.total_latest + cl_sim.total_ibnr, places=6)
        self.assertEqual(len(cl_vol.link_ratios), len(cl_sim.link_ratios))
        self.assertTrue(all(f >= 1.0 for f in cl_vol.link_ratios))
        self.assertEqual(len(premiums), len(tri.values))

    def test_lm_studio_reserve_memo_live_mocked(self) -> None:
        tri, premiums = load_mack_genins_triangle()
        cl = ChainLadder().fit(tri)
        bf = BornhuetterFerguson().fit(tri, premiums, apriori_elr=0.72)
        fake = {
            "model": "qwen2.5-14b",
            "choices": [{"message": {"content": "ASOP 43 Review: Reserves are well-calibrated with BF dampening."}}],
        }

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass

        with patch("urllib.request.urlopen", return_value=_Resp(json.dumps(fake).encode("utf-8"))):
            res = generate_reserve_adequacy_memo(tri.name, cl, bf=bf)
        self.assertEqual(res["mode"], "lm_studio_live")
        self.assertIn("ASOP 43", res["memo"])

    def test_lm_studio_reserve_memo_offline_fallback(self) -> None:
        tri, premiums = load_mack_genins_triangle()
        cl = ChainLadder().fit(tri)
        bf = BornhuetterFerguson().fit(tri, premiums, apriori_elr=0.72)
        cc = CapeCod().fit(tri, premiums)
        bs = ODPBootstrap(n_simulations=150, seed=11).run(tri)

        with patch("urllib.request.urlopen", side_effect=OSError("Connection refused")):
            res = generate_reserve_adequacy_memo(tri.name, cl, bf=bf, cc=cc, bootstrap=bs)
        self.assertEqual(res["mode"], "offline_deterministic_fallback")
        self.assertIn("Mack Chain-Ladder Best Estimate IBNR", res["memo"])
        self.assertIn("Solvency II", res["memo"])

    def test_medial_link_method_and_cli_execution(self) -> None:
        tri, _ = load_mack_genins_triangle()
        cl_med = ChainLadder(method="medial").fit(tri)
        self.assertGreater(cl_med.total_ibnr, 0.0)
        rc = cli_main(["--dataset", "uk_motor", "--bootstrap", "100", "--seed", "7"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
