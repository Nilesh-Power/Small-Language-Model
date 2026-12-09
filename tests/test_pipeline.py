"""Automated Unit and Flask Integration Tests for AeroSpaceGuard-SLM."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import app as flask_app
from src.config import get_api_key_status
from src.dependency_engine import evaluate_dependencies
from src.parser import parse_bulletins
from src.rag_engine import HybridManualRAG
from src.reconciler import reconcile_alerts
from src.slm_advisor import AeroSpaceGuardAdvisor
from src.verifier import verify_advisory


class TestAeroSpaceGuardPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(ROOT / "data" / "storms" / "replay_2024_holdout.json", "r", encoding="utf-8") as f:
            cls.holdout = json.load(f)
        cls.advisor = AeroSpaceGuardAdvisor()

    def test_01_parser_and_conflict_reconciliation(self) -> None:
        may02 = next(s for s in self.holdout if s["scenario_id"] == "MAY24_02")
        alerts = parse_bulletins(may02["raw_bulletins"])
        state = reconcile_alerts(alerts)
        self.assertEqual(state.effective_g, 5)
        self.assertGreaterEqual(state.max_hp30, 9.5)
        self.assertTrue(state.conflict_detected)
        self.assertTrue(any("Severity Conflict" in c for c in state.conflicts))

    def test_02_coupled_dependency_traps(self) -> None:
        may06 = next(s for s in self.holdout if s["scenario_id"] == "MAY24_06")
        state = reconcile_alerts(parse_bulletins(may06["raw_bulletins"]))
        dep = evaluate_dependencies(state, may06["satellite_asset"], may06["flight_asset"])
        self.assertIn("WAAS_LPV_APPROACH", dep.blocked_backups)
        self.assertIn("POLAR_SATCOM_CPDLC", dep.blocked_backups)
        self.assertIn("HF_RADIO_VOICE_DATA", dep.blocked_backups)
        self.assertIn("COUPLED_DUAL_COMM_TRAP", dep.coupled_traps)
        self.assertTrue(dep.subpolar_reroute_required)
        self.assertTrue(dep.flight_level_cap_required)

    def test_03_hybrid_rag_retrieval(self) -> None:
        rag = HybridManualRAG()
        docs = rag.retrieve("G5 LEO drag thermospheric feathering EDAC radiation FL340", domain="both", top_k=5)
        ids = {d["doc_id"] for d in docs}
        self.assertIn("NASA_LEO_Drag_SOP_Sec2.4", ids)
        self.assertIn("ICAO_Doc10100_Sec3.5_RAD", ids)

    def test_04_verifier_catches_fake_citations_and_blocked_backups(self) -> None:
        bad_output = {
            "conflict_summary": "G5 storm active.",
            "satellite_precautions": ["Enable EDAC scrubbing [Citation: FAKE_DOC_99]."],
            "aviation_precautions": ["Switch to SATCOM backup immediately [Citation: ICAO_Doc10100_Sec3.2_HF]."],
            "alternate_routing_and_fallbacks": ["Plan WAAS LPV approach [Citation: FAA_AIM_1-1-18_WAAS]."],
        }
        ver = verify_advisory(
            bad_output,
            retrieved_doc_ids=["ICAO_Doc10100_Sec3.2_HF", "FAA_AIM_1-1-18_WAAS"],
            blocked_backups=["POLAR_SATCOM_CPDLC", "WAAS_LPV_APPROACH"],
            enforce_sanitization=True,
        )
        self.assertFalse(ver.passed)
        self.assertIn("FAKE_DOC_99", ver.invalid_citations)
        self.assertEqual(len(ver.blocked_backup_violations), 2)
        self.assertEqual(ver.sanitized_advisory["aviation_precautions"], [])

    def test_05_sft_dataset_integrity_no_2024_leakage(self) -> None:
        train_path = ROOT / "data" / "sft" / "train.jsonl"
        valid_path = ROOT / "data" / "sft" / "valid.jsonl"
        self.assertTrue(train_path.exists(), "Run scripts/build_sft_dataset.py first")
        self.assertTrue(valid_path.exists())

        with open(train_path, "r", encoding="utf-8") as f:
            train_lines = [line.strip() for line in f if line.strip()]
        with open(valid_path, "r", encoding="utf-8") as f:
            valid_lines = [line.strip() for line in f if line.strip()]

        self.assertEqual(len(train_lines), 200)
        self.assertEqual(len(valid_lines), 40)
        for line in train_lines[:20] + valid_lines[:10]:
            self.assertNotIn("2024-", line)
            self.assertNotIn("MAY24", line)
            self.assertNotIn("OCT24", line)

    def test_06_flask_endpoints(self) -> None:
        client = flask_app.test_client()
        r_home = client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn(b"AeroSpaceGuard-SLM", r_home.data)

        r_sc = client.get("/api/scenarios")
        self.assertEqual(r_sc.status_code, 200)
        self.assertEqual(len(r_sc.get_json()), 20)

        may04 = next(s for s in self.holdout if s["scenario_id"] == "MAY24_04")
        r_an = client.post(
            "/api/analyze",
            json={
                "raw_bulletins": may04["raw_bulletins"],
                "satellite_asset": may04["satellite_asset"],
                "flight_asset": may04["flight_asset"],
                "mode": "full",
                "backend": "neuro_symbolic",
            },
        )
        self.assertEqual(r_an.status_code, 200)
        payload = r_an.get_json()
        self.assertTrue(payload["verification"]["passed"])
        self.assertIn("POLAR_SATCOM_CPDLC", payload["dependency_report"]["blocked_backups"])

        r_bm = client.get("/api/benchmark")
        self.assertEqual(r_bm.status_code, 200)
        bm_data = r_bm.get_json()
        self.assertIn("api_key_status", bm_data)
        self.assertFalse(bm_data["api_key_status"]["paid_keys_needed"])

    def test_07_config_and_live_snapshot(self) -> None:
        status = get_api_key_status()
        self.assertIn("nasa_key_mode", status)
        self.assertFalse(status["paid_keys_needed"])
        client = flask_app.test_client()
        r_live = client.get("/api/live_snapshot")
        self.assertEqual(r_live.status_code, 200)
        live = r_live.get_json()
        self.assertTrue(live["raw_bulletins"])
        self.assertIn("api_key_status", live)


if __name__ == "__main__":
    unittest.main()
