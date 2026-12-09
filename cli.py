"""Terminal CLI for running AeroSpaceGuard-SLM on May/October 2024 storm replay scenarios."""

import argparse
import json
from pathlib import Path

from src.slm_advisor import AeroSpaceGuardAdvisor

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="AeroSpaceGuard-SLM Offline CLI")
    parser.add_argument("--scenario", default="MAY24_06", help="Scenario ID (e.g., MAY24_06, OCT24_02)")
    parser.add_argument("--list", action="store_true", help="List all 20 replay scenarios")
    parser.add_argument("--mode", default="full", choices=["full", "aviation_only_rag", "satellite_only_rag", "no_dependency_rag"])
    parser.add_argument("--backend", default="auto", choices=["auto", "ollama", "neuro_symbolic"])
    args = parser.parse_args()

    holdout_path = ROOT / "data" / "storms" / "replay_2024_holdout.json"
    with open(holdout_path, "r", encoding="utf-8") as f:
        scenarios = json.load(f)

    if args.list:
        for sc in scenarios:
            print(f"{sc['scenario_id']:10s} | {sc['timestamp_utc']} | {sc['title']}")
        return

    match = next((s for s in scenarios if s["scenario_id"] == args.scenario), None)
    if not match:
        raise SystemExit(f"Unknown scenario_id: {args.scenario}. Run --list to view IDs.")

    advisor = AeroSpaceGuardAdvisor()
    res = advisor.analyze(
        raw_bulletins=match["raw_bulletins"],
        sat_asset=match["satellite_asset"],
        flight_asset=match["flight_asset"],
        backend=args.backend,
        mode=args.mode,
    )

    print("=" * 78)
    print(f"SCENARIO : {match['scenario_id']} - {match['title']}")
    print(f"BACKEND  : {res['backend']} | MODE: {res['mode']} | LATENCY: {res['telemetry']['latency_ms']} ms")
    print(f"SCALES   : R{res['storm_state']['effective_r']} / S{res['storm_state']['effective_s']} / G{res['storm_state']['effective_g']} | Hp30={res['storm_state']['max_hp30']}")
    print(f"BLOCKED  : {res['dependency_report']['blocked_backups']}")
    print(f"TRAPS    : {res['dependency_report']['coupled_traps']}")
    print(f"VERIFIER : PASSED={res['verification']['passed']} ({res['verification']['grounded_claims']}/{res['verification']['total_claims']} cited)")
    print("-" * 78)
    print("CONFLICT ANALYSIS:\n ", res["advisory"]["conflict_summary"])
    print("\nSATELLITE PRECAUTIONS:")
    for item in res["advisory"]["satellite_precautions"]:
        print(" -", item)
    print("\nAVIATION PRECAUTIONS:")
    for item in res["advisory"]["aviation_precautions"]:
        print(" -", item)
    print("\nALTERNATE ROUTING & FALLBACKS:")
    for item in res["advisory"]["alternate_routing_and_fallbacks"]:
        print(" -", item)
    print("=" * 78)


if __name__ == "__main__":
    main()
