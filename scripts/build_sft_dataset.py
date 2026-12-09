"""Build 240 ChatML QLoRA training/validation examples (zero 2024 holdout leakage)."""

import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dependency_engine import evaluate_dependencies
from src.parser import parse_bulletins
from src.rag_engine import HybridManualRAG
from src.reconciler import reconcile_alerts
from src.slm_advisor import (
    SYSTEM_PROMPT,
    _build_rag_query,
    build_user_prompt,
    synthesize_grounded_advisory,
)

SATELLITES = [
    {"asset_id": "SYN-LEO-520", "orbit_type": "LEO", "altitude_km": 520, "inclination_deg": 97.5, "role": "Earth Observation"},
    {"asset_id": "SYN-CUBE-460", "orbit_type": "LEO", "altitude_km": 460, "inclination_deg": 98.0, "role": "CubeSat Demo"},
    {"asset_id": "SYN-MEO-GNSS", "orbit_type": "MEO", "altitude_km": 20200, "inclination_deg": 55.0, "role": "PNT Navigation"},
    {"asset_id": "SYN-GEO-SBAS", "orbit_type": "GEO", "altitude_km": 35786, "inclination_deg": 0.2, "role": "SBAS Navigation Payload"},
]

FLIGHTS = [
    {"flight_id": "SYN101", "route": "EWR-DEL", "origin": "KEWR", "destination": "VIDP", "max_lat_deg": 77.0, "cruise_fl": 380, "primary_comm": "HF", "backup_comm": "SATCOM_CPDLC", "planned_approach": "ILS"},
    {"flight_id": "SYN204", "route": "CDG-BOS", "origin": "LFPG", "destination": "KBOS", "max_lat_deg": 56.5, "cruise_fl": 360, "primary_comm": "SATCOM_CPDLC", "backup_comm": "HF", "planned_approach": "WAAS_LPV"},
    {"flight_id": "SYN312", "route": "MSP-RST", "origin": "KMSP", "destination": "KRST", "max_lat_deg": 44.8, "cruise_fl": 250, "primary_comm": "VHF", "backup_comm": "VHF", "planned_approach": "WAAS_LPV"},
    {"flight_id": "SYN488", "route": "ANC-AMS", "origin": "PANC", "destination": "EHAM", "max_lat_deg": 75.0, "cruise_fl": 360, "primary_comm": "SATCOM_CPDLC", "backup_comm": "HF", "planned_approach": "WAAS_LPV"},
]


def _make_bulletins(rng: random.Random, idx: int, r: int, s: int, g: int, conflict: bool) -> list[dict]:
    year = 2022 if idx % 3 == 0 else (2023 if idx % 3 == 1 else 2025)
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    ts = f"{year}-{month:02d}-{day:02d}T{rng.randint(0,23):02d}:15:00Z"
    hp_base = {0: 2.33, 1: 5.00, 2: 6.00, 3: 7.00, 4: 8.33, 5: 9.67}[g]
    hp = round(hp_base + rng.uniform(0.0, 0.35), 2)

    bulletins = [
        {
            "source": "NOAA_SWPC",
            "timestamp_utc": ts,
            "text": f"ALERT: Geomagnetic G{g} (Kp={min(9, g+4)}), Radiation S{s}, Radio Blackout R{r}.",
        },
        {
            "source": "GFZ_HP30",
            "timestamp_utc": ts,
            "text": f"GFZ Potsdam Hp30 = {hp:.2f} (synthetic storm calibration window {idx}).",
        },
    ]

    if g >= 3 or r >= 3:
        bulletins.append(
            {
                "source": "NASA_DONKI",
                "timestamp_utc": ts,
                "text": f"DONKI CME/FLR: {'X2.1 flare + ' if r >= 3 else ''}halo CME impact Kp={min(9, g+4)}.",
            }
        )

    effects = []
    if r >= 3:
        effects.append("HF COM SEV")
    if g >= 4 and not conflict:
        effects.append("GNSS SEV")
    elif g >= 3:
        effects.append("GNSS MOD")
    if s >= 2 and not conflict:
        effects.append("RADIATION MOD")

    band = "HNH" if (conflict and g >= 4) else "HNH MNH"
    eff_text = " AND ".join(effects) if effects else "GNSS MOD"
    bulletins.append(
        {
            "source": "ICAO_PECASUS",
            "timestamp_utc": ts,
            "text": f"SWX ADVISORY: SWX EFFECT: {eff_text}. {band}. {'ABV FL340.' if s >= 2 else ''}",
        }
    )
    return bulletins


def main() -> None:
    rng = random.Random(20261207)
    rag = HybridManualRAG()
    by_id = {d["doc_id"]: d for d in rag.docs}
    out_dir = ROOT / "data" / "sft"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for idx in range(240):
        r = rng.choice([0, 1, 3, 4])
        s = rng.choice([0, 1, 2, 3])
        g = rng.choice([1, 2, 3, 4, 5])
        conflict = rng.choice([True, False])
        sat = SATELLITES[idx % len(SATELLITES)]
        flt = FLIGHTS[(idx // len(SATELLITES)) % len(FLIGHTS)]

        raw_bulletins = _make_bulletins(rng, idx, r, s, g, conflict)
        alerts = parse_bulletins(raw_bulletins)
        state = reconcile_alerts(alerts)
        dep = evaluate_dependencies(state, sat, flt)
        docs = rag.retrieve(_build_rag_query(state, dep, sat, flt), domain="both", top_k=8)

        existing = {d["doc_id"] for d in docs}
        for needed in [
            "NOAA_SWPC_Scale_Ref" if state.conflict_detected else "",
            "NASA_LEO_Drag_SOP_Sec2.4" if "LEO_DRAG_SURGE" in dep.active_space_hazards else "",
            "NASA_SmallSat_FDIR_Sec5.1" if "SEU_RADIATION_UPSET" in dep.active_space_hazards else "",
            "NASA_HDBK_4002B_Sec4.3" if "SURFACE_INTERNAL_CHARGING" in dep.active_space_hazards else "",
            "FAA_AIM_1-1-18_WAAS" if "WAAS_LPV_APPROACH" in dep.blocked_backups else "",
            "FAA_AC_91-85B_Polar" if "POLAR_SATCOM_CPDLC" in dep.blocked_backups else "",
            "ICAO_Doc10100_Sec3.2_HF" if "HF_IONO_BLACKOUT" in dep.blocked_backups else "",
            "ICAO_Doc10100_Sec3.5_RAD" if dep.flight_level_cap_required else "",
        ]:
            if needed and needed not in existing and needed in by_id:
                docs.append(by_id[needed])
                existing.add(needed)

        user_prompt = build_user_prompt(state, dep, sat, flt, docs)
        target_json = synthesize_grounded_advisory(state, dep, sat, flt, docs, mode="full")
        records.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": json.dumps(target_json)},
                ]
            }
        )

    rng.shuffle(records)
    train_rows = records[:200]
    valid_rows = records[200:]

    train_path = out_dir / "train.jsonl"
    valid_path = out_dir / "valid.jsonl"
    with open(train_path, "w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row) + "\n")
    with open(valid_path, "w", encoding="utf-8") as f:
        for row in valid_rows:
            f.write(json.dumps(row) + "\n")

    print(f"Generated {len(train_rows)} train and {len(valid_rows)} valid examples in {out_dir}")


if __name__ == "__main__":
    main()
