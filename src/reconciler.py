"""Cross-agency conflict detection and safety-first storm reconciliation."""

from dataclasses import asdict, dataclass, field
from typing import Any

from src.parser import NormalizedAlert


@dataclass
class ReconciledStormState:
    """Reconciled operational storm summary across NOAA SWPC, NASA DONKI, GFZ, and ICAO."""

    timestamp_utc: str
    effective_r: int
    effective_s: int
    effective_g: int
    max_kp: float
    max_hp30: float
    icao_hf: str
    icao_gnss: str
    icao_radiation: str
    affected_lat_min: float
    affected_lat_max: float
    rad_fl_ceiling: int
    conflict_detected: bool
    conflicts: list[str] = field(default_factory=list)
    confidence_score: float = 1.0
    sources_seen: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rank_sev(val: str) -> int:
    return {"NONE": 0, "MOD": 1, "SEV": 2}.get(val, 0)


def reconcile_alerts(alerts: list[NormalizedAlert], fallback_ts: str = "") -> ReconciledStormState:
    """Compute conservative maximum effective storm state and flag agency discrepancies."""
    if not alerts:
        return ReconciledStormState(
            timestamp_utc=fallback_ts,
            effective_r=0,
            effective_s=0,
            effective_g=0,
            max_kp=0.0,
            max_hp30=0.0,
            icao_hf="NONE",
            icao_gnss="NONE",
            icao_radiation="NONE",
            affected_lat_min=60.0,
            affected_lat_max=90.0,
            rad_fl_ceiling=340,
            conflict_detected=False,
            conflicts=[],
            confidence_score=1.0,
            sources_seen=[],
        )

    ts = max((a.timestamp_utc for a in alerts if a.timestamp_utc), default=fallback_ts)
    eff_r = max(a.r_scale for a in alerts)
    eff_s = max(a.s_scale for a in alerts)
    eff_g = max(a.g_scale for a in alerts)
    max_kp = max(a.kp_index for a in alerts)
    max_hp30 = max(a.hp30_index for a in alerts)

    icao_hf = max((a.icao_hazards.get("HF_COM", "NONE") for a in alerts), key=_rank_sev)
    icao_gnss = max((a.icao_hazards.get("GNSS", "NONE") for a in alerts), key=_rank_sev)
    icao_rad = max((a.icao_hazards.get("RADIATION", "NONE") for a in alerts), key=_rank_sev)

    # Conservative upgrades based on ICAO advisories if NOAA text lacked explicit scales
    if icao_hf == "SEV" and eff_r < 3:
        eff_r = 3
    if icao_rad == "SEV" and eff_s < 3:
        eff_s = 3
    elif icao_rad == "MOD" and eff_s < 2:
        eff_s = 2

    lat_min = min(a.lat_min for a in alerts)
    if eff_g >= 5 or max_hp30 >= 9.0:
        lat_min = min(lat_min, 35.0)
    elif eff_g == 4 or max_hp30 >= 8.0:
        lat_min = min(lat_min, 40.0)

    conflicts: list[str] = []
    icao_alerts = [a for a in alerts if "ICAO" in a.source]

    # Conflict 1: Severe geomagnetic storm (G4/G5 or Hp30 >= 8.0) vs ICAO GNSS under-reporting
    if (eff_g >= 4 or max_hp30 >= 8.0) and icao_alerts:
        if icao_gnss != "SEV":
            conflicts.append(
                f"Severity Conflict: NOAA/GFZ indicates G{eff_g} (Hp30={max_hp30:.2f}), "
                f"whereas ICAO SWX reports GNSS={icao_gnss} (< SEV)."
            )

    # Conflict 2: Radiation storm (S2+) active in NOAA/DONKI while ICAO RADIATION missing or under-reported
    if eff_s >= 2 and icao_alerts:
        if icao_rad == "NONE":
            conflicts.append(
                f"Radiation Lag Conflict: NOAA/DONKI reports S{eff_s} proton storm, "
                "but ICAO SWX omits RADIATION advisory."
            )
        elif eff_s >= 3 and icao_rad == "MOD":
            conflicts.append(
                f"Radiation Severity Conflict: NOAA/DONKI reports S{eff_s} (>= S3), "
                "whereas ICAO SWX reports RADIATION=MOD (< SEV)."
            )

    # Conflict 3: Latitude band disagreement (ICAO restricts to HNH 60N-90N during G4/G5 MNH expansion)
    if (eff_g >= 4 or max_hp30 >= 8.0) and icao_alerts:
        icao_lat_min = min(a.lat_min for a in icao_alerts)
        if icao_lat_min >= 60.0 and lat_min <= 45.0:
            conflicts.append(
                f"Latitude Band Conflict: Geomagnetic/Hp30 disturbance reaches ~{int(lat_min)}N (MNH), "
                f"but ICAO advisory only specifies HNH (>={int(icao_lat_min)}N)."
            )

    # Conflict 4: HF R3+ blackout active in NOAA/DONKI while ICAO HF_COM advisory missing
    if eff_r >= 3 and icao_alerts and icao_hf == "NONE":
        conflicts.append(
            f"HF Blackout Conflict: Solar flare R{eff_r} active, while ICAO SWX omits HF COM advisory."
        )

    confidence = max(0.55, round(1.0 - 0.12 * len(conflicts), 2))
    sources = sorted({a.source for a in alerts if a.source})

    return ReconciledStormState(
        timestamp_utc=ts,
        effective_r=eff_r,
        effective_s=eff_s,
        effective_g=eff_g,
        max_kp=round(max_kp, 2),
        max_hp30=round(max_hp30, 2),
        icao_hf=icao_hf,
        icao_gnss=icao_gnss,
        icao_radiation=icao_rad,
        affected_lat_min=lat_min,
        affected_lat_max=90.0,
        rad_fl_ceiling=340,
        conflict_detected=bool(conflicts),
        conflicts=conflicts,
        confidence_score=confidence,
        sources_seen=sources,
    )
