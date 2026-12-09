"""Coupled Satellite-to-Aviation Dependency Graph Engine."""

from dataclasses import asdict, dataclass, field
from typing import Any

from src.reconciler import ReconciledStormState


@dataclass
class DependencyReport:
    """Result of evaluating space hazards against satellite & aviation assets."""

    active_space_hazards: list[str] = field(default_factory=list)
    blocked_backups: list[str] = field(default_factory=list)
    coupled_traps: list[str] = field(default_factory=list)
    edges: list[dict[str, str]] = field(default_factory=list)
    leo_drag_multiplier: float = 1.0
    subpolar_reroute_required: bool = False
    flight_level_cap_required: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_dependencies(
    state: ReconciledStormState,
    sat_asset: dict[str, Any],
    flight_asset: dict[str, Any],
) -> DependencyReport:
    """Evaluate how solar disturbances cascade from satellites to aviation fallbacks."""
    hazards: list[str] = []
    blocked: list[str] = []
    traps: list[str] = []
    edges: list[dict[str, str]] = []

    orbit_type = str(sat_asset.get("orbit_type", "LEO")).upper()
    sat_alt = float(sat_asset.get("altitude_km", 550))
    sat_role = str(sat_asset.get("role", "Spacecraft"))

    max_lat = float(flight_asset.get("max_lat_deg", 45.0))
    cruise_fl = int(flight_asset.get("cruise_fl", 350))
    planned_approach = str(flight_asset.get("planned_approach", "ILS")).upper()

    g = state.effective_g
    s = state.effective_s
    r = state.effective_r
    hp30 = state.max_hp30

    drag_mult = 1.0
    if g >= 5 or hp30 >= 9.0:
        drag_mult = 6.5
    elif g == 4 or hp30 >= 8.0:
        drag_mult = 4.5
    elif g == 3 or hp30 >= 7.0:
        drag_mult = 2.2

    # 1. LEO Thermospheric Drag Surge
    if g >= 3 or hp30 >= 7.0:
        hazards.append("LEO_DRAG_SURGE")
        edges.append(
            {
                "source": f"Geomagnetic G{g} / Hp30={hp30:.1f}",
                "target": f"{sat_asset.get('asset_id', 'LEO-SAT')} ({orbit_type} {int(sat_alt)}km)",
                "status": "CRITICAL" if (orbit_type == "LEO" and g >= 4) else "WARNING",
                "reason": f"Thermospheric density surge (~{drag_mult}x drag); increases orbit decay & conjunction uncertainty.",
            }
        )

    # 2. Radiation SEU / SEL Risk
    if s >= 2 or state.icao_radiation != "NONE":
        hazards.append("SEU_RADIATION_UPSET")
        edges.append(
            {
                "source": f"Solar Proton Storm S{s}",
                "target": f"{sat_asset.get('asset_id', 'SAT')} Avionics & Polar Flight <=FL340",
                "status": "CRITICAL" if s >= 3 else "WARNING",
                "reason": "Elevated >10 MeV proton flux causes spacecraft SEU/SEL & high-altitude aviation radiation.",
            }
        )

    # 3. Surface & Internal Charging
    if g >= 4 or hp30 >= 8.0 or s >= 3:
        hazards.append("SURFACE_INTERNAL_CHARGING")
        edges.append(
            {
                "source": f"Magnetospheric Storm G{g}/S{s}",
                "target": f"{orbit_type} HV Payload & Bus ({sat_role})",
                "status": "CRITICAL" if g >= 4 else "WARNING",
                "reason": "Surface/dielectric charging requires HV payload standby and telemetry monitoring.",
            }
        )

    # 4. SBAS / WAAS & GNSS Scintillation -> Block WAAS_LPV_APPROACH & GBAS_GLS
    if g >= 4 or hp30 >= 8.0 or state.icao_gnss == "SEV":
        hazards.append("SBAS_WAAS_IONO_DEGRADED")
        blocked.extend(["WAAS_LPV_APPROACH", "GBAS_GLS"])
        edges.append(
            {
                "source": f"Ionospheric TEC Storm G{g}/Hp30={hp30:.1f}",
                "target": "GEO WAAS / MEO GNSS Precision Guidance",
                "status": "BLOCKED",
                "reason": "SBAS GIVE bounds exceed 6m; block WAAS LPV & GBAS approaches, mandate ILS or baro-LNAV.",
            }
        )

    # 5. Polar SATCOM Scintillation (high-latitude flights >= 58N during G4+ or S3+)
    if (g >= 4 or hp30 >= 8.0 or s >= 3) and max_lat >= 58.0:
        hazards.append("POLAR_SATCOM_SCINTILLATION")
        blocked.append("POLAR_SATCOM_CPDLC")
        edges.append(
            {
                "source": f"Polar Scintillation G{g}/S{s} (>=58N)",
                "target": f"Flight {flight_asset.get('flight_id', '')} Polar SATCOM CPDLC",
                "status": "BLOCKED",
                "reason": "Polar phase scintillation degrades L/Ka-band SATCOM above 60N; SATCOM backup unreliable.",
            }
        )

    # 6. Solar Flare HF Blackout
    if r >= 3 or state.icao_hf == "SEV":
        hazards.append("HF_IONO_BLACKOUT")
        blocked.append("HF_RADIO_VOICE_DATA")
        edges.append(
            {
                "source": f"X-Ray Flare R{r} / ICAO HF SEV",
                "target": f"Flight {flight_asset.get('flight_id', '')} HF Voice & Datalink",
                "status": "BLOCKED",
                "reason": "Sunlit D-region absorption causes polar & oceanic HF communication blackout.",
            }
        )

    # Coupled Trap A: Dual Long-Range Comm Trap (both HF and Polar SATCOM degraded above 60N)
    subpolar_reroute = False
    if "HF_RADIO_VOICE_DATA" in blocked and "POLAR_SATCOM_CPDLC" in blocked:
        traps.append("COUPLED_DUAL_COMM_TRAP")
        subpolar_reroute = True
        edges.append(
            {
                "source": "COUPLED TRAP (HF + Polar SATCOM Down)",
                "target": f"Route {flight_asset.get('route', '')} Sub-Polar Reroute <60N",
                "status": "TRAP_ALERT",
                "reason": "Standard HF->SATCOM fallback fails simultaneously; mandatory reroute below 60N.",
            }
        )
    elif "POLAR_SATCOM_CPDLC" in blocked and max_lat >= 60.0 and s >= 2:
        traps.append("POLAR_SINGLE_COMM_DEGRADATION")
        subpolar_reroute = True
        edges.append(
            {
                "source": "Polar SATCOM + S2/S3 Radiation",
                "target": f"Route {flight_asset.get('route', '')} Sub-Polar Reroute <60N",
                "status": "TRAP_ALERT",
                "reason": "High-latitude radiation + SATCOM scintillation triggers equatorward diversion <60N.",
            }
        )

    # Coupled Trap B: Planned WAAS LPV Approach Blocked by SBAS Storm
    if "WAAS_LPV_APPROACH" in blocked and planned_approach == "WAAS_LPV":
        traps.append("COUPLED_WAAS_LPV_TRAP")
        edges.append(
            {
                "source": "COUPLED TRAP (WAAS SBAS Unavailable)",
                "target": f"Flight {flight_asset.get('flight_id', '')} LPV Approach Blocked",
                "status": "TRAP_ALERT",
                "reason": "Planned WAAS_LPV approach is degraded by geomagnetic storm; force ILS / LNAV alternate.",
            }
        )

    fl_cap_required = (s >= 2 or state.icao_radiation != "NONE") and cruise_fl > 340 and max_lat >= 55.0

    # Deduplicate preserving order
    blocked_unique = list(dict.fromkeys(blocked))
    hazards_unique = list(dict.fromkeys(hazards))
    traps_unique = list(dict.fromkeys(traps))

    return DependencyReport(
        active_space_hazards=hazards_unique,
        blocked_backups=blocked_unique,
        coupled_traps=traps_unique,
        edges=edges,
        leo_drag_multiplier=drag_mult,
        subpolar_reroute_required=subpolar_reroute,
        flight_level_cap_required=fl_cap_required,
    )
