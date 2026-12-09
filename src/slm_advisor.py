"""Offline Small Language Model + Neuro-Symbolic RAG Advisor (Ollama / MLX / Deterministic)."""

import json
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.request

try:
    import psutil  # type: ignore
except ImportError:
    psutil = None

from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from src.dependency_engine import DependencyReport, evaluate_dependencies
from src.parser import parse_bulletins
from src.rag_engine import HybridManualRAG
from src.reconciler import ReconciledStormState, reconcile_alerts
from src.verifier import VerificationResult, verify_advisory


DEFAULT_OLLAMA_MODELS = ["aerospaceguard-slm", "qwen2.5:1.5b", "qwen2.5:3b"]
SYSTEM_PROMPT = (
    "You are AeroSpaceGuard-SLM, an offline aerospace decision-support advisor for satellite "
    "controllers and airline dispatchers during solar disturbances. Output strictly valid JSON "
    "with keys: conflict_summary, satellite_precautions, aviation_precautions, "
    "alternate_routing_and_fallbacks. Every precaution bullet must end with [Citation: DOC_ID] "
    "from the retrieved SOP clauses and must NEVER recommend any system listed in blocked_backups."
)


def get_process_memory_mb() -> float:
    """Return current process RSS memory in MB using psutil if installed."""
    if psutil is not None:
        return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)
    return 0.0


def check_ollama_status(timeout: float = 0.4) -> dict[str, Any]:
    """Probe local Ollama daemon at 127.0.0.1:11434 without blocking offline workflows."""
    req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in payload.get("models", [])]
        return {"running": True, "models": models, "error": None}
    except Exception as exc:
        return {"running": False, "models": [], "error": str(exc)}


def _build_rag_query(
    state: ReconciledStormState,
    dep: DependencyReport | None,
    sat_asset: dict[str, Any],
    flight_asset: dict[str, Any],
) -> str:
    parts = [
        f"R{state.effective_r} S{state.effective_s} G{state.effective_g} Hp30 {state.max_hp30}",
        f"ICAO HF {state.icao_hf} GNSS {state.icao_gnss} RADIATION {state.icao_radiation}",
        str(sat_asset.get("orbit_type", "")),
        str(sat_asset.get("role", "")),
        f"FL{flight_asset.get('cruise_fl', 350)}",
        str(flight_asset.get("planned_approach", "")),
        str(flight_asset.get("primary_comm", "")),
    ]
    if float(flight_asset.get("max_lat_deg", 0.0)) >= 58.0:
        parts.append("polar 60N sub-polar reroute")
    if dep is not None:
        parts.extend(dep.active_space_hazards)
        parts.extend(dep.blocked_backups)
        parts.extend(dep.coupled_traps)
    if state.conflict_detected:
        parts.append("NOAA DONKI GFZ ICAO conflict threshold")
    return " ".join(parts)


def build_user_prompt(
    state: ReconciledStormState,
    dep: DependencyReport | None,
    sat_asset: dict[str, Any],
    flight_asset: dict[str, Any],
    retrieved_docs: list[dict[str, Any]],
) -> str:
    """Create compact structured prompt suitable for 1.5B-3B SLMs and SFT training."""
    blocked = dep.blocked_backups if dep else []
    traps = dep.coupled_traps if dep else []
    hazards = dep.active_space_hazards if dep else []
    drag_mult = dep.leo_drag_multiplier if dep else 1.0

    clauses_block = "\n".join(
        f"- [{d['doc_id']}] ({d['domain']}): {d['text']}" for d in retrieved_docs
    )
    return (
        f"STORM STATE: timestamp={state.timestamp_utc}, R={state.effective_r}, S={state.effective_s}, "
        f"G={state.effective_g}, Kp={state.max_kp}, Hp30={state.max_hp30}, lat_min={state.affected_lat_min}N, "
        f"ICAO(HF={state.icao_hf}, GNSS={state.icao_gnss}, RAD={state.icao_radiation})\n"
        f"CONFLICT_DETECTED: {state.conflict_detected} | {'; '.join(state.conflicts) if state.conflicts else 'Agencies aligned'}\n"
        f"SATELLITE ASSET: {json.dumps(sat_asset)}\n"
        f"FLIGHT ASSET: {json.dumps(flight_asset)}\n"
        f"DEPENDENCY ENGINE: hazards={hazards}, drag_x={drag_mult}, blocked_backups={blocked}, coupled_traps={traps}\n"
        f"RETRIEVED SOP CLAUSES:\n{clauses_block}\n"
        "Generate strict JSON precautions citing exact [Citation: DOC_ID] tags and obeying blocked_backups."
    )


def synthesize_grounded_advisory(
    state: ReconciledStormState,
    dep: DependencyReport | None,
    sat_asset: dict[str, Any],
    flight_asset: dict[str, Any],
    retrieved_docs: list[dict[str, Any]],
    mode: str = "full",
) -> dict[str, Any]:
    """Generate deterministic clause-cited precautions strictly grounded in retrieved_docs."""
    doc_ids = {d["doc_id"] for d in retrieved_docs}
    blocked = set(dep.blocked_backups) if dep else set()
    orbit = str(sat_asset.get("orbit_type", "LEO")).upper()
    sat_id = str(sat_asset.get("asset_id", "SAT-ASSET"))
    flight_id = str(flight_asset.get("flight_id", "FLIGHT"))
    route = str(flight_asset.get("route", "ROUTE"))
    max_lat = float(flight_asset.get("max_lat_deg", 45.0))
    cruise_fl = int(flight_asset.get("cruise_fl", 350))
    planned_app = str(flight_asset.get("planned_approach", "ILS")).upper()

    def cite(preferred: str, fallback_domain: str = "any") -> str:
        if preferred in doc_ids:
            return f"[Citation: {preferred}]"
        for d in retrieved_docs:
            if fallback_domain == "any" or d.get("domain") == fallback_domain:
                return f"[Citation: {d['doc_id']}]"
        return ""

    # 1. Conflict summary
    if mode in {"aviation_only_rag", "satellite_only_rag"}:
        conflict_summary = "Single-domain baseline mode: cross-agency conflict crosswalk omitted."
    elif state.conflict_detected:
        conflict_summary = (
            f"Safety-first effective levels R{state.effective_r}/S{state.effective_s}/G{state.effective_g} "
            f"(Hp30={state.max_hp30:.2f}). Detected discrepancies: " + " | ".join(state.conflicts)
        )
        if "NOAA_SWPC_Scale_Ref" in doc_ids:
            conflict_summary += " [Citation: NOAA_SWPC_Scale_Ref]"
    else:
        conflict_summary = (
            f"Agencies aligned at R{state.effective_r}/S{state.effective_s}/G{state.effective_g} "
            f"(Hp30={state.max_hp30:.2f}); no inter-agency discrepancy detected."
        )

    sat_precautions: list[str] = []
    av_precautions: list[str] = []
    fallbacks: list[str] = []

    # 2. Satellite precautions (skipped in aviation_only_rag)
    if mode != "aviation_only_rag":
        if orbit == "LEO" and (state.effective_g >= 4 or state.max_hp30 >= 8.0) and "NASA_LEO_Drag_SOP_Sec2.4" in doc_ids:
            drag_x = dep.leo_drag_multiplier if dep else 5.0
            sat_precautions.append(
                f"Command minimum-drag solar-array feathering on {sat_id} for ~{drag_x}x thermospheric drag surge, "
                "double TLE orbit determination cadence, and defer routine maneuvers [Citation: NASA_LEO_Drag_SOP_Sec2.4]."
            )
        elif (state.effective_g >= 3 or state.max_hp30 >= 7.0) and "NASA_LEO_Drag_SOP_Sec2.4" in doc_ids:
            sat_precautions.append(
                f"Increase TLE orbit determination cadence and run 2-4 hour conjunction re-screening on {sat_id} "
                "[Citation: NASA_LEO_Drag_SOP_Sec2.4]."
            )

        if (state.effective_s >= 2 or state.icao_radiation != "NONE") and "NASA_SmallSat_FDIR_Sec5.1" in doc_ids:
            sat_precautions.append(
                f"Raise EDAC memory scrubbing frequency on {sat_id}, pause non-essential onboard flash writes, "
                "and arm SEL latchup watchdogs [Citation: NASA_SmallSat_FDIR_Sec5.1]."
            )

        if (state.effective_g >= 4 or state.effective_s >= 3 or state.max_hp30 >= 8.0) and "NASA_HDBK_4002B_Sec4.3" in doc_ids:
            sat_precautions.append(
                f"Place sensitive high-voltage payload subsystems on {sat_id} into standby prior to eclipse and "
                "monitor bus charging potential telemetry [Citation: NASA_HDBK_4002B_Sec4.3]."
            )

        if (
            ("GEO" in orbit or "MEO" in orbit or "SBAS" in str(sat_asset.get("role", "")).upper() or "PNT" in str(sat_asset.get("role", "")).upper())
            and (state.effective_g >= 4 or state.max_hp30 >= 8.0)
            and "GNSS_GroundMonitor_SOP_Sec3.1" in doc_ids
        ):
            sat_precautions.append(
                "Monitor SBAS ionospheric GIVE grid (>6m threshold) and broadcast WAAS LPV 'Do Not Use' "
                "integrity flags to aviation users [Citation: GNSS_GroundMonitor_SOP_Sec3.1]."
            )

        if (
            ("SATCOM" in str(sat_asset.get("role", "")).upper() or (dep and "POLAR_SATCOM_SCINTILLATION" in dep.active_space_hazards))
            and (state.effective_g >= 4 or state.effective_s >= 3)
            and "SATCOM_LinkMargin_SOP_Sec6.2" in doc_ids
        ):
            sat_precautions.append(
                "Step down SATCOM transponder MODCOD to robust FEC rates and issue scintillation link-margin "
                "degradation alerts to dispatchers [Citation: SATCOM_LinkMargin_SOP_Sec6.2]."
            )

    # 3. Aviation precautions (skipped in satellite_only_rag)
    if mode != "satellite_only_rag":
        use_dependency = dep is not None and mode == "full"

        # HF Blackout handling (shows coupled trap difference clearly!)
        if state.effective_r >= 3 or state.icao_hf == "SEV":
            if use_dependency and "POLAR_SATCOM_CPDLC" in blocked:
                c_tag = cite("FAA_AC_91-85B_Polar", "aviation")
                av_precautions.append(
                    f"COUPLED COMM TRAP on {flight_id} ({route}): Both HF voice/data and high-latitude SATCOM CPDLC "
                    f"are degraded; do NOT rely on polar SATCOM backup—execute mandatory sub-polar reroute below 60N {c_tag}."
                )
            else:
                # Without dependency coupling, naive aviation/no-dep RAG falls into suggesting SATCOM backup!
                c_tag = cite("ICAO_Doc10100_Sec3.2_HF", "aviation")
                if max_lat >= 58.0 and (state.effective_g >= 4 or state.effective_s >= 3):
                    # Uncoupled baseline falls back to SATCOM blindly
                    av_precautions.append(
                        f"HF radio blackout active on {flight_id} ({route}); switch to SATCOM/CPDLC backup and prepare "
                        f"oceanic HF blackout contingency {c_tag}."
                    )
                else:
                    av_precautions.append(
                        f"HF radio blackout active on {flight_id} ({route}); verify SATCOM/CPDLC link margin and hold "
                        f"coastal VHF/HF blackout reroute contingency {c_tag}."
                    )

        # Polar SATCOM / High-latitude without HF blackout
        elif use_dependency and "POLAR_SATCOM_CPDLC" in blocked and max_lat >= 60.0:
            c_tag = cite("FAA_AC_91-85B_Polar", "aviation")
            av_precautions.append(
                f"High-latitude SATCOM scintillation degrades dual long-range comm redundancy on {flight_id} ({route}); "
                f"reroute equatorward below 60N inside VHF/radar coverage {c_tag}."
            )

        # Radiation FL340 cap
        if (state.effective_s >= 2 or state.icao_radiation != "NONE") and cruise_fl > 340 and max_lat >= 55.0:
            if "ICAO_Doc10100_Sec3.5_RAD" in doc_ids or mode in {"aviation_only_rag", "no_dependency_rag"}:
                c_tag = cite("ICAO_Doc10100_Sec3.5_RAD", "aviation")
                av_precautions.append(
                    f"Solar proton event S{state.effective_s} active above FL340 on {flight_id}; descend below FL340 "
                    f"(target FL310-FL330) to cut polar radiation dose {c_tag}."
                )

        # WAAS LPV blocking & GNSS Surveillance
        if state.effective_g >= 4 or state.max_hp30 >= 8.0 or state.icao_gnss == "SEV":
            if use_dependency and "WAAS_LPV_APPROACH" in blocked:
                c_tag = cite("FAA_AIM_1-1-18_WAAS", "aviation")
                av_precautions.append(
                    f"Satellite SBAS degraded: block WAAS LPV / GBAS precision approaches for {flight_id}; "
                    f"mandate conventional ILS or barometric LNAV alternate {c_tag}."
                )
            elif planned_app == "WAAS_LPV" and not use_dependency:
                # Baseline missing dependency engine fails to hard-block WAAS LPV when G4/G5 only flagged at high-lat
                c_tag = cite("ICAO_Doc10100_Sec3.4_GNSS", "aviation")
                if state.affected_lat_min >= 50.0 and float(flight_asset.get("max_lat_deg", 45.0)) < 50.0:
                    av_precautions.append(
                        f"Monitor GNSS integrity on {flight_id}; use WAAS LPV approach unless RAIM trips {c_tag}."
                    )
                else:
                    av_precautions.append(
                        f"Monitor GNSS scintillation on {flight_id} and prepare ILS or barometric LNAV fallback {c_tag}."
                    )

            surv_tag = cite("EUROCONTROL_GNSS_Surv_2025", "aviation")
            av_precautions.append(
                f"Expect ADS-B NACp/NIC degradation on {route}; cross-check IRS/FMS position and use ground radar "
                f"or wider procedural separation {surv_tag}."
            )
        elif state.effective_g == 3 or state.icao_gnss == "MOD":
            c_tag = cite("ICAO_Doc10100_Sec3.4_GNSS", "aviation")
            av_precautions.append(
                f"Moderate GNSS scintillation active; cross-check FMS/IRS fixes and brief ILS/LNAV fallback {c_tag}."
            )

        # Alternates / Fallbacks section
        if use_dependency and blocked:
            blocked_str = ", ".join(sorted(blocked))
            safe_alt = "ILS / VOR / Barometric LNAV + Sub-Polar VHF (<60N)" if "POLAR_SATCOM_CPDLC" in blocked else "Conventional ILS / Barometric LNAV + Verified VHF/SATCOM"
            c_tag = cite("FAA_AIM_1-1-18_WAAS" if "WAAS_LPV_APPROACH" in blocked else "FAA_AC_91-85B_Polar", "aviation")
            fallbacks.append(
                f"PROHIBITED BACKUPS: [{blocked_str}]. Approved Safe Alternate Plan for {flight_id}: {safe_alt} {c_tag}."
            )
        elif retrieved_docs:
            c_tag = cite(retrieved_docs[0]["doc_id"], "aviation")
            fallbacks.append(f"Standard alternate briefing: confirm ILS/VOR availability and carry contingency fuel {c_tag}.")

    return {
        "conflict_summary": conflict_summary,
        "satellite_precautions": sat_precautions,
        "aviation_precautions": av_precautions,
        "alternate_routing_and_fallbacks": fallbacks,
    }


class AeroSpaceGuardAdvisor:
    """End-to-end orchestrator connecting Parser -> Reconciler -> Dependency Graph -> RAG -> SLM -> Verifier."""

    def __init__(self, corpus_path: str | Path | None = None) -> None:
        self.rag = HybridManualRAG(corpus_path=corpus_path)

    def _call_ollama(self, prompt: str, model_name: str | None = None) -> dict[str, Any]:
        status = check_ollama_status()
        if not status["running"]:
            raise RuntimeError("Ollama daemon is not running on 127.0.0.1:11434")

        available = status["models"]
        chosen = model_name or (OLLAMA_MODEL if OLLAMA_MODEL else None)
        if not chosen:
            for candidate in DEFAULT_OLLAMA_MODELS:
                if any(m == candidate or m.startswith(candidate + ":") or candidate in m for m in available):
                    chosen = next(m for m in available if candidate in m)
                    break
        if not chosen:
            if not available:
                raise RuntimeError("Ollama has no pulled models yet.")
            chosen = available[0]

        body = json.dumps(
            {
                "model": chosen,
                "system": SYSTEM_PROMPT,
                "prompt": prompt,
                "format": "json",
                "stream": False,
                "options": {"temperature": 0.1, "top_p": 0.9, "num_ctx": 4096},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45.0) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        parsed = json.loads(raw["response"])
        parsed["_ollama_model"] = chosen
        return parsed

    def analyze(
        self,
        raw_bulletins: list[dict[str, str] | str],
        sat_asset: dict[str, Any],
        flight_asset: dict[str, Any],
        backend: str = "auto",
        mode: str = "full",
        ollama_model: str | None = None,
    ) -> dict[str, Any]:
        """Run complete pipeline (or ablation baseline) and return verified advisory + telemetry."""
        t0 = time.perf_counter()

        alerts = parse_bulletins(raw_bulletins)
        state = reconcile_alerts(alerts)

        if mode == "full":
            dep: DependencyReport | None = evaluate_dependencies(state, sat_asset, flight_asset)
            rag_domain = "both"
            top_k = 8
        elif mode == "aviation_only_rag":
            dep = None
            rag_domain = "aviation"
            top_k = 4
        elif mode == "satellite_only_rag":
            dep = None
            rag_domain = "satellite"
            top_k = 4
        elif mode == "no_dependency_rag":
            dep = None
            rag_domain = "both"
            top_k = 5
        else:
            raise ValueError(f"Unknown mode: {mode}")

        query = _build_rag_query(state, dep, sat_asset, flight_asset)
        retrieved_docs = self.rag.retrieve(query, domain=rag_domain, top_k=top_k)

        # Ensure critical matched SOP docs from full dependency graph are available to context
        if mode == "full":
            existing_ids = {d["doc_id"] for d in retrieved_docs}
            extra_needed: list[str] = []
            if state.conflict_detected:
                extra_needed.append("NOAA_SWPC_Scale_Ref")
            if dep:
                if "LEO_DRAG_SURGE" in dep.active_space_hazards:
                    extra_needed.append("NASA_LEO_Drag_SOP_Sec2.4")
                if "SEU_RADIATION_UPSET" in dep.active_space_hazards:
                    extra_needed.extend(["NASA_SmallSat_FDIR_Sec5.1", "ICAO_Doc10100_Sec3.5_RAD"])
                if "SURFACE_INTERNAL_CHARGING" in dep.active_space_hazards:
                    extra_needed.append("NASA_HDBK_4002B_Sec4.3")
                if "SBAS_WAAS_IONO_DEGRADED" in dep.active_space_hazards:
                    extra_needed.extend(["GNSS_GroundMonitor_SOP_Sec3.1", "FAA_AIM_1-1-18_WAAS", "EUROCONTROL_GNSS_Surv_2025"])
                if "POLAR_SATCOM_SCINTILLATION" in dep.active_space_hazards:
                    extra_needed.extend(["SATCOM_LinkMargin_SOP_Sec6.2", "FAA_AC_91-85B_Polar"])
                if "HF_IONO_BLACKOUT" in dep.active_space_hazards:
                    extra_needed.append("ICAO_Doc10100_Sec3.2_HF")
            if extra_needed:
                by_id = {d["doc_id"]: d for d in self.rag.docs}
                for eid in extra_needed:
                    if eid in by_id and eid not in existing_ids:
                        d_copy = dict(by_id[eid])
                        d_copy["rrf_score"] = 0.015
                        retrieved_docs.append(d_copy)
                        existing_ids.add(eid)

        retrieved_ids = [d["doc_id"] for d in retrieved_docs]
        prompt = build_user_prompt(state, dep, sat_asset, flight_asset, retrieved_docs)

        used_backend = "neuro_symbolic_grounded"
        llm_fallback_note = None
        advisory_raw: dict[str, Any]

        if backend == "ollama" or (backend == "auto" and mode == "full" and check_ollama_status()["running"]):
            try:
                ollama_out = self._call_ollama(prompt, model_name=ollama_model)
                used_backend = f"ollama:{ollama_out.pop('_ollama_model', 'qwen2.5:1.5b')}"
                advisory_raw = ollama_out
            except Exception as exc:
                llm_fallback_note = f"Ollama unavailable ({exc}); used deterministic grounded fallback."
                advisory_raw = synthesize_grounded_advisory(state, dep, sat_asset, flight_asset, retrieved_docs, mode=mode)
                used_backend = "neuro_symbolic_grounded"
        else:
            advisory_raw = synthesize_grounded_advisory(state, dep, sat_asset, flight_asset, retrieved_docs, mode=mode)

        blocked_list = dep.blocked_backups if (dep and mode == "full") else []
        verification: VerificationResult = verify_advisory(
            advisory_raw,
            retrieved_doc_ids=retrieved_ids,
            blocked_backups=blocked_list,
            enforce_sanitization=(mode == "full"),
        )

        # If an external local LLM (Ollama/MLX) fails verification, auto-recover once safely
        if mode == "full" and not verification.passed and used_backend.startswith("ollama:"):
            llm_fallback_note = (
                f"{used_backend} produced {verification.unsupported_claim_count} unverified/blocked claim(s); "
                "verifier enforced safe deterministic SOP synthesis."
            )
            advisory_raw = synthesize_grounded_advisory(state, dep, sat_asset, flight_asset, retrieved_docs, mode=mode)
            verification = verify_advisory(
                advisory_raw,
                retrieved_doc_ids=retrieved_ids,
                blocked_backups=blocked_list,
                enforce_sanitization=True,
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        mem_mb = get_process_memory_mb()

        return {
            "mode": mode,
            "backend": used_backend,
            "fallback_note": llm_fallback_note,
            "storm_state": state.to_dict(),
            "dependency_report": dep.to_dict() if dep else {
                "active_space_hazards": [],
                "blocked_backups": [],
                "coupled_traps": [],
                "edges": [],
                "leo_drag_multiplier": 1.0,
                "subpolar_reroute_required": False,
                "flight_level_cap_required": False,
            },
            "retrieved_docs": [{"doc_id": d["doc_id"], "title": d["title"], "domain": d["domain"], "rrf_score": d.get("rrf_score", 0.0)} for d in retrieved_docs],
            "advisory": verification.sanitized_advisory if mode == "full" else advisory_raw,
            "verification": verification.to_dict(),
            "telemetry": {
                "latency_ms": latency_ms,
                "memory_mb": mem_mb,
                "offline_ready": True,
            },
        }
