"""Multi-agency space-weather bulletin parser for NOAA SWPC, NASA DONKI, GFZ Hp30, and ICAO SWX."""

from dataclasses import asdict, dataclass, field
import re
from typing import Any


@dataclass
class NormalizedAlert:
    """Unified schema normalizing NOAA SWPC, NASA DONKI, GFZ Hp30, and ICAO SWX alerts."""

    source: str
    timestamp_utc: str
    r_scale: int = 0
    s_scale: int = 0
    g_scale: int = 0
    kp_index: float = 0.0
    hp30_index: float = 0.0
    icao_hazards: dict[str, str] = field(
        default_factory=lambda: {"HF_COM": "NONE", "GNSS": "NONE", "RADIATION": "NONE"}
    )
    lat_min: float = 60.0
    lat_max: float = 90.0
    fl_min: int = 0
    raw_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def hp30_to_g_scale(val: float) -> int:
    """Map GFZ 30-minute Hp30 / Kp geomagnetic index to NOAA G1-G5 equivalent."""
    if val >= 8.8:
        return 5
    if val >= 7.8:
        return 4
    if val >= 6.8:
        return 3
    if val >= 5.8:
        return 2
    if val >= 4.8:
        return 1
    return 0


def _flare_class_to_r_scale(text: str) -> int:
    m = re.search(r"\bX(\d+(?:\.\d+)?)\b", text, re.IGNORECASE)
    if m:
        mag = float(m.group(1))
        if mag >= 20.0:
            return 5
        if mag >= 10.0:
            return 4
        return 3
    m = re.search(r"\bM(\d+(?:\.\d+)?)\b", text, re.IGNORECASE)
    if m:
        mag = float(m.group(1))
        return 2 if mag >= 5.0 else 1
    return 0


def _extract_lat_bounds(text: str, g_scale: int) -> tuple[float, float]:
    upper = text.upper()
    if "EQN" in upper or "EQS" in upper:
        return 0.0, 90.0
    if "MNH" in upper or "30N" in upper:
        return 30.0, 90.0
    m = re.search(r"(?:BELOW|DOWN\s+TO|AT)\s+(\d{2})[°]?N", upper)
    if m:
        return float(m.group(1)), 90.0
    if "HNH" in upper or "60N" in upper:
        return 60.0, 90.0
    if g_scale >= 5:
        return 35.0, 90.0
    if g_scale == 4:
        return 42.0, 90.0
    return 60.0, 90.0


def parse_single_bulletin(raw: dict[str, str] | str, default_ts: str = "") -> NormalizedAlert:
    """Parse one raw agency bulletin dict or text string into a NormalizedAlert."""
    if isinstance(raw, str):
        source = "UNKNOWN"
        ts = default_ts
        text = raw
    else:
        source = str(raw.get("source", "UNKNOWN")).upper().strip()
        ts = str(raw.get("timestamp_utc", default_ts)).strip()
        text = str(raw.get("text", "")).strip()

    upper = text.upper()
    # Strip forward-looking watch or decay-from phrases before extracting active R/S/G scales
    cleaned_for_scales = re.sub(r"\b(?:UPGRADED\s+TO\s+|DECAYING\s+FROM\s+)?G[1-5]\s+WATCH\b", "", upper)
    cleaned_for_scales = re.sub(r"\bDECAYING\s+FROM\s+G[1-5]\b", "", cleaned_for_scales)

    r_matches = [int(x) for x in re.findall(r"\bR([1-5])\b", cleaned_for_scales)]
    s_matches = [int(x) for x in re.findall(r"\bS([1-5])\b", cleaned_for_scales)]
    g_matches = [int(x) for x in re.findall(r"\bG([1-5])\b", cleaned_for_scales)]

    kp_vals = [float(x) for x in re.findall(r"\bKP\s*(?:INDEX\s*(?:OF\s*)?|=)\s*(\d+(?:\.\d+)?)", upper)]
    hp_vals = [float(x) for x in re.findall(r"\bHP30\s*(?:=|\s)\s*(\d+(?:\.\d+)?)", upper)]

    kp_index = max(kp_vals) if kp_vals else 0.0
    hp30_index = max(hp_vals) if hp_vals else 0.0

    r_scale = max(r_matches) if r_matches else 0
    if r_scale == 0:
        r_scale = _flare_class_to_r_scale(text)

    s_scale = max(s_matches) if s_matches else 0
    g_scale = max(g_matches) if g_matches else 0
    if kp_index > 0:
        g_scale = max(g_scale, hp30_to_g_scale(kp_index))
    if hp30_index > 0:
        g_scale = max(g_scale, hp30_to_g_scale(hp30_index))

    icao_hazards = {"HF_COM": "NONE", "GNSS": "NONE", "RADIATION": "NONE"}
    if "ICAO" in source or "SWX" in upper:
        if re.search(r"HF\s*COM\s+SEV", upper):
            icao_hazards["HF_COM"] = "SEV"
        elif re.search(r"HF\s*COM\s+MOD", upper):
            icao_hazards["HF_COM"] = "MOD"

        if re.search(r"GNSS\s+SEV|SEVERE\s+GNSS", upper):
            icao_hazards["GNSS"] = "SEV"
        elif re.search(r"GNSS\s+MOD|MODERATE\s+GNSS", upper):
            icao_hazards["GNSS"] = "MOD"

        if re.search(r"RADIATION\s+SEV", upper):
            icao_hazards["RADIATION"] = "SEV"
        elif re.search(r"RADIATION\s+MOD", upper):
            icao_hazards["RADIATION"] = "MOD"

    fl_match = re.search(r"FL(\d{3})", upper)
    fl_min = int(fl_match.group(1)) if fl_match else (340 if icao_hazards["RADIATION"] != "NONE" else 0)
    lat_min, lat_max = _extract_lat_bounds(text, g_scale)

    return NormalizedAlert(
        source=source,
        timestamp_utc=ts,
        r_scale=r_scale,
        s_scale=s_scale,
        g_scale=g_scale,
        kp_index=kp_index,
        hp30_index=hp30_index,
        icao_hazards=icao_hazards,
        lat_min=lat_min,
        lat_max=lat_max,
        fl_min=fl_min,
        raw_text=text,
    )


def parse_bulletins(raw_bulletins: list[dict[str, str] | str], default_ts: str = "") -> list[NormalizedAlert]:
    """Parse a window of multi-agency raw bulletins into NormalizedAlert objects."""
    return [parse_single_bulletin(item, default_ts=default_ts) for item in raw_bulletins]
