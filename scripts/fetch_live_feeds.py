"""Fetch live free space-weather alerts from NOAA SWPC and NASA DONKI (with offline fallback)."""

import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import NASA_API_KEY
from src.slm_advisor import AeroSpaceGuardAdvisor

NOAA_ALERTS_URL = "https://services.swpc.noaa.gov/products/alerts.json"
NOAA_KP_URL = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json"
NASA_DONKI_URL = f"https://api.nasa.gov/DONKI/notifications?type=all&api_key={NASA_API_KEY}"


def _fetch_json(url: str, timeout: float = 6.0):
    req = urllib.request.Request(url, headers={"User-Agent": "AeroSpaceGuard-SLM/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_or_load_snapshot() -> dict:
    snapshot_path = ROOT / "data" / "storms" / "sample_live_snapshot.json"
    bulletins = []
    try:
        swpc_alerts = _fetch_json(NOAA_ALERTS_URL)[:3]
        for item in swpc_alerts:
            bulletins.append(
                {
                    "source": "NOAA_SWPC",
                    "timestamp_utc": item.get("issue_datetime", ""),
                    "text": str(item.get("message", ""))[:500].replace("\n", " "),
                }
            )
        kp_rows = _fetch_json(NOAA_KP_URL)
        if len(kp_rows) > 1:
            latest_kp = kp_rows[-1]
            bulletins.append(
                {
                    "source": "GFZ_HP30",
                    "timestamp_utc": str(latest_kp[0]),
                    "text": f"Planetary Kp = {latest_kp[1]} observed from live NOAA/GFZ feed.",
                }
            )
        donki_rows = _fetch_json(NASA_DONKI_URL)[:2]
        for item in donki_rows:
            bulletins.append(
                {
                    "source": "NASA_DONKI",
                    "timestamp_utc": item.get("messageIssueTime", ""),
                    "text": f"DONKI {item.get('messageType', 'EVENT')}: {str(item.get('messageBody', ''))[:400]}",
                }
            )
        print(f"[LIVE] Fetched {len(bulletins)} bulletins from NOAA SWPC & NASA DONKI.")
        with open(snapshot_path, "r", encoding="utf-8") as f:
            base = json.load(f)
        base["raw_bulletins"] = bulletins
        base["source_mode"] = "live_internet_feed"
        return base
    except Exception as exc:
        print(f"[OFFLINE FALLBACK] Live feeds unreachable ({exc}). Loading bundled snapshot.")
        with open(snapshot_path, "r", encoding="utf-8") as f:
            return json.load(f)


def main() -> None:
    snap = fetch_or_load_snapshot()
    advisor = AeroSpaceGuardAdvisor()
    result = advisor.analyze(
        raw_bulletins=snap["raw_bulletins"],
        sat_asset=snap["satellite_asset"],
        flight_asset=snap["flight_asset"],
        backend="auto",
    )
    print(json.dumps(result["advisory"], indent=2))
    print(f"Blocked Backups: {result['dependency_report']['blocked_backups']}")
    print(f"Latency: {result['telemetry']['latency_ms']} ms | Backend: {result['backend']}")


if __name__ == "__main__":
    main()
