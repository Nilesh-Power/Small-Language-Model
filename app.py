"""Offline Flask Control-Room Web Dashboard for AeroSpaceGuard-SLM."""

import csv
import json
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from scripts.fetch_live_feeds import fetch_or_load_snapshot
from src.config import PORT, get_api_key_status
from src.slm_advisor import AeroSpaceGuardAdvisor, check_ollama_status

ROOT = Path(__file__).resolve().parent
app = Flask(__name__, template_folder=str(ROOT / "templates"))
advisor = AeroSpaceGuardAdvisor()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/scenarios")
def get_scenarios():
    holdout_path = ROOT / "data" / "storms" / "replay_2024_holdout.json"
    with open(holdout_path, "r", encoding="utf-8") as f:
        return jsonify(json.load(f))


@app.route("/api/live_snapshot")
def live_snapshot():
    snap = fetch_or_load_snapshot()
    snap["api_key_status"] = get_api_key_status()
    return jsonify(snap)


@app.route("/api/analyze", methods=["POST"])
def analyze():
    payload = request.get_json(force=True) or {}
    raw_bulletins = payload.get("raw_bulletins", [])
    sat_asset = payload.get("satellite_asset", {"asset_id": "SAT-LEO-550", "orbit_type": "LEO", "altitude_km": 550})
    flight_asset = payload.get("flight_asset", {"flight_id": "FL101", "route": "JFK-ICN", "max_lat_deg": 78.0, "cruise_fl": 380, "planned_approach": "ILS"})
    mode = payload.get("mode", "full")
    backend = payload.get("backend", "auto")

    result = advisor.analyze(
        raw_bulletins=raw_bulletins,
        sat_asset=sat_asset,
        flight_asset=flight_asset,
        backend=backend,
        mode=mode,
    )
    return jsonify(result)


@app.route("/api/benchmark")
def benchmark():
    csv_path = ROOT / "results" / "benchmark_summary.csv"
    rows = []
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    return jsonify({"ollama": check_ollama_status(), "api_key_status": get_api_key_status(), "benchmark": rows})


if __name__ == "__main__":
    print(f"Starting AeroSpaceGuard-SLM Offline Dashboard at http://127.0.0.1:{PORT}")
    app.run(host="127.0.0.1", port=PORT, debug=False)
