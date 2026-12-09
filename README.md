
# Small-Language-Model
For the Solar cases
=======
# AeroSpaceGuard-SLM (BITS Pilani M.Tech Dissertation `S1-26_CSIWZG628T`)

**Student:** Yadav Nilesh Rajit Prema (`2022WB86955`) | **Supervisor:** Dr. Bharti Garg | **Examiner:** Jitendra Kumar Singh

---

## API Keys Explained (Zero Paid Keys Needed!)

| Service / Component | API Key Needed? | Status in This Code | Where to Change (Optional) |
| :--- | :---: | :--- | :--- |
| **OpenAI / Gemini / Anthropic / HuggingFace LLM** | **NO** | Runs **100% locally offline** via Ollama (`qwen2.5:1.5b` / `qwen2.5:3b`) + deterministic grounded fallback | `.env` (`OLLAMA_HOST`, `OLLAMA_MODEL`) |
| **NOAA SWPC Alerts & Kp Feeds** | **NO** | Unauthenticated public JSON feeds | `scripts/fetch_live_feeds.py` |
| **GFZ Potsdam Hp30 & May/Oct 2024 Replay** | **NO** | Bundled locally in `data/storms/replay_2024_holdout.json` | Offline JSON files |
| **ICAO / FAA / NASA SOP Manuals** | **NO** | Bundled locally in `data/manuals/sop_corpus.json` | Offline JSON files |
| **NASA DONKI Live Alerts** | **Pre-filled (`DEMO_KEY`)** | Already configured in `.env` (`NASA_API_KEY=DEMO_KEY`) for ~30 req/hr | Edit line 3 of `.env` with a free key from `https://api.nasa.gov` for 1,000 req/hr |

---

## Quick Run on MacBook Air M2

1. Unzip `space-weather-slm-advisor-macbook-m2.zip` and open Terminal in `space-weather-slm-advisor/`.
2. Run the one-step launcher:
   ```bash
   chmod +x run_on_macbook_m2.sh
   ./run_on_macbook_m2.sh
   ```
3. Open **http://127.0.0.1:5050** in your browser.
4. *(Optional Local Neural SLM)* Install Ollama for macOS (`https://ollama.com/download/mac`) and run:
   ```bash
   ollama pull qwen2.5:1.5b
   ollama create aerospaceguard-slm -f Modelfile
   ```

