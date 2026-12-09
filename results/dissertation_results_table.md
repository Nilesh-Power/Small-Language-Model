# May & October 2024 Solar Storm Replay Evaluation (20 Scenarios)

| Configuration | Sat F1 | Aviation F1 | Overall F1 | Conflict Acc (%) | Coupled-Trap Avoidance (%) | Unsupported Claims (%) | Avg Latency (ms) | RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: Single-Domain Aviation RAG | 0.000 | 0.542 | 0.375 | 45.0% | 20.0% | 6.15% | 0.17 | 27.81 |
| Baseline 2: Single-Domain Satellite RAG | 0.753 | 0.000 | 0.530 | 45.0% | 10.0% | 2.38% | 0.19 | 27.85 |
| Baseline 3: Combined RAG (No Dependency Check) | 0.242 | 0.542 | 0.465 | 100.0% | 20.0% | 5.41% | 0.15 | 27.88 |
| Proposed: AeroSpaceGuard-SLM (Full System) | 0.574 | 0.731 | 0.652 | 100.0% | 100.0% | 0.0% | 0.24 | 27.92 |
