# Enterprise AIOps ML Pipeline & FastAPI Service

End-to-end machine learning pipeline and FastAPI microservice for multi-task server telemetry intelligence:
- **Current Anomaly Detection (`is_anomaly`):** Macro F1 `0.9591`
- **Incident Root-Cause Classification (`incident_type`):** Macro F1 `0.9931`
- **Incident Severity Triage (`incident_severity`):** Macro F1 `0.5501`
- **Proactive Early Warning (+30m `incident_next_30m`):** PR-AUC `0.1971`
- **Per-Server CPU Utilization Forecast (+30m):** MAE `10.56%`

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate
python3 run_aiops.py