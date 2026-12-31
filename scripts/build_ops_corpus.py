"""
Build a small reproducible multi-document operational corpus in sample_data/ops_docs/.

Creates four distinct technical files (including a real PDF with bordered tables)
so retrieval evaluation tests real PDF table extraction, exact alarm/error codes,
and cross-document disambiguation rather than a single handbook text file.
"""

from pathlib import Path
import pymupdf as fitz


OUT_DIR = Path("sample_data/ops_docs")


VACUUM_RUNBOOK_MD = """# Vacuum Controls Operator Runbook

## Pump Interlock Startup
Before opening sector valve VVS-14, confirm roughing pressure is below 1.0e-3 mbar for 5 consecutive minutes. If turbopump speed stays under 42,000 rpm after 120 seconds, abort startup and inspect controller rack RACK-VAC-03.

## Gauge Calibration Drift
Penning gauge PG-204 requires recalibration whenever readings diverge from the reference Pirani gauge by more than 15 percent at 1.0e-4 mbar. Log calibration offsets in the shift logbook before returning the channel to active interlock protection.

## Emergency Venting Procedure
Never vent a warm cryopump above 80 K. Isolate sector valves first, confirm interlock state INTERLOCK_SAFE_01, and notify the shift leader on extension 77400 before opening dry nitrogen purge line N2-LINE-B.
"""

DEPLOYMENT_SECURITY_MD = """# Control Software Deployment and Security Guide

## Release Gate Requirements
Every backend service deployment requires a green CI pipeline, a signed container image digest, and rollback scripts verified on the staging cluster. Direct pushes to the main branch are blocked by branch protection rules.

## Role-Based Access and Secrets
Operator dashboards use read-only role `ops_viewer` by default. Write actions against interlock setpoints require `controls_engineer` membership plus hardware token MFA. API tokens expire every 30 days and must never be stored inside container images or Git commits.

## Database Backup and Recovery
PostgreSQL metadata snapshots run every 6 hours with 30-day retention in encrypted object storage. Recovery drills run quarterly with a target Recovery Time Objective (RTO) of 20 minutes and Recovery Point Objective (RPO) of 15 minutes.
"""

MONITORING_SLO_MD = """# Telemetry Monitoring and Alerting Standards

## Latency and Availability Targets
Core query APIs maintain 99.9 percent monthly availability with p95 response latency under 400 ms and p99 under 900 ms. Prometheus scrapes `/metrics/prometheus` every 15 seconds across all healthy replicas.

## Time-Series Retention and Dashboards
High-resolution 15-second telemetry is kept for 14 days in local Prometheus TSDB and downsampled to 5-minute rollups for 12 months in long-term storage. Grafana dashboards are provisioned from version-controlled JSON under `monitoring/grafana/dashboards/`.

## Escalation and Incident Triage
Page the on-call engineer if 5xx error rate exceeds 2 percent over 5 minutes or if ingestion lag crosses 60 seconds. Post-incident reviews must be written within 48 hours and link directly to the Grafana panel snapshot.
"""


def build_alarm_pdf(pdf_path: Path) -> None:
    """Create a 2-page PDF with real bordered tables of alarm codes and thresholds."""
    doc = fitz.open()

    # Page 1: Alarm code table
    p1 = doc.new_page()
    p1.insert_text((50, 45), "Control System Alarm Reference Manual", fontsize=14)
    p1.insert_text((50, 68), "Section 1: Vacuum and Interlock Alarm Codes", fontsize=11)

    rows_p1 = [
        ["Alarm Code", "Subsystem", "Threshold", "Operator Action"],
        ["ALM_VAC_104", "Sector Valve", "> 5.0e-5 mbar", "Close VVS-14 and check seal"],
        ["ALM_VAC_209", "Turbopump", "< 42000 rpm", "Abort ramp and inspect RACK-VAC-03"],
        ["ALM_CRYO_312", "Cryopump", "> 80 K warm", "Block vent and hold N2-LINE-B"],
        ["ALM_PLC_408", "PLC Heartbeat", "> 1500 ms gap", "Failover to standby PLC-B"],
    ]
    _draw_table(p1, rows_p1, top=85, col_xs=[50, 155, 255, 365, 560], row_h=28)

    # Page 2: Service port & maintenance windows table
    p2 = doc.new_page()
    p2.insert_text((50, 45), "Section 2: Core Service Ports and Maintenance Windows", fontsize=11)
    rows_p2 = [
        ["Service", "Port", "Protocol", "Maintenance Window"],
        ["RAG API", "8000", "HTTP/REST", "Tue 06:00-07:00 CET"],
        ["Qdrant Vector DB", "6333", "HTTP/gRPC", "Tue 06:00-07:00 CET"],
        ["Prometheus", "9090", "HTTP scrape", "Sun 04:00-04:30 CET"],
        ["Grafana UI", "3000", "HTTPS", "Sun 04:00-04:30 CET"],
    ]
    _draw_table(p2, rows_p2, top=75, col_xs=[50, 175, 245, 355, 555], row_h=28)

    doc.save(str(pdf_path))
    doc.close()


def _draw_table(page, rows: list[list[str]], top: int, col_xs: list[int], row_h: int) -> None:
    bottom = top + row_h * len(rows)
    shape = page.new_shape()
    for x in col_xs:
        shape.draw_line((x, top), (x, bottom))
    for r in range(len(rows) + 1):
        y = top + r * row_h
        shape.draw_line((col_xs[0], y), (col_xs[-1], y))
    shape.finish(color=(0, 0, 0), width=0.8)
    shape.commit()

    for r_idx, row in enumerate(rows):
        y_text = top + r_idx * row_h + 18
        for c_idx, cell in enumerate(row):
            page.insert_text((col_xs[c_idx] + 5, y_text), cell, fontsize=8.5)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "vacuum_controls_runbook.md").write_text(VACUUM_RUNBOOK_MD.strip() + "\n", encoding="utf-8")
    (OUT_DIR / "deployment_security_policy.md").write_text(DEPLOYMENT_SECURITY_MD.strip() + "\n", encoding="utf-8")
    (OUT_DIR / "monitoring_slo_guide.md").write_text(MONITORING_SLO_MD.strip() + "\n", encoding="utf-8")
    build_alarm_pdf(OUT_DIR / "alarm_codes_table.pdf")
    print(f"Built 4 operational documents in {OUT_DIR}")


if __name__ == "__main__":
    main()
