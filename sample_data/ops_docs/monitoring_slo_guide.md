# Telemetry Monitoring and Alerting Standards

## Latency and Availability Targets
Core query APIs maintain 99.9 percent monthly availability with p95 response latency under 400 ms and p99 under 900 ms. Prometheus scrapes `/metrics/prometheus` every 15 seconds across all healthy replicas.

## Time-Series Retention and Dashboards
High-resolution 15-second telemetry is kept for 14 days in local Prometheus TSDB and downsampled to 5-minute rollups for 12 months in long-term storage. Grafana dashboards are provisioned from version-controlled JSON under `monitoring/grafana/dashboards/`.

## Escalation and Incident Triage
Page the on-call engineer if 5xx error rate exceeds 2 percent over 5 minutes or if ingestion lag crosses 60 seconds. Post-incident reviews must be written within 48 hours and link directly to the Grafana panel snapshot.
