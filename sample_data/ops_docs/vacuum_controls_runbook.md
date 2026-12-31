# Vacuum Controls Operator Runbook

## Pump Interlock Startup
Before opening sector valve VVS-14, confirm roughing pressure is below 1.0e-3 mbar for 5 consecutive minutes. If turbopump speed stays under 42,000 rpm after 120 seconds, abort startup and inspect controller rack RACK-VAC-03.

## Gauge Calibration Drift
Penning gauge PG-204 requires recalibration whenever readings diverge from the reference Pirani gauge by more than 15 percent at 1.0e-4 mbar. Log calibration offsets in the shift logbook before returning the channel to active interlock protection.

## Emergency Venting Procedure
Never vent a warm cryopump above 80 K. Isolate sector valves first, confirm interlock state INTERLOCK_SAFE_01, and notify the shift leader on extension 77400 before opening dry nitrogen purge line N2-LINE-B.
