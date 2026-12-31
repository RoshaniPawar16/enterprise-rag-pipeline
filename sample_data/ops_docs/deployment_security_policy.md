# Control Software Deployment and Security Guide

## Release Gate Requirements
Every backend service deployment requires a green CI pipeline, a signed container image digest, and rollback scripts verified on the staging cluster. Direct pushes to the main branch are blocked by branch protection rules.

## Role-Based Access and Secrets
Operator dashboards use read-only role `ops_viewer` by default. Write actions against interlock setpoints require `controls_engineer` membership plus hardware token MFA. API tokens expire every 30 days and must never be stored inside container images or Git commits.

## Database Backup and Recovery
PostgreSQL metadata snapshots run every 6 hours with 30-day retention in encrypted object storage. Recovery drills run quarterly with a target Recovery Time Objective (RTO) of 20 minutes and Recovery Point Objective (RPO) of 15 minutes.
