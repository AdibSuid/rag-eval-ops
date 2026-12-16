---
title: Database Operations Guide
owner: data-platform-team
last_reviewed: 2026-07-11
---

# Database Operations Guide

Kestrel's transactional data lives in PostgreSQL 16 clusters. Each cluster has one primary and two
streaming replicas spread across availability zones, managed by Patroni.

## Connection Pooling

Applications never connect to PostgreSQL directly; they connect through PgBouncer in transaction
pooling mode. The standard PgBouncer configuration uses `max_client_conn = 1000` and
`default_pool_size = 40` per database and user pair. Raising pool sizes requires a review by the
data platform team, because every server connection consumes memory on the primary.

## Backups

- A full base backup runs nightly at 02:00 UTC.
- Write-ahead log (WAL) segments are archived continuously to object storage, at least every
  60 seconds.
- Daily backups are retained for 35 days; the first backup of each month is retained for 1 year.

These settings give a recovery point objective (RPO) of 5 minutes and a recovery time objective
(RTO) of 1 hour for a full cluster restore.

## Restore Drills

Restore drills run quarterly. A drill restores the latest base backup plus WAL into an isolated
environment, verifies row counts and checksums against production, and records the measured
restore time. A drill that exceeds the 1-hour RTO is treated as a SEV3 incident.

## Schema Migrations

All schema changes use the expand/contract pattern:

1. Expand: add new columns or tables in a backward-compatible way.
2. Migrate: deploy application code that writes to both old and new shapes, then backfill.
3. Contract: remove the old columns only after no deployed code reads them.

Rules for migrations:

- Migrations run with `statement_timeout = 30s` and `lock_timeout = 5s`.
- Indexes on existing large tables must be built with `CREATE INDEX CONCURRENTLY`.
- No locking migrations run during peak hours, 12:00 to 20:00 UTC.

## Replication and Failover

Replica lag above 30 seconds pages the database on-call. Patroni performs automatic failover when
the primary is unhealthy for 30 seconds. A manual failover in production requires approval from
the Incident Commander if an incident is open, or from the data platform lead otherwise.

## Capacity and Maintenance

Autovacuum settings are tuned per table for tables above 50 million rows. Disk usage above 75%
opens a ticket; above 85% it pages the database on-call.
