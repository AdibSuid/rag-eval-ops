---
title: SLO and Error Budget Policy
owner: sre-team
last_reviewed: 2026-11-02
---

# SLO and Error Budget Policy

Service level objectives (SLOs) define the reliability Kestrel promises its users. Error budgets
turn those objectives into an engineering decision tool: when a service is within budget, teams
ship features; when the budget is spent, teams prioritize reliability.

## Measurement Window

All SLOs are measured over a rolling 28-day window. Availability is the ratio of successful
requests (non-5xx, served within the timeout) to total valid requests. Latency SLOs are measured
at the load balancer.

## Service Objectives

| Service | Tier | Availability SLO | p95 latency SLO |
|---------|------|------------------|-----------------|
| checkout-api | 1 | 99.95% | 300 ms |
| search-api | 1 | 99.9% | 250 ms |
| auth-service | 1 | 99.99% | 150 ms |
| payments-worker | 1 | 99.9% | 2000 ms (job processing) |
| inventory-service | 2 | 99.5% | 400 ms |

## Error Budgets

The error budget is the allowed unreliability: 100% minus the availability SLO. Over a 28-day
window (40,320 minutes):

- 99.99% allows about 4 minutes of full downtime.
- 99.95% allows about 20 minutes of full downtime.
- 99.9% allows about 40 minutes of full downtime.
- 99.5% allows about 202 minutes of full downtime.

## Burn Rate Alerting

Alerts fire on error budget burn rate, not on raw error counts:

- Fast burn: 14.4x burn rate over 1 hour pages the on-call engineer.
- Slow burn: 6x burn rate over 6 hours pages the on-call engineer.
- Gradual burn: 1x burn rate over 3 days opens a ticket for the owning team.

A 14.4x burn rate sustained for one hour consumes about 2% of a 28-day budget. Fast-burn alerts
page immediately; responders must not wait for a longer window to confirm.

## Error Budget Policy

When a service exhausts its 28-day error budget:

1. Feature deploys for that service are frozen. Only reliability fixes and security patches ship.
2. The freeze lasts until the remaining budget recovers above 10%.
3. The owning team dedicates at least one engineer to reliability work until the freeze lifts.
4. A postmortem is required if a single incident consumed more than 20% of the budget.

Exceptions to the freeze require written approval from the VP of Engineering.

## Reviews

SLO attainment and budget consumption are reviewed monthly in the reliability review. SLO targets
themselves are revisited every two quarters with product owners.
