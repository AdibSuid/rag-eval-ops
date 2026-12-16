---
title: Deployment and Rollback Policy
owner: platform-team
last_reviewed: 2026-09-15
---

# Deployment and Rollback Policy

All production changes to Kestrel services ship through the `deployctl` pipeline. Manual changes
to production infrastructure outside the pipeline are prohibited except during a declared incident
with Incident Commander approval.

## Pipeline Stages

Every release passes through these stages in order:

1. Build and container image signing.
2. Unit tests and static analysis (lint, type checks, dependency vulnerability scan).
3. Integration tests against ephemeral environments.
4. Deploy to staging and run the smoke test suite.
5. Progressive canary rollout in production.
6. Full rollout.

A failure at any stage stops the release. Skipping stages requires a documented exception from the
service owner and the platform team.

## Canary Rollout

Tier-1 services use a three-step progressive canary:

- Step 1: 5% of traffic for 15 minutes.
- Step 2: 25% of traffic for 30 minutes.
- Step 3: 100% of traffic.

Tier-2 services may use a two-step canary (10% for 15 minutes, then 100%). During each step the
pipeline compares canary metrics against the stable baseline.

## Automatic Rollback Triggers

The pipeline automatically rolls back a canary if any of the following is observed during a step:

- Error rate above 2% over a 5-minute window.
- p95 latency more than 1.5x the stable baseline for 5 consecutive minutes.
- More than 3 pod restarts (crash loops) in the canary set.

## Manual Rollback

Any on-call engineer may roll back without approval. Run
`deployctl rollback <service> --to <release-id>`. The target is to complete a rollback within
10 minutes of the decision. After a manual rollback in production, open a ticket and link it to
the incident record if one exists.

## Deploy Freezes

- Weekly freeze: tier-1 services do not deploy between Friday 16:00 UTC and Monday 08:00 UTC.
- Holiday freeze: from November 20 through January 5, only reliability fixes and security patches
  may be deployed, with approval from the release manager.
- Error budget freeze: when a service exhausts its error budget, feature deploys for that service
  are frozen as defined in the SLO and Error Budget Policy.

## Change Approval

Tier-1 service changes require two approving code reviews, at least one from a code owner.
Emergency hotfixes during an incident require approval from the Incident Commander instead of the
normal review process, and a follow-up review within 2 business days.

## Feature Flags

New user-facing behavior ships behind a feature flag that defaults to off. Flags must be removed
within 90 days of reaching 100% rollout. Kill switches for tier-1 features are tested monthly.

## Database Migrations in Deploys

Schema migrations ship in a separate release from the application code that depends on them and
must be backward compatible. See the Database Operations Guide for the expand/contract pattern.
