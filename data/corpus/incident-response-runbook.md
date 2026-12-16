---
title: Incident Response Runbook
owner: sre-team
last_reviewed: 2026-10-01
---

# Incident Response Runbook

This runbook defines how the Kestrel platform engineering organization detects, declares, manages,
and learns from production incidents. It applies to every service in the production environment.

## Severity Levels

Severity is assigned by the first responder and can be raised or lowered by the Incident Commander.
When in doubt, declare the higher severity; downgrading later is cheap.

| Severity | Definition | Acknowledge within | Status updates |
|----------|------------|--------------------|----------------|
| SEV1 | Full outage of a tier-1 service, checkout unavailable, or confirmed data loss | 5 minutes | Every 30 minutes |
| SEV2 | Major degradation: error rate above 5% on a tier-1 service, or a key feature unavailable | 15 minutes | Every 60 minutes |
| SEV3 | Minor degradation with a workaround available | 1 hour | Daily |
| SEV4 | Cosmetic or internal-only issue | Next business day | None |

For a SEV1, an Incident Commander must be assigned within 10 minutes of declaration and the
VP of Engineering must be notified within 15 minutes.

## Declaring an Incident

Any engineer can declare an incident. Run `inc declare --sev <level> --service <name>` or use the
declare button in the #incident-bridge channel. Declaring creates a dedicated incident channel,
a video bridge, a timeline document, and pages the Incident Commander rotation.

Do not wait to be certain. A declared incident that turns out to be a false alarm is closed with
the resolution "no impact" and costs nothing.

## Roles

### Incident Commander

The Incident Commander (IC) owns coordination, not debugging. The IC sets priorities, assigns
work, decides on mitigations such as rollbacks or failovers, and approves any emergency change
made during the incident. The IC hands off explicitly if they need to step away.

### Communications Lead

The Communications Lead posts updates to the public status page and to internal stakeholders at
the cadence required by the severity table. Customer-facing wording must be approved by the IC.

### Operations Lead

The Operations Lead drives technical investigation and mitigation, pulling in subject-matter
experts as needed. Only the Operations Lead or people they delegate to make production changes.

### Scribe

The Scribe keeps the incident timeline: what was observed, what was tried, and when. The timeline
is the primary input to the postmortem.

## Escalation

If a SEV1 is not mitigated within 30 minutes, the IC escalates to the on-call Engineering Director.
If a SEV1 is not mitigated within 2 hours, the incident is escalated to the CTO. Security-related
incidents (suspected breach, leaked credentials) are escalated to the Security on-call immediately,
regardless of severity.

## Mitigation First

Restore service before finding root cause. Preferred mitigations, in order: roll back the most
recent deploy, disable the feature flag, fail over to a healthy replica or region, scale out.
Rollbacks follow the procedure in the Deployment and Rollback Policy.

## Postmortems

A blameless postmortem is required for every SEV1 and SEV2 incident, and for any incident that
consumes more than 20% of a service's monthly error budget.

- The postmortem draft is due within 3 business days of resolution.
- The postmortem review meeting happens within 5 business days of resolution.
- Every action item has a single owner and a due date. SEV1 action items are due within 30 days.
- Postmortems are published to the engineering wiki and linked from the incident record.

## Closing an Incident

The IC closes the incident once customer impact has ended and monitoring confirms recovery for at
least 30 minutes. The Communications Lead posts a final status page update at close.
