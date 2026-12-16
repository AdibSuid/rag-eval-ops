---
title: On-Call Handbook
owner: sre-team
last_reviewed: 2026-08-20
---

# On-Call Handbook

On-call engineers are the first line of response for production alerts on the Kestrel platform.
This handbook covers rotations, paging, handoffs, and how we keep on-call sustainable.

## Rotation Structure

Each tier-1 service team runs a weekly rotation with a primary and a secondary on-call engineer.
Rotations hand off every Monday at 10:00 UTC. No engineer is on call for more than 2 consecutive
weeks, and there must be at least 2 weeks between an engineer's rotations.

New engineers shadow two full rotations before joining the schedule as secondary, and serve one
rotation as secondary before becoming primary.

## Paging and Escalation

Pages are routed to the primary on-call. If a page is not acknowledged within 10 minutes it
escalates to the secondary on-call. If the secondary does not acknowledge within a further
10 minutes (20 minutes total), the page escalates to the team's engineering manager.

Acknowledging a page means you are actively looking at it. If you cannot respond, hand the page to
the secondary explicitly rather than letting it time out.

## Handoff Checklist

At every Monday handoff the outgoing primary briefs the incoming primary on:

- Open incidents and their current status.
- Changes in flight: active canaries, pending migrations, and feature flags mid-rollout.
- Silenced or snoozed alerts, with the reason and expiry for each silence.
- Any follow-up owed to customers or other teams.

The handoff is recorded in the team's on-call log.

## Alert Hygiene

Every page must be actionable and must link to a runbook. An alert that fires more than 5 times in
a week without requiring action is reviewed in the weekly operations review and either fixed,
downgraded to a ticket, or deleted. Teams track pages per on-call week; the target is fewer than
10 pages per week, with no more than 2 outside working hours.

## Sustainability and Compensation

An engineer who is paged overnight (between 22:00 and 07:00 local time) more than 3 times during a
rotation receives a day off in lieu, to be taken within the following month. After a night with an
overnight page, the on-call engineer may start the next working day late.

## Tooling Requirements

Before a rotation starts, the on-call engineer confirms they have a charged laptop, working VPN,
paging app installed with notifications tested, and access to the break-glass procedure described
in the Access Control and Secrets Policy.
