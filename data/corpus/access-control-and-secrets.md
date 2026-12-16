---
title: Access Control and Secrets Policy
owner: security-team
last_reviewed: 2026-10-28
---

# Access Control and Secrets Policy

This policy defines how engineers obtain access to production systems and how credentials are
stored, rotated, and revoked.

## Principles

Access follows least privilege: engineers receive the minimum permissions needed for their role,
for the shortest time needed. Access is granted to groups, not individuals, and every grant is
traceable to an approved request.

## Production Access

Standing write access to production is not permitted. Engineers request just-in-time access
through the access portal; grants require multi-factor authentication and expire after at most
8 hours. Read-only access to dashboards and logs is part of the standard engineer role.

## Break-Glass Access

Break-glass accounts exist for emergencies when the access portal is unavailable. Using a
break-glass account requires two people (the two-person rule), automatically expires after
1 hour, and triggers an immediate alert to the Security on-call. Every break-glass use is reviewed
within 2 business days.

## Secrets Storage

All secrets are stored in the central secrets manager (Vault). Secrets must never be committed to
source control, written to logs, or shared in chat. Every repository runs secret scanning in a
pre-commit hook and again in CI; a detected secret fails the build.

## Rotation Schedule

| Credential type | Rotation interval |
|-----------------|-------------------|
| Database passwords | Every 30 days (automated) |
| Service-to-service credentials | Every 90 days |
| Third-party API keys | Every 180 days |
| TLS certificates | Automatically, 30 days before expiry |

Any credential suspected of exposure is rotated immediately, regardless of schedule.

## Leaked Credential Response

If a secret is leaked (for example, pushed to a public repository), the credential must be revoked
within 1 hour of detection and a SEV2 incident declared. The Security on-call leads the
investigation of whether the credential was used.

## Access Reviews and Offboarding

Managers review their team's access grants quarterly. When an engineer leaves the company, all of
their access is revoked within 4 hours of their departure.
