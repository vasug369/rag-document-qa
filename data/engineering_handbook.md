# Northwind Labs — Engineering Handbook

*Sample document. Replace the contents of `data/` with your own files.*

## 1. Service ownership

Every production service has exactly one owning team, recorded in
`services.yaml` at the root of the platform repository. The owning team is
accountable for the service's error budget, on-call rotation, and runbook. A
service without a named owner cannot be promoted to production; the deploy
pipeline rejects it at the pre-flight stage.

Ownership transfers require a two-week overlap period during which both teams
receive alerts. The transfer is complete only when the receiving team has run at
least one game-day exercise against the service.

## 2. Deployment process

Deployments follow a four-stage promotion path: `dev` → `staging` → `canary` →
`production`. Each stage requires the previous stage to have been healthy for a
minimum soak time:

| Stage      | Minimum soak | Approval required     |
|------------|--------------|-----------------------|
| dev        | none         | none                  |
| staging    | 30 minutes   | none                  |
| canary     | 2 hours      | one reviewer          |
| production | 24 hours     | service owner + on-call|

Canary receives 5% of production traffic. If the canary error rate exceeds the
baseline by more than 0.5 percentage points over a 10-minute window, the deploy
controller rolls back automatically and pages the deploying engineer.

Deploys are frozen from 18:00 Friday to 09:00 Monday local time, and for the
full week around a major product launch. Freeze exceptions need written sign-off
from the on-call lead and are logged in the release channel.

## 3. Code review

Pull requests need one approval to merge, and two if they touch authentication,
billing, or data-retention code. Reviewers are expected to respond within one
business day; a PR waiting longer than that can be escalated in the team
channel.

Review checklist:

- Tests cover the new behaviour, including at least one failure path.
- No secrets, tokens, or customer identifiers in code, fixtures, or logs.
- Database migrations are backwards-compatible with the currently deployed
  version, since old and new code run side by side during a rollout.
- Public API changes are reflected in the OpenAPI specification in the same PR.

Large refactors should be split: one PR that moves code without changing
behaviour, and a second that changes behaviour. Mixing the two makes the diff
effectively unreviewable.

## 4. On-call

On-call rotations run one week, handing over on Wednesday at 10:00. The primary
on-call engineer acknowledges pages within 5 minutes during business hours and
15 minutes overnight. The secondary is paged only if the primary does not
acknowledge within that window.

Compensation for on-call is one day off in lieu per week on rotation, plus
overtime pay for any incident work between 22:00 and 07:00.

An engineer must not be on-call for a service they have never deployed. New
joiners shadow two full rotations before taking a primary shift.

## 5. Incident severity

| Severity | Definition                                            | Response          |
|----------|-------------------------------------------------------|-------------------|
| SEV1     | Complete outage or data loss affecting all customers   | Page immediately, all-hands |
| SEV2     | Major feature unavailable, or a single large customer down | Page immediately |
| SEV3     | Degraded performance, workaround exists                | Next business hour |
| SEV4     | Cosmetic or internal-only issue                        | Normal backlog    |

Every SEV1 and SEV2 requires a written postmortem within five business days.
Postmortems are blameless: they describe what the system did and which signals
were missing, not who typed which command. Action items from a postmortem carry
a named owner and a due date, and are reviewed at the following month's
reliability meeting.

## 6. Error budgets

Each service has a monthly availability target, defaulting to 99.9%. The
difference between that target and 100% is the error budget — roughly 43 minutes
per month at 99.9%.

If a service exhausts its error budget, feature work stops and the team spends
the following sprint on reliability. The budget resets at the start of each
calendar month. Budget consumption is reviewed weekly; a service that burns more
than 25% of its budget in a single week triggers a reliability review even if the
budget is not yet exhausted.
