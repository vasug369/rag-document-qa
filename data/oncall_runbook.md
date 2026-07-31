# Northwind Labs — Orders Service On-Call Runbook

*Sample document. Replace the contents of `data/` with your own files.*

This runbook covers the orders service specifically. General on-call rules —
rotation length, handover, compensation — live in the Engineering Handbook; this
document only covers what to actually do when a page fires.

## Before your shift

- Confirm you can reach the dashboards, the deploy controller, and the vault.
- Read the last two postmortems for this service.
- Check whether a deploy freeze is in effect.

## Alert: `OrdersHighErrorRate`

Fires when the 5xx rate on `POST /orders` exceeds 2% over 5 minutes.

1. Check the deploy timeline first. Most error-rate spikes follow a deploy, and
   the fastest resolution is a rollback, not a diagnosis.
2. If a deploy went out in the last 30 minutes, roll it back with
   `deployctl rollback orders --to-previous`, then investigate.
3. If no recent deploy, check the payments upstream. `POST /orders` calls the
   payment authorisation service synchronously; when that service is slow, order
   creation returns `500 internal_error`.
4. If payments is healthy, check the database connection pool. Pool exhaustion
   shows up as a rising p99 with a flat request rate.

Escalate to the payments team if authorisation latency is the cause. Declare
SEV2 if order creation has been failing for more than 15 minutes.

## Alert: `OrdersQueueBacklog`

Fires when the fulfilment queue depth exceeds 10,000 messages for 10 minutes.

The queue drains at roughly 400 messages per second under normal conditions. A
backlog above 50,000 will not clear on its own within an hour and needs extra
consumers: scale the `fulfilment-worker` deployment to 12 replicas, which is the
maximum the database connection pool supports.

Do not purge the queue. Messages are order state transitions, and dropping them
leaves orders stuck in `confirmed` with no path forward.

## Alert: `WebhookDeliveryFailures`

Fires when webhook delivery failure rate exceeds 10% over 15 minutes.

Usually a customer endpoint is down, which is not our incident. Check whether
failures are concentrated on one customer: if they are, the alert is
informational, and the retry schedule handles it. Broad failures across many
customers point at our egress proxy instead.

## Rollback procedure

1. `deployctl status orders` — confirm the currently deployed version.
2. `deployctl rollback orders --to-previous` — this reverts application code
   only.
3. Database migrations are **not** reverted automatically. Migrations are
   written to be backwards compatible, so the previous version runs against the
   new schema. If a migration is genuinely incompatible, page the service owner
   rather than attempting a manual schema change during an incident.
4. Confirm recovery on the error-rate dashboard before closing the page.

## Common false alarms

- A single large customer running a bulk import raises the error rate through
  rate limiting. `429 rate_limited` responses are counted separately from 5xx,
  so if the spike is all 429s, no action is needed.
- The nightly reconciliation job at 02:00 UTC briefly raises queue depth. It is
  expected to clear within 15 minutes.

## When to wake someone up

Wake the service owner for: suspected data loss, a migration that cannot be
rolled back, or any incident still unresolved after 45 minutes. Do not wake
anyone for a single customer's webhook failures or for a queue backlog that is
draining.
