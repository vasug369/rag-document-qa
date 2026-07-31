# Northwind Orders API — Reference (v2)

*Sample document. Replace the contents of `data/` with your own files.*

Base URL: `https://api.northwind.example/v2`
All requests and responses are JSON encoded in UTF-8.

## Authentication

Requests authenticate with a bearer token in the `Authorization` header:

```
Authorization: Bearer nw_live_<token>
```

Tokens are issued per environment. A `nw_test_` token used against the
production base URL returns `401 invalid_token_environment`. Tokens expire after
90 days; rotate them from the dashboard under Settings → API keys. Rotation is
overlapping — the previous token stays valid for 24 hours after a new one is
issued, so a deploy does not have to be atomic.

## Rate limits

| Plan       | Requests / minute | Burst |
|------------|-------------------|-------|
| Free       | 60                | 100   |
| Growth     | 600               | 1000  |
| Enterprise | 6000              | 10000 |

Every response carries `X-RateLimit-Remaining` and `X-RateLimit-Reset` (a Unix
timestamp). Exceeding the limit returns `429 rate_limited` with a `Retry-After`
header in seconds. Clients should retry with exponential backoff and jitter;
retrying on a fixed interval causes synchronised retry storms.

## Endpoints

### `POST /orders`

Creates an order. Idempotent when an `Idempotency-Key` header is supplied: the
same key replayed within 24 hours returns the original response rather than
creating a second order.

Request body fields:

- `customer_id` (string, required) — must reference an existing customer.
- `line_items` (array, required) — one to 200 items, each with `sku` and
  `quantity`.
- `currency` (string, required) — ISO 4217 code. Must match the customer's
  account currency.
- `metadata` (object, optional) — up to 20 key-value pairs, values under 500
  characters.

Returns `201 Created` with the order object.

### `GET /orders/{id}`

Returns a single order. Returns `404 order_not_found` if the id does not exist
or belongs to a different account.

### `GET /orders`

Lists orders, newest first, 50 per page. Pagination is cursor based: pass the
`next_cursor` value from the previous response as the `cursor` query parameter.
Offset pagination is not supported, because rows shifting between requests would
silently skip records.

Filters: `status`, `created_after`, `created_before`, `customer_id`.

### `POST /orders/{id}/cancel`

Cancels an order. Only orders in `pending` or `confirmed` status can be
cancelled; anything already `shipped` returns `409 order_not_cancellable`.

## Order status values

`pending` → `confirmed` → `packed` → `shipped` → `delivered`

An order can move to `cancelled` from `pending` or `confirmed` only. Status
transitions are one-way; there is no endpoint to move an order backwards.

## Error codes

| HTTP | Code                        | Meaning                                        |
|------|-----------------------------|------------------------------------------------|
| 400  | `invalid_request`           | Malformed JSON or a missing required field      |
| 401  | `invalid_token`             | Token missing, malformed, or revoked            |
| 401  | `invalid_token_environment` | Test token used against production, or reverse  |
| 403  | `insufficient_scope`        | Token lacks the scope for this endpoint         |
| 404  | `order_not_found`           | No such order for this account                  |
| 409  | `order_not_cancellable`     | Order has already shipped                       |
| 409  | `duplicate_idempotency_key` | Key reused with a different request body        |
| 422  | `currency_mismatch`         | Order currency differs from the account currency|
| 429  | `rate_limited`              | Rate limit exceeded — see `Retry-After`         |
| 500  | `internal_error`            | Unexpected server error; safe to retry          |

## Webhooks

Northwind delivers webhooks for `order.created`, `order.shipped`,
`order.cancelled`, and `order.delivered`. Each delivery is signed with an
HMAC-SHA256 signature in the `X-Northwind-Signature` header, computed over the
raw request body. Verify against the raw bytes — re-serialising the JSON changes
the payload and the signature will not match.

Failed deliveries retry up to 8 times over 24 hours with exponential backoff.
After that the event is dropped, so webhooks must not be the only mechanism for
learning about a state change; reconcile with `GET /orders` periodically.
