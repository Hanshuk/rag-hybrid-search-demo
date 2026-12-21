# Payment Webhook Handling

Payment providers send webhooks when a payment succeeds, fails, or is refunded. Every webhook must be verified with the provider signature before any state changes, because the endpoint is public and anyone can post to it.

Webhook delivery is at least once, so the same event can arrive several times. The handler stores each provider event identifier with a unique constraint and checks whether the event was already processed. This idempotency guard makes duplicate deliveries safe and prevents double crediting a membership.

Handlers should acknowledge quickly and push slow work such as sending receipts onto a queue. A fast acknowledgement reduces provider retries and keeps the billing state machine predictable.
