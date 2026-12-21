# API Integration Guide

The public API uses bearer tokens issued per organisation. Each token has scopes such as read memberships or write invoices, and tokens can be revoked instantly from the developer settings page. Requests are rate limited to six hundred per minute per organisation.

List endpoints use cursor pagination and return a next cursor when more results exist. Errors follow a consistent shape with a machine readable code, a human message, and a request identifier for support. Webhook subscriptions let integrations receive membership and invoice events without polling.
