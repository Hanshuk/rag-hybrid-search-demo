# Membership Billing Policy

Membership invoices are generated when a member subscribes or renews a plan. Each invoice records the plan, the billing period, and the amount in minor currency units such as cents. Storing money as integers avoids floating point rounding errors in totals and refunds.

If a payment fails, the membership enters a grace period of seven days. During the grace period the member keeps access while the system retries the payment. After the grace period ends without a successful payment, the membership is suspended until the open invoice is paid.

Refunds are issued to the original payment method. A refund creates a credit note linked to the original invoice so finance can reconcile the payment provider report against internal records.
