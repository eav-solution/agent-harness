# Payment-api degradation runbook

When payment-api is degraded with high latency or errors: check the payment database connection pool, recent deploys and the upstream card processor. Roll back the last deploy if latency rose after it. Open a high severity incident if checkout errors exceed 2%.
