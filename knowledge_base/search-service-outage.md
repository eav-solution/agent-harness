# Search-service outage runbook

When search-service is down: check pod health and recent deploys, then the search index cluster status. If all replicas fail health checks, roll back the last deploy and fail over to the read-only index. A full search outage is a critical incident.
