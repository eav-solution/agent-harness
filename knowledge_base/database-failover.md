# Database failover procedure

Database failover: confirm the primary is unhealthy, promote the replica with the failover script, update the connection endpoint and verify writes. Expect 1-2 minutes of read-only mode during failover.
