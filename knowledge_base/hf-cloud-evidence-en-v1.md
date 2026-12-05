# Cloud exposure first evidence

## Purpose
Collect evidence of a public bucket, open security group, or leaked access key. A single CloudTrail event is not the current live configuration.

## First evidence to collect
Export the audit event ids, actor alias, resource name, region, timestamp, and any before/after fields that are actually present. Capture the public-access block state if the export includes it. Do not ask the Space visitor for cloud credentials.

## Next action
If the event shows PutBucketAcl public or a key printed in a ticket, page both SOC Lead and Cloud Platform Lead.

## Owner
SOC Analyst collects the audit trail. Interpretation of live exposure needs Cloud Platform context.

Owner: SOC Analyst. Incident type: cloud_exposure. Version 1.2.
Source: AriaAICompany/incident-rag-runbooks (CC-BY-4.0, synthetic data).
