# Cloud exposure recovery checks

## Purpose
After the key is rotated or the bucket is blocked, confirm residual risk.

## Next action
Search logs for use of the old key, rotate any still-valid sibling keys, and record unknown if CloudTrail was paused during the window.

## Owner
Cloud Platform Lead owns residual checks. SOC Analyst helps with log search.

Owner: Cloud Platform Lead. Incident type: cloud_exposure. Version 1.0.
Source: AriaAICompany/incident-rag-runbooks (CC-BY-4.0, synthetic data).
