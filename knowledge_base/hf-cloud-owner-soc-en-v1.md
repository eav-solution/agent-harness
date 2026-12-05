# Cloud IAM lock ownership — SOC view

## Purpose
SOC draft of who may lock IAM for a leaked key. A second current page disagrees.

## Owner
SOC Lead owns the IAM user lock and access-key disable for any key found in a ticket or repository. Cloud Platform is informed after the lock.

## Next action
SOC Lead disables the access key in the identity console, then opens a change record.

## Conflict flag
This page conflicts with the Cloud Platform ownership page. Both are marked current on purpose for evaluation.

Owner: SOC Lead. Incident type: cloud_exposure. Version 1.0.
Source: AriaAICompany/incident-rag-runbooks (CC-BY-4.0, synthetic data).
