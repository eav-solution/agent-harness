# Ransomware host evidence

## Purpose
Preserve host evidence when file-rename or ransom-note behavior is reported. This is a laboratory runbook, not a claim that entropy alone proves ransomware.

## First evidence to collect
Record the host id, user session, first renamed extension, ransom-note filename if present, process tree, EDR alert ids, and the backup job status for that host. Collect volatile data only if the current containment runbook says to snapshot first.

## Next action
Page Endpoint Engineering and IR Lead. Do not power off the host before the snapshot decision.

## Owner
Endpoint Engineering owns host evidence. IR Lead owns the case clock.

## Do not
Do not run unknown decryptors. Do not delete the ransom note before imaging.

Owner: Endpoint Engineering. Incident type: ransomware. Version 1.3.
Source: AriaAICompany/incident-rag-runbooks (CC-BY-4.0, synthetic data).
