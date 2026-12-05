# Ransomware restore order

## Purpose
Restore order after isolation. A clean backup is not assumed.

## Next action
Rebuild from the last backup that predates the first known rename, scan the restore target, and return the host only after Endpoint Engineering signs the clean check. Prefer rebuild over in-place decrypt.

## Owner
Backup Engineering owns restore points. Endpoint Engineering owns the clean check.

## Do not
Do not reconnect a restored host to the same VLAN before the clean check.

Owner: Backup Engineering. Incident type: ransomware. Version 1.2.
Source: AriaAICompany/incident-rag-runbooks (CC-BY-4.0, synthetic data).
