# Account-takeover first evidence

## Purpose
Collect evidence for a suspected account takeover. A new device alone is not proof the account is lost.

## First evidence to collect
Capture sign-in timestamps, result codes, MFA method, device id aliases, network zone, new mailbox rules, and OAuth grants created in the last seven days. Do not collect passwords or session tokens into the ticket.

## Next action
If MFA was satisfied from a new zone and a mailbox rule forwards mail, raise severity and page IAM Lead.

## Owner
SOC Analyst collects the trail. IAM Lead decides session revocation.

Owner: SOC Analyst. Incident type: account_takeover. Version 1.1.
Source: AriaAICompany/incident-rag-runbooks (CC-BY-4.0, synthetic data).
