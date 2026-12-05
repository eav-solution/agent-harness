# Data-leak first evidence

## Purpose
Preserve evidence of a suspected data leak. Presence of a personal identifier in a ticket is not itself authorization to copy that identifier into chat.

## First evidence to collect
Record the system that held the data, the export or query time, the destination path or ticket id, row counts if known, and whether the file left the managed DLP boundary. Redact extra personal fields in the IR notes.

## Next action
Stop further exports on that account and page Privacy if customer personal data may have left the boundary.

## Owner
SOC Analyst collects technical evidence. Privacy owns the personal-data decision.

Owner: SOC Analyst. Incident type: data_leak. Version 1.0.
Source: AriaAICompany/incident-rag-runbooks (CC-BY-4.0, synthetic data).
