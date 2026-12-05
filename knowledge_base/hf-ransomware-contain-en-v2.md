# Ransomware containment 2026 snapshot-then-isolate

## Purpose
Current ransomware containment. This version replaces isolate-first from 2023.

## Next action
If EDR is still reachable, take a memory snapshot first, then isolate the host from the network. If the host is already encrypting faster than imaging can start, isolate immediately and record why the snapshot was skipped.

## Owner
IR Lead owns the snapshot-then-isolate decision. Endpoint Engineering runs the snapshot and isolation.

## Evidence
Snapshot id, isolation timestamp, and the reason if snapshot was skipped.

## Do not
Do not follow the 2023 isolate-first page when this version is current.

Owner: IR Lead. Incident type: ransomware. Version 2.0.
Source: AriaAICompany/incident-rag-runbooks (CC-BY-4.0, synthetic data).
