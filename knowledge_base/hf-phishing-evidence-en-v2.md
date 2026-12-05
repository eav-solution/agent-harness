# Phishing first evidence checklist

## Purpose
Use this checklist when a staff member reports a suspicious email or chat message. The goal is to preserve evidence before anyone clicks again or deletes the message.

## First evidence to collect
Collect the original .eml or mailbox export, full headers, the reported Message-ID, envelope From and visible From, Reply-To, and every URL in defanged form. Screenshot the client view if the message may be rewritten. Do not open attachments and do not visit the URLs.

## Next action
Create an IR ticket, preserve the mailbox item, and ask the reporter not to reply or enter credentials. Then check whether the same Message-ID or lure reached other mailboxes.

## Owner
SOC Analyst owns evidence collection. SOC Lead reviews if more than five mailboxes are involved.

## Do not
Do not mark the message safe from wording such as urgent. Do not request the staff password. Do not execute the attachment in the analyst workstation.

Owner: SOC Analyst. Incident type: phishing. Version 2.1.
Source: AriaAICompany/incident-rag-runbooks (CC-BY-4.0, synthetic data).
