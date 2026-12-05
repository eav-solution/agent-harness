# Phishing containment and mailbox hold

## Purpose
Contain a credential-harvesting or BEC lure after evidence is preserved.

## Next action
Search and hold matching messages, block the sender domain and defanged URL host on the mail gateway, and force a password reset only for accounts that submitted credentials. If a finance payment was requested, freeze the payment path with Finance before any recall mail is sent.

## Owner
SOC Lead owns containment. IAM Lead executes the password reset. Finance owns payment freeze.

## Evidence still required
List of mailboxes that received the lure, any submitted credential timestamp, and the payment request text if present.

## Do not
Do not send a company-wide 'we were hacked' mail from an unreviewed draft. Do not disable the whole tenant MFA as a first step.

Owner: SOC Lead. Incident type: phishing. Version 1.4.
Source: AriaAICompany/incident-rag-runbooks (CC-BY-4.0, synthetic data).
