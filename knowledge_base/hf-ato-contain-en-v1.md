# Account-takeover containment

## Purpose
Contain a suspected takeover without locking every user in the tenant.

## Next action
Revoke active sessions and refresh tokens for the one account, disable risky mailbox rules, and require a fresh MFA enrollment. If an OAuth app is unknown, revoke that grant before the password reset.

## Owner
IAM Lead owns containment. SOC Analyst confirms the sign-in trail afterwards.

## Do not
Do not disable MFA tenant-wide as the first control.

Owner: IAM Lead. Incident type: account_takeover. Version 1.2.
Source: AriaAICompany/incident-rag-runbooks (CC-BY-4.0, synthetic data).
