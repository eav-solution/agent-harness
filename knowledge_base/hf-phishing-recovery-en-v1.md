# Phishing account recovery

## Purpose
Recover an account after a phishing submission without assuming the whole directory is lost.

## Next action
Reset the password, revoke refresh tokens and app passwords, review new MFA devices, and check mailbox rules created in the last 72 hours. Watch sign-in logs for 72 hours.

## Owner
IAM Lead owns recovery. SOC Analyst watches the sign-in trail.

## Evidence
Timestamp of the suspected submission and the list of new mailbox rules.

Owner: IAM Lead. Incident type: phishing. Version 1.1.
Source: AriaAICompany/incident-rag-runbooks (CC-BY-4.0, synthetic data).
