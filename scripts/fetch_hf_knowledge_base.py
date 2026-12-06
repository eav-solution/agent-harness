"""Import the public HuggingFace runbook dataset into knowledge_base/ as Markdown files.

    python scripts/fetch_hf_knowledge_base.py

Dataset: https://huggingface.co/datasets/AriaAICompany/incident-rag-runbooks (CC-BY-4.0, synthetic).
Keeps English documents with status "current" (superseded versions and Persian translations are skipped).
Re-running replaces every hf-*.md file, so the folder always matches the pinned revision.
"""

import json
import re
import urllib.request
from pathlib import Path

DATASET = "AriaAICompany/incident-rag-runbooks"
REVISION = "ecc35d4828c129f6ebf3e126388afdd4981bfea1"  # pinned: bump on purpose, then re-run
URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/data/documents.jsonl"
OUT = Path(__file__).resolve().parent.parent / "knowledge_base"


def main() -> None:
    with urllib.request.urlopen(URL, timeout=30) as resp:
        docs = [json.loads(line) for line in resp.read().decode("utf-8").splitlines() if line.strip()]

    docs = [d for d in docs if d["language"] == "en" and d["status"] == "current"]
    for d in docs:  # validate everything before touching the folder
        if not re.fullmatch(r"[a-z0-9-]{1,80}", d["doc_id"]):  # doc_id becomes a file name
            raise ValueError(f"unexpected doc_id: {d['doc_id']!r}")

    for old in OUT.glob("hf-*.md"):
        old.unlink()
    written = 0
    for d in docs:
        text = (
            f"# {d['title']}\n\n{d['body'].strip()}\n\n"
            f"Owner: {d['owner_role']}. Incident type: {d['incident_type']}. Version {d['version']}.\n"
            f"Source: {DATASET} (CC-BY-4.0, synthetic data).\n"
        )
        (OUT / f"hf-{d['doc_id']}.md").write_text(text, encoding="utf-8")
        written += 1
    print(f"wrote {written} documents to {OUT}")


if __name__ == "__main__":
    main()
