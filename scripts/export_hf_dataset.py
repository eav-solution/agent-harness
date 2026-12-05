"""Export knowledge_base/*.md as a HuggingFace dataset folder (JSONL + dataset card).

    uv run python scripts/export_hf_dataset.py                      # writes dist/hf-dataset/
    uvx --from huggingface_hub hf upload <user>/agent-harness-runbooks dist/hf-dataset . --repo-type dataset
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agent_harness.knowledge_base import load_documents  # noqa: E402  (same parser the harness uses)

UPSTREAM = "AriaAICompany/incident-rag-runbooks"
OUT = ROOT / "dist" / "hf-dataset"

CARD = f"""---
license: cc-by-4.0
pretty_name: Agent Harness Runbooks
language:
  - en
task_categories:
  - question-answering
  - text-retrieval
tags:
  - runbooks
  - incident-response
  - sre
  - rag
  - synthetic
size_categories:
  - n<1K
configs:
  - config_name: default
    data_files: data/documents.jsonl
---

# Agent Harness Runbooks

Knowledge base of the Ops Agent Harness: {{total}} short Markdown runbooks that the agent's `search_knowledge_base` tool indexes in Qdrant.

| Source | Docs | Content |
|---|---|---|
| `ops-demo` | {{ops}} | Ops runbooks written for the harness's mock services (payment-api, auth-service, search-service, database failover, severity guide, on-call escalation) |
| `{UPSTREAM}` | {{hf}} | Security incident-response runbooks (phishing, ransomware, account takeover, data leak, cloud exposure), English, current versions only |

## Fields

- `doc_id` — file name without `.md` (`hf-` prefix = imported from {UPSTREAM})
- `title` — first line of the file
- `content` — Markdown body
- `source` — `ops-demo` or `{UPSTREAM}`

## License and attribution

CC-BY-4.0. The `hf-*` documents come from [{UPSTREAM}](https://huggingface.co/datasets/{UPSTREAM}) (CC-BY-4.0).
**All documents are synthetic** fixture data: do not treat them as real procedures, hosts or ticket ids.
"""


def main() -> None:
    docs = [
        {**d, "source": UPSTREAM if d["doc_id"].startswith("hf-") else "ops-demo"}
        for d in load_documents(str(ROOT / "knowledge_base"))
    ]

    (OUT / "data").mkdir(parents=True, exist_ok=True)
    with (OUT / "data" / "documents.jsonl").open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    hf = sum(d["source"] == UPSTREAM for d in docs)
    card = CARD.replace("{total}", str(len(docs))).replace("{ops}", str(len(docs) - hf)).replace("{hf}", str(hf))
    (OUT / "README.md").write_text(card, encoding="utf-8")
    print(f"wrote {len(docs)} documents to {OUT}")


if __name__ == "__main__":
    main()
