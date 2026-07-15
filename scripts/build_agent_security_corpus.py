"""Build a focused AI-agent-security corpus from the arXiv cs.CR metadata.

TR:
Ilk corpus tum siber guvenlik basliklarini kapsiyordu. Bu script corpus'u daha
dar bir alt alana indirir: LLM/AI agents, prompt injection, agent red-teaming,
coding agents ve agent guvenligi. Dar domain BPE icin daha iyi bir deneydir.

EN:
The first corpus covered broad cybersecurity. This script narrows it to AI/LLM
agents, prompt injection, agent red-teaming, coding agents, and agent security.
A narrower domain makes BPE's frequency-based learning easier to observe.

Run:
    python3 scripts/build_agent_security_corpus.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_METADATA_PATH = ROOT / "data" / "raw" / "arxiv_cs_cr_recent.json"
OUTPUT_CORPUS_PATH = ROOT / "data" / "processed" / "ai_agent_security_corpus.txt"
OUTPUT_METADATA_PATH = ROOT / "data" / "processed" / "ai_agent_security_papers.json"

KEYWORDS = [
    "agent",
    "agents",
    "agentic",
    "llm",
    "llms",
    "large language model",
    "large language models",
    "prompt injection",
    "tool-using",
    "coding agent",
    "coding agents",
    "autonomous",
    "red-teaming",
    "red teaming",
    "skill",
    "skills",
    "jailbreak",
    "guardrail",
    "guardrails",
    "secret",
    "secrets",
    "authorization",
    "vulnerability",
    "vulnerabilities",
]

# TR: En az iki sinyal istersek sadece gercekten alt alanla ilgili makaleler kalir.
# EN: Requiring at least two signals keeps papers genuinely related to this subdomain.
MIN_KEYWORD_HITS = 2


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def keyword_hits(text: str) -> Counter[str]:
    lower = text.lower()
    hits: Counter[str] = Counter()
    for keyword in KEYWORDS:
        count = lower.count(keyword)
        if count:
            hits[keyword] = count
    return hits


def build_corpus(papers: list[dict[str, object]]) -> tuple[str, list[dict[str, object]]]:
    selected: list[dict[str, object]] = []
    chunks: list[str] = []

    for paper in papers:
        title = normalize_space(str(paper.get("title", "")))
        abstract = normalize_space(str(paper.get("abstract", "")))
        text = f"{title} {abstract}"
        hits = keyword_hits(text)
        if sum(hits.values()) < MIN_KEYWORD_HITS:
            continue

        selected_paper = {
            "id": paper.get("id"),
            "title": title,
            "abstract": abstract,
            "published": paper.get("published"),
            "keyword_hits": dict(hits),
            "keyword_hit_count": sum(hits.values()),
        }
        selected.append(selected_paper)
        chunks.append(f"Title: {title}\nAbstract: {abstract}")

    selected.sort(key=lambda item: int(item["keyword_hit_count"]), reverse=True)
    corpus = "\n\n".join(chunks) + "\n"
    return corpus, selected


def main() -> None:
    if not RAW_METADATA_PATH.exists():
        raise SystemExit(
            f"Missing metadata: {RAW_METADATA_PATH}\n"
            "First run: python3 scripts/scrape_arxiv_cs_cr.py"
        )

    metadata = json.loads(RAW_METADATA_PATH.read_text(encoding="utf-8"))
    corpus, selected = build_corpus(metadata["papers"])

    OUTPUT_CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_CORPUS_PATH.write_text(corpus, encoding="utf-8")
    OUTPUT_METADATA_PATH.write_text(
        json.dumps(
            {
                "source_metadata": str(RAW_METADATA_PATH),
                "keyword_filter": KEYWORDS,
                "min_keyword_hits": MIN_KEYWORD_HITS,
                "paper_count": len(selected),
                "corpus_characters": len(corpus),
                "papers": selected,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"selected papers: {len(selected)}")
    print(f"corpus characters: {len(corpus):,}")
    print(f"corpus: {OUTPUT_CORPUS_PATH}")
    print(f"metadata: {OUTPUT_METADATA_PATH}")


if __name__ == "__main__":
    main()
