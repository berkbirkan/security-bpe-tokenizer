"""Compare the published AI-agent-security tokenizer with large tokenizers.

This is the focused 21 July 2026 benchmark. It deliberately does not compare
the educational tokenizer scripts or vocabulary-size variants.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "processed" / "ai_agent_security_corpus.txt"
LOCAL_TOKENIZER_PATH = ROOT / "scripts" / "my-tokenizer"
OUTPUT_DIR = ROOT / "output"
ASSETS_DIR = ROOT / "assets"
MPL_CACHE_DIR = ROOT / ".cache" / "matplotlib"

os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SAMPLE_SENTENCES = [
    ("S1", "Prompt injection attacks target tool-using LLM agents and autonomous coding agents."),
    ("S2", "Agent red-teaming reveals vulnerabilities in skill recommendation systems."),
    ("S3", "Security guardrails reduce prompt injection risks in AI agent workflows."),
    ("S4", "Secret scanner agents extract credentials and access context from unstructured documents."),
]

DOMAIN_TERMS = [
    "prompt injection",
    "LLM agents",
    "tool-using agents",
    "autonomous agents",
    "coding agents",
    "agent red-teaming",
    "skill recommendation",
    "security guardrails",
    "secret scanner",
    "vulnerability detection",
    "agentic workflows",
    "supply-chain attacks",
]

TOKENIZER_SPECS = [
    ("AI-Agent-Security BPE", str(LOCAL_TOKENIZER_PATH), False),
    ("Qwen2.5", "Qwen/Qwen2.5-0.5B", False),
    ("Gemma 2", "unsloth/gemma-2-2b", False),
    ("DeepSeek-V3", "deepseek-ai/DeepSeek-V3", True),
    ("SecureBERT", "ehsanaghaei/SecureBERT", False),
]


def token_count(tokenizer: object, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def corpus_token_count(tokenizer: object, corpus: str) -> int:
    chunks = [chunk for chunk in corpus.split("\n\n") if chunk.strip()]
    return sum(token_count(tokenizer, chunk) for chunk in chunks)


def grouped_bars(
    labels: list[str], series: dict[str, list[int]], title: str, ylabel: str, path: Path
) -> None:
    x = np.arange(len(labels))
    width = 0.78 / len(series)
    fig, ax = plt.subplots(figsize=(13, 6))
    for index, (name, values) in enumerate(series.items()):
        offset = (index - (len(series) - 1) / 2) * width
        ax.bar(x + offset, values, width, label=name)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncols=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def horizontal_bars(values: dict[str, int], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    bars = ax.barh(list(values), list(values.values()))
    ax.invert_yaxis()
    ax.set_title("AI-agent-security corpus compression", fontsize=14, fontweight="bold")
    ax.set_xlabel("Total tokens (lower means more compression)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, value in zip(bars, values.values(), strict=True):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {value:,}", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def markdown_table(headers: list[str], rows: list[list[object]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
        *["| " + " | ".join(str(value) for value in row) + " |" for row in rows],
    ]


def main() -> None:
    if not CORPUS_PATH.exists() or not LOCAL_TOKENIZER_PATH.exists():
        raise SystemExit("Corpus or scripts/my-tokenizer is missing.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    tokenizers = {
        name: AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        for name, model_id, trust_remote_code in TOKENIZER_SPECS
    }
    corpus = CORPUS_PATH.read_text(encoding="utf-8")
    names = list(tokenizers)
    sentence_counts = {
        label: {name: token_count(tok, text) for name, tok in tokenizers.items()}
        for label, text in SAMPLE_SENTENCES
    }
    corpus_counts = {name: corpus_token_count(tok, corpus) for name, tok in tokenizers.items()}
    chars_per_token = {name: round(len(corpus) / count, 3) for name, count in corpus_counts.items()}
    term_counts = {
        term: {name: token_count(tok, term) for name, tok in tokenizers.items()}
        for term in DOMAIN_TERMS
    }
    metrics = {
        "date": "2026-07-21",
        "experiment": "Published AI-agent-security ByteLevel BPE vs large tokenizers",
        "training_corpus": "data/processed/ai_agent_security_corpus.txt",
        "target_vocab_size": 2**13,
        "actual_vocab_size": len(tokenizers["AI-Agent-Security BPE"]),
        "tokenizers": names,
        "sample_sentences": dict(SAMPLE_SENTENCES),
        "sentence_token_counts": sentence_counts,
        "corpus_characters": len(corpus),
        "corpus_token_counts": corpus_counts,
        "characters_per_token": chars_per_token,
        "domain_term_token_counts": term_counts,
    }
    (OUTPUT_DIR / "hf_tokenizer_8192_comparison.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    sentence_rows = [
        [label, *[sentence_counts[label][name] for name in names]] for label, _ in SAMPLE_SENTENCES
    ]
    corpus_rows = [
        [name, f"{corpus_counts[name]:,}", chars_per_token[name]] for name in names
    ]
    term_rows = [[term, *[term_counts[term][name] for name in names]] for term in DOMAIN_TERMS]
    lines = [
        "## 21 July 2026 focused comparison",
        "",
        "### Sentence token counts",
        "",
        *markdown_table(["Sentence", *names], sentence_rows),
        "",
        "### Corpus compression",
        "",
        *markdown_table(["Tokenizer", "Total tokens", "Characters/token"], corpus_rows),
        "",
        "### Domain-term fragmentation",
        "",
        *markdown_table(["Term", *names], term_rows),
    ]
    (OUTPUT_DIR / "hf_tokenizer_8192_comparison.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    grouped_bars(
        [label for label, _ in SAMPLE_SENTENCES],
        {name: [sentence_counts[label][name] for label, _ in SAMPLE_SENTENCES] for name in names},
        "AI-Agent-Security BPE vs large tokenizers",
        "Token count (lower means more compression)",
        ASSETS_DIR / "hf_8192_token_count_by_sentence.png",
    )
    horizontal_bars(corpus_counts, ASSETS_DIR / "hf_8192_corpus_compression.png")
    grouped_bars(
        [f"T{i + 1}" for i in range(len(DOMAIN_TERMS))],
        {name: [term_counts[term][name] for term in DOMAIN_TERMS] for name in names},
        "AI-agent-security term fragmentation",
        "Token count per term",
        ASSETS_DIR / "hf_8192_domain_term_fragmentation.png",
    )

    print(f"Wrote focused benchmark for: {', '.join(names)}")


if __name__ == "__main__":
    main()
