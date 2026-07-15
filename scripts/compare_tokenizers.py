"""Compare AI-agent-security BPE variants with Hugging Face tokenizers.

TR:
Bu script iki soruyu gorsellestirir:
1. BPE vocab size buyudukce token sayisi nasil degisir?
2. Dar AI-agent-security corpus'unda egitilen tokenizerlar Qwen/Gemma/DeepSeek
   ve SecureBERT gibi gercek tokenizerlarla nasil karsilastirilir?

EN:
This script visualizes two questions:
1. How does token count change as BPE vocab size grows?
2. How do tokenizers trained on a narrow AI-agent-security corpus compare with
   real Qwen/Gemma/DeepSeek and SecureBERT tokenizers?

Run:
    python3 scripts/compare_tokenizers.py
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from transformers import AutoTokenizer
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "processed" / "ai_agent_security_corpus.txt"
OUTPUT_DIR = ROOT / "output"
ASSETS_DIR = ROOT / "assets"
MPL_CACHE_DIR = ROOT / ".cache" / "matplotlib"
END_WORD = "</w>"

os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CUSTOM_TOKENIZER_PATHS = [
    ROOT / "output" / "agent_security_bpe_300.json",
    ROOT / "output" / "agent_security_bpe_1024.json",
    ROOT / "output" / "agent_security_bpe_3000.json",
]
HF_STYLE_TOKENIZER_PATHS = [
    ROOT / "output" / "hf_style_agent_security_bpe_300.json",
    ROOT / "output" / "hf_style_agent_security_bpe_1024.json",
    ROOT / "output" / "hf_style_agent_security_bpe_3000.json",
]
BYTELEVEL_TOKENIZER_PATHS = [
    ROOT / "output" / "bytelevel_agent_security_bpe_300.json",
    ROOT / "output" / "bytelevel_agent_security_bpe_1024.json",
    ROOT / "output" / "bytelevel_agent_security_bpe_3000.json",
]

SAMPLE_SENTENCES = [
    (
        "S1",
        "Prompt injection attacks target tool-using LLM agents and autonomous coding agents.",
    ),
    (
        "S2",
        "Agent red-teaming reveals vulnerabilities in skill recommendation systems.",
    ),
    (
        "S3",
        "Security guardrails reduce prompt injection risks in AI agent workflows.",
    ),
    (
        "S4",
        "Secret scanner agents extract credentials and access context from unstructured documents.",
    ),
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

HF_TOKENIZERS = [
    {
        "name": "Qwen2.5",
        "model_id": "Qwen/Qwen2.5-0.5B",
        "trust_remote_code": False,
    },
    {
        "name": "Gemma 2",
        "model_id": "unsloth/gemma-2-2b",
        "trust_remote_code": False,
        "note": (
            "Official google/gemma-2-2b is gated; this open repository uses a "
            "Gemma-compatible tokenizer."
        ),
    },
    {
        "name": "DeepSeek-V3",
        "model_id": "deepseek-ai/DeepSeek-V3",
        "trust_remote_code": True,
    },
    {
        "name": "SecureBERT",
        "model_id": "ehsanaghaei/SecureBERT",
        "trust_remote_code": False,
    },
]


class ComparableTokenizer(Protocol):
    name: str

    def token_count(self, text: str) -> int:
        ...

    def tokens(self, text: str) -> list[str]:
        ...


def pre_tokenize(text: str) -> list[str]:
    import re

    return re.findall(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*|[^\sA-Za-z0-9]", text)


@dataclass
class CustomBPETokenizer:
    name: str
    merges: list[tuple[str, str]]
    vocab_size: int

    @classmethod
    def from_json(cls, path: Path) -> "CustomBPETokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        merges = [tuple(pair) for pair in data["merges"]]
        vocab_size = int(data["actual_vocab_size"])
        return cls(name=f"AgentSec BPE ({vocab_size})", merges=merges, vocab_size=vocab_size)

    def encode_word(self, word: str) -> list[str]:
        symbols = list(word) + [END_WORD]
        for pair in self.merges:
            merged = "".join(pair)
            new_symbols: list[str] = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                    new_symbols.append(merged)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
        return [symbol for symbol in symbols if symbol != END_WORD]

    def tokens(self, text: str) -> list[str]:
        pieces: list[str] = []
        for word in pre_tokenize(text):
            pieces.extend(self.encode_word(word))
        return pieces

    def token_count(self, text: str) -> int:
        return len(self.tokens(text))


@dataclass
class HFComparableTokenizer:
    name: str
    model_id: str
    tokenizer: object

    def tokens(self, text: str) -> list[str]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return [display_token(token) for token in self.tokenizer.convert_ids_to_tokens(ids)]

    def token_count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))


def display_token(token: str) -> str:
    return token.replace("Ġ", "▁")


@dataclass
class HFStyleEducationalBPETokenizer:
    name: str
    merges: list[tuple[tuple[str, str], str]]
    token_to_id: dict[str, int]
    vocab_size: int
    pre_tokenizer: object

    @classmethod
    def from_json(cls, path: Path) -> "HFStyleEducationalBPETokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        merges = [((item[0], item[1]), item[2]) for item in data["merges"]]
        vocab_size = int(data["actual_vocab_size"])
        gpt2 = AutoTokenizer.from_pretrained("gpt2")
        return cls(
            name=f"HF-style BPE ({vocab_size})",
            merges=merges,
            token_to_id=data["token_to_id"],
            vocab_size=vocab_size,
            pre_tokenizer=gpt2.backend_tokenizer.pre_tokenizer,
        )

    def tokens(self, text: str) -> list[str]:
        pre_tokenized = [word for word, _offset in self.pre_tokenizer.pre_tokenize_str(text)]
        splits = [[char for char in word] for word in pre_tokenized]

        for (a, b), merge in self.merges:
            for idx, split in enumerate(splits):
                new_split: list[str] = []
                i = 0
                while i < len(split):
                    if i < len(split) - 1 and split[i] == a and split[i + 1] == b:
                        new_split.append(merge)
                        i += 2
                    else:
                        new_split.append(split[i])
                        i += 1
                splits[idx] = new_split

        return [display_token(token) for split in splits for token in split]

    def token_count(self, text: str) -> int:
        return len(self.tokens(text))


@dataclass
class ByteLevelBPETokenizer:
    name: str
    tokenizer: Tokenizer
    vocab_size: int

    @classmethod
    def from_json(cls, path: Path) -> "ByteLevelBPETokenizer":
        tokenizer = Tokenizer.from_file(str(path))
        vocab_size = tokenizer.get_vocab_size()
        return cls(name=f"ByteLevel BPE ({vocab_size})", tokenizer=tokenizer, vocab_size=vocab_size)

    def tokens(self, text: str) -> list[str]:
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        return [display_token(token) for token in encoded.tokens]

    def token_count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).tokens)


def require_inputs() -> None:
    missing = [
        path
        for path in [
            CORPUS_PATH,
            *CUSTOM_TOKENIZER_PATHS,
            *HF_STYLE_TOKENIZER_PATHS,
            *BYTELEVEL_TOKENIZER_PATHS,
        ]
        if not path.exists()
    ]
    if missing:
        joined = "\n".join(f"- {path}" for path in missing)
        raise SystemExit(
            "Required input file(s) are missing:\n"
            f"{joined}\n\n"
            "Run these first:\n"
            "  python3 scripts/build_agent_security_corpus.py\n"
            "  python3 scripts/train_bpe.py\n"
            "  python3 scripts/train_hf_style_bpe.py\n"
            "  python3 scripts/train_bytelevel_bpe.py"
        )


def load_tokenizers() -> tuple[
    list[CustomBPETokenizer],
    list[HFStyleEducationalBPETokenizer],
    list[ByteLevelBPETokenizer],
    list[HFComparableTokenizer],
]:
    custom = [CustomBPETokenizer.from_json(path) for path in CUSTOM_TOKENIZER_PATHS]
    hf_style = [HFStyleEducationalBPETokenizer.from_json(path) for path in HF_STYLE_TOKENIZER_PATHS]
    bytelevel = [ByteLevelBPETokenizer.from_json(path) for path in BYTELEVEL_TOKENIZER_PATHS]
    hf: list[HFComparableTokenizer] = []
    failures: list[str] = []

    for spec in HF_TOKENIZERS:
        if spec.get("note"):
            print(f"Note for {spec['name']}: {spec['note']}")
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                spec["model_id"],
                trust_remote_code=spec["trust_remote_code"],
            )
            hf.append(
                HFComparableTokenizer(
                    name=spec["name"],
                    model_id=spec["model_id"],
                    tokenizer=tokenizer,
                )
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{spec['name']} ({spec['model_id']}): {exc}")

    if failures:
        raise SystemExit("Could not load all comparison tokenizers.\n\n" + "\n\n".join(failures))

    return custom, hf_style, bytelevel, hf


def count_corpus_tokens(tokenizer: ComparableTokenizer, corpus: str) -> int:
    chunks = [chunk for chunk in corpus.split("\n\n") if chunk.strip()]
    return sum(tokenizer.token_count(chunk) for chunk in chunks)


def build_metrics(
    custom_tokenizers: list[CustomBPETokenizer],
    hf_style_tokenizers: list[HFStyleEducationalBPETokenizer],
    bytelevel_tokenizers: list[ByteLevelBPETokenizer],
    hf_tokenizers: list[HFComparableTokenizer],
    corpus: str,
) -> dict[str, object]:
    all_tokenizers: list[ComparableTokenizer] = [
        *custom_tokenizers,
        *hf_style_tokenizers,
        *bytelevel_tokenizers,
        *hf_tokenizers,
    ]
    production_comparison_tokenizers: list[ComparableTokenizer] = [
        custom_tokenizers[-1],
        hf_style_tokenizers[-1],
        bytelevel_tokenizers[-1],
        *hf_tokenizers,
    ]
    algorithm_comparison_tokenizers: list[ComparableTokenizer] = [
        custom_tokenizers[-1],
        hf_style_tokenizers[-1],
        bytelevel_tokenizers[-1],
    ]

    sentence_counts = {
        label: {tok.name: tok.token_count(text) for tok in all_tokenizers}
        for label, text in SAMPLE_SENTENCES
    }
    corpus_counts = {tok.name: count_corpus_tokens(tok, corpus) for tok in all_tokenizers}
    chars_per_token = {
        name: round(len(corpus) / count, 3) for name, count in corpus_counts.items()
    }
    term_counts = {
        term: {tok.name: tok.token_count(term) for tok in all_tokenizers}
        for term in DOMAIN_TERMS
    }
    sample_text = SAMPLE_SENTENCES[0][1]
    sample_tokens = {tok.name: tok.tokens(sample_text) for tok in production_comparison_tokenizers}
    algorithm_sample_tokens = {
        tok.name: tok.tokens(sample_text) for tok in algorithm_comparison_tokenizers
    }

    return {
        "experiment": "AI agent security tokenizer comparison",
        "sample_sentences": dict(SAMPLE_SENTENCES),
        "domain_terms": DOMAIN_TERMS,
        "custom_tokenizers": [tok.name for tok in custom_tokenizers],
        "hf_style_tokenizers": [tok.name for tok in hf_style_tokenizers],
        "bytelevel_tokenizers": [tok.name for tok in bytelevel_tokenizers],
        "hf_tokenizers": [tok.name for tok in hf_tokenizers],
        "comparison_tokenizers": [tok.name for tok in production_comparison_tokenizers],
        "algorithm_comparison_tokenizers": [tok.name for tok in algorithm_comparison_tokenizers],
        "sentence_token_counts": sentence_counts,
        "corpus_characters": len(corpus),
        "corpus_token_counts": corpus_counts,
        "characters_per_token": chars_per_token,
        "domain_term_token_counts": term_counts,
        "sample_segmentation": {
            "text": sample_text,
            "tokens": sample_tokens,
        },
        "algorithm_sample_segmentation": {
            "text": sample_text,
            "tokens": algorithm_sample_tokens,
        },
    }


def plot_grouped_bars(
    labels: list[str],
    series: dict[str, list[float]],
    title: str,
    ylabel: str,
    output_path: Path,
    ncols: int = 3,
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
    ax.set_xticklabels(labels, rotation=0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncols=ncols, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_horizontal_bars(values: dict[str, float], title: str, xlabel: str, output_path: Path) -> None:
    names = list(values.keys())
    vals = [values[name] for name in names]
    fig, ax = plt.subplots(figsize=(11, 5.8))
    bars = ax.barh(names, vals)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, vals, strict=True):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {val:,.2f}", va="center")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_segmentation(sample_tokens: dict[str, list[str]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.axis("off")
    ax.set_title("AI-agent-security sentence: tokenizer segmentation", fontsize=14, fontweight="bold")

    y = 0.92
    colors = ["#d8ecff", "#e7f6df", "#fff1c7", "#f6ddff", "#ffe1d8"]
    for index, (name, tokens) in enumerate(sample_tokens.items()):
        token_preview = "  ".join(tokens[:40])
        if len(tokens) > 40:
            token_preview += "  ..."
        wrapped = textwrap.wrap(token_preview, width=120)
        ax.text(0.02, y, f"{name} ({len(tokens)} tokens)", fontsize=11, fontweight="bold", va="top")
        y -= 0.045
        ax.text(
            0.04,
            y,
            "\n".join(wrapped),
            fontsize=9,
            family="monospace",
            va="top",
            bbox={
                "boxstyle": "round,pad=0.45",
                "facecolor": colors[index % len(colors)],
                "edgecolor": "#9aa4b2",
                "linewidth": 0.8,
            },
        )
        y -= 0.115 + 0.035 * max(0, len(wrapped) - 1)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def create_charts(metrics: dict[str, object]) -> None:
    sentence_counts: dict[str, dict[str, int]] = metrics["sentence_token_counts"]  # type: ignore[assignment]
    corpus_counts: dict[str, int] = metrics["corpus_token_counts"]  # type: ignore[assignment]
    term_counts: dict[str, dict[str, int]] = metrics["domain_term_token_counts"]  # type: ignore[assignment]
    custom_names: list[str] = metrics["custom_tokenizers"]  # type: ignore[assignment]
    hf_style_names: list[str] = metrics["hf_style_tokenizers"]  # type: ignore[assignment]
    bytelevel_names: list[str] = metrics["bytelevel_tokenizers"]  # type: ignore[assignment]
    comparison_names: list[str] = metrics["comparison_tokenizers"]  # type: ignore[assignment]
    algorithm_names: list[str] = metrics["algorithm_comparison_tokenizers"]  # type: ignore[assignment]
    sample_segmentation: dict[str, object] = metrics["sample_segmentation"]  # type: ignore[assignment]
    algorithm_sample_segmentation: dict[str, object] = metrics["algorithm_sample_segmentation"]  # type: ignore[assignment]

    sentence_labels = list(sentence_counts.keys())

    vocab_series = {
        name: [sentence_counts[label][name] for label in sentence_labels] for name in custom_names
    }
    plot_grouped_bars(
        sentence_labels,
        vocab_series,
        "AgentSec BPE vocab-size effect",
        "Token count (lower means more compression)",
        ASSETS_DIR / "vocab_size_effect.png",
        ncols=3,
    )

    algorithm_series = {
        name: [sentence_counts[label][name] for label in sentence_labels] for name in algorithm_names
    }
    plot_grouped_bars(
        sentence_labels,
        algorithm_series,
        "Educational BPE variants on AI-agent-security text",
        "Token count (lower means more compression)",
        ASSETS_DIR / "bpe_algorithm_comparison.png",
        ncols=2,
    )

    comparison_series = {
        name: [sentence_counts[label][name] for label in sentence_labels] for name in comparison_names
    }
    plot_grouped_bars(
        sentence_labels,
        comparison_series,
        "AgentSec BPE vs production tokenizers",
        "Token count (lower means more compression)",
        ASSETS_DIR / "token_count_by_sentence.png",
        ncols=3,
    )

    plot_horizontal_bars(
        {
            name: corpus_counts[name]
            for name in [
                *custom_names,
                *hf_style_names,
                *bytelevel_names,
                *metrics["hf_tokenizers"],
            ]  # type: ignore[index]
        },
        "AI-agent-security corpus token count",
        "Total tokens (lower means more compression)",
        ASSETS_DIR / "corpus_compression_comparison.png",
    )

    term_labels = DOMAIN_TERMS
    term_series = {
        name: [term_counts[term][name] for term in term_labels] for name in comparison_names
    }
    plot_grouped_bars(
        [f"T{i + 1}" for i in range(len(term_labels))],
        term_series,
        "AI-agent-security term fragmentation",
        "Token count per term",
        ASSETS_DIR / "domain_term_fragmentation.png",
        ncols=3,
    )

    plot_segmentation(
        sample_segmentation["tokens"],  # type: ignore[arg-type,index]
        ASSETS_DIR / "sample_segmentation_comparison.png",
    )
    plot_segmentation(
        algorithm_sample_segmentation["tokens"],  # type: ignore[arg-type,index]
        ASSETS_DIR / "bpe_algorithm_segmentation.png",
    )


def write_markdown_summary(metrics: dict[str, object]) -> None:
    all_names: list[str] = [
        *metrics["custom_tokenizers"],
        *metrics["hf_style_tokenizers"],
        *metrics["bytelevel_tokenizers"],
        *metrics["hf_tokenizers"],
    ]  # type: ignore[list-item]
    comparison_names: list[str] = metrics["comparison_tokenizers"]  # type: ignore[assignment]
    algorithm_names: list[str] = metrics["algorithm_comparison_tokenizers"]  # type: ignore[assignment]
    sentence_counts: dict[str, dict[str, int]] = metrics["sentence_token_counts"]  # type: ignore[assignment]
    corpus_counts: dict[str, int] = metrics["corpus_token_counts"]  # type: ignore[assignment]
    chars_per_token: dict[str, float] = metrics["characters_per_token"]  # type: ignore[assignment]
    term_counts: dict[str, dict[str, int]] = metrics["domain_term_token_counts"]  # type: ignore[assignment]

    lines = [
        "## Tokenizer Comparison Summary",
        "",
        "### Sentence token counts",
        "",
        "| Sentence | " + " | ".join(all_names) + " |",
        "|---|" + "|".join(["---:"] * len(all_names)) + "|",
    ]
    for label, counts in sentence_counts.items():
        lines.append("| " + label + " | " + " | ".join(str(counts[name]) for name in all_names) + " |")

    lines.extend(
        [
            "",
            "### Educational BPE algorithm comparison",
            "",
            "| Sentence | " + " | ".join(algorithm_names) + " |",
            "|---|" + "|".join(["---:"] * len(algorithm_names)) + "|",
        ]
    )
    for label, counts in sentence_counts.items():
        lines.append("| " + label + " | " + " | ".join(str(counts[name]) for name in algorithm_names) + " |")

    lines.extend(["", "### Corpus compression", "", "| Tokenizer | Total tokens | Characters/token |", "|---|---:|---:|"])
    for name in all_names:
        lines.append(f"| {name} | {corpus_counts[name]:,} | {chars_per_token[name]} |")

    lines.extend(
        [
            "",
            "### Domain term fragmentation (AgentSec BPE 3000 vs production tokenizers)",
            "",
            "| Term | " + " | ".join(comparison_names) + " |",
            "|---|" + "|".join(["---:"] * len(comparison_names)) + "|",
        ]
    )
    for term, counts in term_counts.items():
        lines.append("| " + term + " | " + " | ".join(str(counts[name]) for name in comparison_names) + " |")

    (OUTPUT_DIR / "tokenizer_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    require_inputs()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    corpus = CORPUS_PATH.read_text(encoding="utf-8")
    custom_tokenizers, hf_style_tokenizers, bytelevel_tokenizers, hf_tokenizers = load_tokenizers()
    metrics = build_metrics(
        custom_tokenizers,
        hf_style_tokenizers,
        bytelevel_tokenizers,
        hf_tokenizers,
        corpus,
    )

    create_charts(metrics)
    write_markdown_summary(metrics)
    (OUTPUT_DIR / "tokenizer_comparison.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Loaded tokenizers:")
    for tokenizer in [*custom_tokenizers, *hf_style_tokenizers, *bytelevel_tokenizers, *hf_tokenizers]:
        print(f"- {tokenizer.name}")
    print(f"Comparison JSON: {OUTPUT_DIR / 'tokenizer_comparison.json'}")
    print(f"Comparison Markdown: {OUTPUT_DIR / 'tokenizer_comparison.md'}")
    print(f"Charts: {ASSETS_DIR}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted.")
