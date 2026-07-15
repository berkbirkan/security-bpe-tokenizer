"""Train a Hugging Face course-style educational BPE tokenizer.

TR:
Bu dosya Hugging Face LLM Course Chapter 6.5'teki eğitim amaçlı BPE akışını
aynı proje içinde dener. Mevcut `train_bpe.py` kelime sonu `</w>` yaklaşımını
kullanırken, bu script GPT-2 pre-tokenizer mantığına yakın şekilde kelime başı
boşluklarını `Ġ` sembolüyle korur.

EN:
This file follows the educational BPE flow from Hugging Face LLM Course Chapter
6.5. While `train_bpe.py` uses an end-of-word `</w>` marker, this script keeps
word-leading spaces with the GPT-2-style `Ġ` marker.

Run:
    python3 scripts/train_hf_style_bpe.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "processed" / "ai_agent_security_corpus.txt"
OUTPUT_DIR = ROOT / "output"
TARGET_VOCAB_SIZES = [300, 1024, 3000]
SPECIAL_TOKENS = ["<|endoftext|>"]


def get_gpt2_pre_tokenizer():
    """Load GPT-2 only to reuse its pre-tokenizer, not model weights."""
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    return tokenizer.backend_tokenizer.pre_tokenizer


def build_word_freqs(text: str) -> Counter[str]:
    pre_tokenizer = get_gpt2_pre_tokenizer()
    word_freqs: Counter[str] = Counter()
    for paragraph in text.splitlines():
        if not paragraph.strip():
            continue
        words_with_offsets = pre_tokenizer.pre_tokenize_str(paragraph)
        for word, _offset in words_with_offsets:
            word_freqs[word] += 1
    return word_freqs


def compute_pair_freqs(
    splits: dict[str, list[str]], word_freqs: Counter[str]
) -> Counter[tuple[str, str]]:
    pair_freqs: Counter[tuple[str, str]] = Counter()
    for word, freq in word_freqs.items():
        split = splits[word]
        for i in range(len(split) - 1):
            pair_freqs[(split[i], split[i + 1])] += freq
    return pair_freqs


def merge_pair(a: str, b: str, splits: dict[str, list[str]]) -> dict[str, list[str]]:
    for word, split in splits.items():
        if len(split) == 1:
            continue
        new_split: list[str] = []
        i = 0
        while i < len(split):
            if i < len(split) - 1 and split[i] == a and split[i + 1] == b:
                new_split.append(a + b)
                i += 2
            else:
                new_split.append(split[i])
                i += 1
        splits[word] = new_split
    return splits


class HFStyleBPETokenizer:
    def __init__(self, merges: dict[tuple[str, str], str], token_to_id: dict[str, int]):
        self.merges = merges
        self.token_to_id = token_to_id
        self.id_to_token = {idx: token for token, idx in token_to_id.items()}
        self.pre_tokenizer = get_gpt2_pre_tokenizer()

    def encode_tokens(self, text: str) -> list[str]:
        pre_tokenized = [word for word, _offset in self.pre_tokenizer.pre_tokenize_str(text)]
        splits = [[char for char in word] for word in pre_tokenized]

        for (a, b), merge in self.merges.items():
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

        return [token for split in splits for token in split]

    def encode(self, text: str) -> list[int]:
        return [self.token_to_id[token] for token in self.encode_tokens(text)]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.id_to_token[idx] for idx in ids).replace("Ġ", " ")


def train(text: str, target_vocab_size: int) -> tuple[HFStyleBPETokenizer, dict[str, list[str]]]:
    word_freqs = build_word_freqs(text)
    alphabet = sorted({char for word in word_freqs for char in word})
    vocab = SPECIAL_TOKENS + alphabet.copy()
    splits = {word: [char for char in word] for word in word_freqs}
    merges: dict[tuple[str, str], str] = {}

    while len(vocab) < target_vocab_size:
        pair_freqs = compute_pair_freqs(splits, word_freqs)
        if not pair_freqs:
            break

        best_pair, best_count = pair_freqs.most_common(1)[0]
        if best_count < 2:
            break

        merge = best_pair[0] + best_pair[1]
        splits = merge_pair(best_pair[0], best_pair[1], splits)
        merges[best_pair] = merge
        vocab.append(merge)

    token_to_id = {token: idx for idx, token in enumerate(vocab)}
    return HFStyleBPETokenizer(merges, token_to_id), splits


def save_outputs(
    tokenizer: HFStyleBPETokenizer,
    final_splits: dict[str, list[str]],
    target_vocab_size: int,
    sample_text: str,
) -> None:
    tokens = tokenizer.encode_tokens(sample_text)
    ids = tokenizer.encode(sample_text)
    decoded = tokenizer.decode(ids)

    data = {
        "type": "hf_course_style_educational_bpe",
        "corpus": str(CORPUS_PATH.relative_to(ROOT)),
        "target_vocab_size": target_vocab_size,
        "actual_vocab_size": len(tokenizer.token_to_id),
        "special_tokens": SPECIAL_TOKENS,
        "space_marker": "Ġ",
        "merges": [[a, b, merge] for (a, b), merge in tokenizer.merges.items()],
        "token_to_id": tokenizer.token_to_id,
    }

    tokenizer_path = OUTPUT_DIR / f"hf_style_agent_security_bpe_{target_vocab_size}.json"
    report_path = OUTPUT_DIR / f"hf_style_sample_tokenization_{target_vocab_size}.txt"
    tokenizer_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    common_splits = sorted(final_splits.items(), key=lambda item: len("".join(item[1])), reverse=True)[:30]
    report = [
        "Sample text:",
        sample_text,
        "",
        "Tokens:",
        repr(tokens),
        "",
        "Token IDs:",
        repr(ids),
        "",
        "Decoded:",
        decoded,
        "",
        "First 40 merges:",
        repr(list(tokenizer.merges.items())[:40]),
        "",
        "Long final split examples:",
        repr(common_splits),
    ]
    report_path.write_text("\n".join(report), encoding="utf-8")

    print(
        f"hf-style vocab target={target_vocab_size} actual={len(tokenizer.token_to_id)} "
        f"merges={len(tokenizer.merges)} tokenizer={tokenizer_path}"
    )


def main() -> None:
    if not CORPUS_PATH.exists():
        raise SystemExit(
            f"Corpus not found: {CORPUS_PATH}\n"
            "First run: python3 scripts/build_agent_security_corpus.py"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = CORPUS_PATH.read_text(encoding="utf-8")
    sample_text = (
        "Prompt injection attacks target tool-using LLM agents and autonomous "
        "coding agents."
    )

    for target_vocab_size in TARGET_VOCAB_SIZES:
        tokenizer, final_splits = train(text, target_vocab_size)
        save_outputs(tokenizer, final_splits, target_vocab_size, sample_text)


if __name__ == "__main__":
    main()
