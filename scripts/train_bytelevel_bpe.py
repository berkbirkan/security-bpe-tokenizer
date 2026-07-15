"""Train Hugging Face tokenizers ByteLevel BPE variants.

TR:
Bu dosya Hugging Face `tokenizers` kutuphanesiyle ByteLevel BPE egitir.
Bu yontem, egitim amacli manuel BPE scriptlerinden daha production-benzeri bir
tokenizer uretir: byte-level pre-tokenizer, byte-level decoder ve HF uyumlu
`tokenizer.json` ciktilari kullanilir.

EN:
This file trains ByteLevel BPE variants with the Hugging Face `tokenizers`
library. It is closer to production tokenizers than the manual educational BPE
scripts: it uses a byte-level pre-tokenizer, byte-level decoder, and HF-compatible
`tokenizer.json` outputs.

Run:
    python3 scripts/train_bytelevel_bpe.py
"""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer


ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "processed" / "ai_agent_security_corpus.txt"
OUTPUT_DIR = ROOT / "output"
TARGET_VOCAB_SIZES = [300, 1024, 3000]
MIN_FREQUENCY = 2
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]


def train_tokenizer(target_vocab_size: int) -> Tokenizer:
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = BpeTrainer(
        vocab_size=target_vocab_size,
        min_frequency=MIN_FREQUENCY,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train([str(CORPUS_PATH)], trainer)
    return tokenizer


def save_outputs(tokenizer: Tokenizer, target_vocab_size: int, sample_text: str) -> None:
    tokenizer_path = OUTPUT_DIR / f"bytelevel_agent_security_bpe_{target_vocab_size}.json"
    report_path = OUTPUT_DIR / f"bytelevel_sample_tokenization_{target_vocab_size}.txt"
    tokenizer.save(str(tokenizer_path))

    encoded = tokenizer.encode(sample_text, add_special_tokens=False)
    decoded = tokenizer.decode(encoded.ids, skip_special_tokens=True)
    metadata = {
        "type": "hf_tokenizers_bytelevel_bpe",
        "corpus": str(CORPUS_PATH.relative_to(ROOT)),
        "target_vocab_size": target_vocab_size,
        "actual_vocab_size": tokenizer.get_vocab_size(),
        "min_frequency": MIN_FREQUENCY,
        "special_tokens": SPECIAL_TOKENS,
        "sample_token_count": len(encoded.tokens),
        "sample_lossless": decoded == sample_text,
    }

    report = [
        "Metadata:",
        json.dumps(metadata, ensure_ascii=False, indent=2),
        "",
        "Sample text:",
        sample_text,
        "",
        "Tokens:",
        repr(encoded.tokens),
        "",
        "Token IDs:",
        repr(encoded.ids),
        "",
        "Decoded:",
        decoded,
    ]
    report_path.write_text("\n".join(report), encoding="utf-8")

    print(
        f"bytelevel vocab target={target_vocab_size} actual={tokenizer.get_vocab_size()} "
        f"sample_tokens={len(encoded.tokens)} tokenizer={tokenizer_path}"
    )


def main() -> None:
    if not CORPUS_PATH.exists():
        raise SystemExit(
            f"Corpus not found: {CORPUS_PATH}\n"
            "First run: python3 scripts/build_agent_security_corpus.py"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sample_text = (
        "Prompt injection attacks target tool-using LLM agents and autonomous "
        "coding agents."
    )

    for target_vocab_size in TARGET_VOCAB_SIZES:
        tokenizer = train_tokenizer(target_vocab_size)
        save_outputs(tokenizer, target_vocab_size, sample_text)


if __name__ == "__main__":
    main()
