"""Train a simple BPE tokenizer from scratch on the cybersecurity corpus.

TR:
Bu dosya projenin BPE algoritmasi bolumudur. Hazir tokenizer kutuphanesi
kullanmak yerine BPE'nin temel mantigini Python ile acik ve okunabilir sekilde
uygular.

EN:
This file is the BPE algorithm part of assignment 1. Instead of using a ready
tokenizer library, it implements the core BPE logic directly in plain Python.

This implementation follows the core BPE idea:
1. start with characters
2. count adjacent token pairs
3. merge the most frequent pair
4. repeat until the target vocabulary size is reached

Run from this folder:
    python3 scripts/train_bpe.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "processed" / "ai_agent_security_corpus.txt"
OUTPUT_DIR = ROOT / "output"

# TR: Bu hedef vocab boyutu egitim suresini kisa tutar ama BPE'nin anlamli
# parcalar ogrenmesini saglar.
# EN: This target vocab size keeps training fast while still allowing BPE to
# learn meaningful pieces.
TARGET_VOCAB_SIZES = [300, 1024, 3000]

# TR: Kelime sonu isareti. BPE'nin `attack` icindeki `k` ile kelime sonundaki
# `k` gibi durumlari ayirt etmesine yardim eder.
# EN: End-of-word marker. It helps BPE distinguish a character inside a word
# from the same character at the end of a word.
END_WORD = "</w>"


def pre_tokenize(text: str) -> list[str]:
    """Split text into words and punctuation while preserving useful symbols.

    TR:
    BPE egitiminden once metni kaba parcalara ayiriyoruz. Bu adim kelime ici
    harfleri korur, `prompt-injection` gibi tireli ifadeleri birlikte tutar ve
    noktalama isaretlerini ayri token adaylari yapar.

    EN:
    Before BPE training, we split text into coarse pieces. This keeps letters
    inside words, preserves hyphenated terms like `prompt-injection`, and treats
    punctuation as separate token candidates.
    """
    return re.findall(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*|[^\sA-Za-z0-9]", text)


def word_to_symbols(word: str) -> tuple[str, ...]:
    """Convert a word into initial BPE symbols.

    TR:
    BPE baslangicta kelimeleri karakterlerine ayirir. Sonuna `</w>` eklemek,
    kelime bitisini ogrenilebilir bir isaret haline getirir.

    EN:
    BPE starts by splitting words into characters. Adding `</w>` makes the word
    boundary an explicit learnable symbol.
    """
    return tuple(word) + (END_WORD,)


def get_pair_stats(vocab: Counter[tuple[str, ...]]) -> Counter[tuple[str, str]]:
    """Count all adjacent symbol pairs in the current vocabulary.

    TR:
    BPE'nin karar verdigi ana istatistik burasidir. Hangi iki sembol yan yana
    en cok geliyorsa, sonraki merge adiminda onlar birlestirilir.

    EN:
    This is the core statistic used by BPE. The most frequent adjacent pair is
    merged in the next training step.
    """
    pairs: Counter[tuple[str, str]] = Counter()
    for symbols, freq in vocab.items():
        for i in range(len(symbols) - 1):
            pairs[(symbols[i], symbols[i + 1])] += freq
    return pairs


def merge_pair(
    pair: tuple[str, str], vocab: Counter[tuple[str, ...]]
) -> Counter[tuple[str, ...]]:
    """Merge one selected pair everywhere it appears in the vocabulary.

    TR:
    Ornek: secilen pair `("t", "h")` ise `t h e </w>` dizisi
    `th e </w>` haline gelir. Bu islem butun vocabulary uzerinde uygulanir.

    EN:
    Example: if the selected pair is `("t", "h")`, the sequence
    `t h e </w>` becomes `th e </w>`. The same operation is applied across the
    whole vocabulary.
    """
    merged_vocab: Counter[tuple[str, ...]] = Counter()
    merged_token = "".join(pair)

    for symbols, freq in vocab.items():
        new_symbols: list[str] = []
        i = 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                new_symbols.append(merged_token)
                i += 2
            else:
                new_symbols.append(symbols[i])
                i += 1
        merged_vocab[tuple(new_symbols)] += freq

    return merged_vocab


class BPETokenizer:
    """Small tokenizer object holding learned merges and token IDs.

    TR:
    Bu sinif egitimden sonra iki temel isi yapar:
    - metni ogrenilen merge kurallarina gore tokenlara ayirir,
    - tokenlari integer ID'lere cevirir ve geri decode eder.

    EN:
    After training, this class does two main jobs:
    - splits text into tokens using the learned merge rules,
    - converts tokens to integer IDs and decodes IDs back to text.
    """

    def __init__(self, merges: list[tuple[str, str]], token_to_id: dict[str, int]):
        self.merges = merges
        self.token_to_id = token_to_id
        self.id_to_token = {idx: token for token, idx in token_to_id.items()}

    def encode_word(self, word: str) -> list[str]:
        """Apply learned BPE merges to a single word.

        TR:
        Egitimde hangi sirayla merge yapildiysa, encode sirasinda da ayni sira
        kullanilir. BPE'nin deterministik olmasini saglayan nokta budur.

        EN:
        Encoding applies merges in the same order learned during training. This
        ordering is what makes BPE deterministic.
        """
        symbols = list(word) + [END_WORD]
        for pair in self.merges:
            merged_token = "".join(pair)
            new_symbols: list[str] = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                    new_symbols.append(merged_token)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
        return [symbol for symbol in symbols if symbol != END_WORD]

    def encode_tokens(self, text: str) -> list[str]:
        """Encode text into readable BPE token strings.

        TR:
        Bu fonksiyon teslim raporu icin kullanislidir; cunku ID'ler yerine
        modelin hangi parcalari token olarak gordugunu gosterir.

        EN:
        This function is useful for the report because it shows readable token
        pieces instead of only numeric IDs.
        """
        tokens: list[str] = []
        for word in pre_tokenize(text):
            tokens.extend(self.encode_word(word))
        return tokens

    def encode(self, text: str) -> list[int]:
        """Encode text into integer token IDs.

        TR:
        Gercek tokenizer ciktilari genellikle bu sekildedir: her token bir
        sayisal ID ile temsil edilir.

        EN:
        Real tokenizer outputs usually look like this: each token is represented
        by a numeric ID.
        """
        return [self.token_to_id[token] for token in self.encode_tokens(text)]

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back into approximate text.

        TR:
        Bu basit egitim tokenizer'inda bosluklar tam kusursuz geri kurulmaz;
        `</w>` isareti bosluga cevrilir. Amac BPE mantigini gostermektir.

        EN:
        In this simple homework tokenizer, spacing is not reconstructed
        perfectly; the `</w>` marker becomes a space. The goal is to demonstrate
        the BPE mechanism.
        """
        text = "".join(self.id_to_token[idx] for idx in ids)
        return text.replace(END_WORD, " ")


def train(text: str, target_vocab_size: int) -> tuple[BPETokenizer, Counter[tuple[str, ...]]]:
    """Train BPE merges until the target vocabulary size is reached.

    TR:
    Egitim dongusu:
    1. corpus'u kaba tokenlara ayir,
    2. her kelimeyi karakterlere bol,
    3. en sik yan yana gelen sembol ciftini bul,
    4. bu cifti tek sembol haline getir,
    5. hedef vocabulary boyutuna ulasana kadar tekrarla.

    EN:
    Training loop:
    1. pre-tokenize the corpus,
    2. split each word into characters,
    3. find the most frequent adjacent symbol pair,
    4. merge that pair into one symbol,
    5. repeat until the target vocabulary size is reached.
    """
    words = pre_tokenize(text)
    vocab: Counter[tuple[str, ...]] = Counter(word_to_symbols(word) for word in words)
    tokens = set(symbol for symbols in vocab for symbol in symbols)
    merges: list[tuple[str, str]] = []

    while len(tokens) < target_vocab_size:
        pair_stats = get_pair_stats(vocab)
        if not pair_stats:
            break

        best_pair, best_count = pair_stats.most_common(1)[0]

        # TR: Bir pair sadece bir kez geciyorsa onu merge etmek genellestirme
        # acisindan faydali degildir; donguyu burada bitiriyoruz.
        # EN: If a pair occurs only once, merging it does not generalize well;
        # we stop the loop at that point.
        if best_count < 2:
            break

        merges.append(best_pair)
        vocab = merge_pair(best_pair, vocab)
        tokens = set(symbol for symbols in vocab for symbol in symbols)

    token_to_id = {token: idx for idx, token in enumerate(sorted(tokens))}
    return BPETokenizer(merges, token_to_id), vocab


def save_tokenizer_outputs(
    tokenizer: BPETokenizer,
    final_vocab: Counter[tuple[str, ...]],
    target_vocab_size: int,
    sample_text: str,
) -> None:
    sample_tokens = tokenizer.encode_tokens(sample_text)
    sample_ids = tokenizer.encode(sample_text)
    decoded = tokenizer.decode(sample_ids)

    tokenizer_json = {
        "corpus": str(CORPUS_PATH.relative_to(ROOT)),
        "target_vocab_size": target_vocab_size,
        "actual_vocab_size": len(tokenizer.token_to_id),
        "end_word_token": END_WORD,
        "merges": tokenizer.merges,
        "token_to_id": tokenizer.token_to_id,
    }

    if target_vocab_size == 300:
        tokenizer_path = OUTPUT_DIR / "cyber_bpe_tokenizer.json"
        sample_path = OUTPUT_DIR / "sample_tokenization.txt"
    else:
        tokenizer_path = OUTPUT_DIR / f"agent_security_bpe_{target_vocab_size}.json"
        sample_path = OUTPUT_DIR / f"sample_tokenization_{target_vocab_size}.txt"

    tokenizer_path.write_text(
        json.dumps(tokenizer_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    most_common_words = final_vocab.most_common(30)
    report = [
        "Sample text:",
        sample_text,
        "",
        "Tokens:",
        repr(sample_tokens),
        "",
        "Token IDs:",
        repr(sample_ids),
        "",
        "Decoded:",
        decoded,
        "",
        "First 40 merges:",
        repr(tokenizer.merges[:40]),
        "",
        "Most common final symbol sequences:",
        repr(most_common_words),
    ]
    sample_path.write_text("\n".join(report), encoding="utf-8")

    # TR: 300 vocab dosyasi geriye donuk uyumluluk icin eski adla kalir.
    # EN: The 300-vocab file keeps the original name for backward compatibility.
    alias_path = OUTPUT_DIR / f"agent_security_bpe_{target_vocab_size}.json"
    if alias_path != tokenizer_path:
        alias_path.write_text(
            json.dumps(tokenizer_json, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print(
        f"vocab target={target_vocab_size} actual={len(tokenizer.token_to_id)} "
        f"merges={len(tokenizer.merges)} tokenizer={tokenizer_path}"
    )


def main() -> None:
    """Train the tokenizer and write inspectable outputs.

    TR:
    Bu fonksiyon sadece tokenizer JSON'u uretmez; ayni zamanda raporda
    kullanabilecegimiz ornek tokenization dosyasini da yazar.

    EN:
    This function does not only write the tokenizer JSON; it also writes a sample
    tokenization report that can be used in the homework explanation.
    """
    if not CORPUS_PATH.exists():
        raise SystemExit(
            f"Corpus not found: {CORPUS_PATH}\n"
            "First run: python3 scripts/scrape_arxiv_cs_cr.py"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = CORPUS_PATH.read_text(encoding="utf-8")
    # TR: Ornek cumle siber guvenlik alanindan secildi; BPE'nin domain'e ozgu
    # parcalari nasil ayirdigini gormek icin kullanilir.
    # EN: The sample sentence is from the cybersecurity domain; it helps show
    # how BPE segments domain-specific terms.
    sample_text = (
        "Prompt injection attacks target tool-using LLM agents and autonomous "
        "coding agents."
    )

    for target_vocab_size in TARGET_VOCAB_SIZES:
        tokenizer, final_vocab = train(text, target_vocab_size)
        save_tokenizer_outputs(tokenizer, final_vocab, target_vocab_size, sample_text)


if __name__ == "__main__":
    main()
