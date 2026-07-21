# 21 Temmuz 2026 Güncellemesi — Hugging Face AI-Agent-Security Tokenizer

Bu güncellemede yalnızca `scripts/train_hf_tokenizer.py` içindeki üretim akışıyla
eğitilen ve Hugging Face Hub'a yüklenen
[`berkbirkan/aiagent-security-bpe-tokenizer`](https://huggingface.co/berkbirkan/aiagent-security-bpe-tokenizer)
değerlendirildi. Önceki eğitim amaçlı BPE implementasyonları ve vocabulary-size
varyantları bu yeni deneye dahil edilmedi; eski deneyler aşağıda aynen korunmaktadır.

Yeni tokenizer, `data/processed/ai_agent_security_corpus.txt` üzerinde Hugging
Face `tokenizers` kütüphanesinin ByteLevel BPE modeliyle eğitildi ve
`PreTrainedTokenizerFast` olarak paketlendi. Hedef vocabulary büyüklüğü
`2**13 = 8192` olarak verildi. Corpus'ta frekansı yeterli başka merge kalmadığı
için ortaya çıkan gerçek vocabulary büyüklüğü `7027` oldu.

| Özellik | Değer |
|---|---|
| Güncelleme tarihi | 21 Temmuz 2026 |
| Hub tokenizer | `berkbirkan/aiagent-security-bpe-tokenizer` |
| Eğitim corpus'u | `data/processed/ai_agent_security_corpus.txt` |
| Algoritma | Hugging Face ByteLevel BPE |
| Hedef vocabulary | 8192 |
| Gerçek vocabulary | 7027 |
| Özel tokenlar | `<unk>`, `<pad>`, `<bos>`, `<eos>` |
| Karşılaştırılan tokenizerlar | Qwen2.5, Gemma 2, DeepSeek-V3, SecureBERT |

Kullanım:

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "berkbirkan/aiagent-security-bpe-tokenizer"
)
encoded = tokenizer("Prompt injection attacks target tool-using LLM agents.")
print(encoded["input_ids"])
print(tokenizer.convert_ids_to_tokens(encoded["input_ids"]))
```

## Büyük Tokenizerlarla Odaklı Karşılaştırma

Karşılaştırmada bütün tokenizerlar aynı dört cümlede, aynı 12 domain teriminde
ve AI-agent-security corpus'unun tamamında özel token eklenmeden ölçüldü. Burada
vocabulary boyutlarının eşit olmadığı unutulmamalıdır; deney, tokenizerların
aynı metni pratikte kaç parçaya ayırdığını gösterir.

Benchmark cümleleri aşağıdaki eski deneylerde kullanılan cümlelerle aynıdır.

![21 July 2026 sentence comparison](assets/hf_8192_token_count_by_sentence.png)

| Sentence | AI-Agent-Security BPE | Qwen2.5 | Gemma 2 | DeepSeek-V3 | SecureBERT |
|---|---:|---:|---:|---:|---:|
| S1 | 16 | 14 | 15 | 15 | 17 |
| S2 | 11 | 11 | 12 | 11 | 12 |
| S3 | 11 | 12 | 12 | 12 | 13 |
| S4 | 13 | 13 | 12 | 12 | 12 |

AI-Agent-Security BPE, S2 ve S3'te büyük tokenizerlarla aynı seviyede veya daha
az token üretirken S1'de Qwen2.5, Gemma 2 ve DeepSeek-V3'ten daha fazla token
üretti. Bu sonuç, dar domain eğitiminin her örnekte otomatik olarak üstünlük
sağlamadığını gösterir.

### Full Corpus Sıkıştırma

![21 July 2026 corpus comparison](assets/hf_8192_corpus_compression.png)

| Tokenizer | Toplam token | Characters/token |
|---|---:|---:|
| AI-Agent-Security BPE | 15,103 | 5.676 |
| Qwen2.5 | 16,522 | 5.188 |
| Gemma 2 | 16,521 | 5.189 |
| DeepSeek-V3 | 16,093 | 5.327 |
| SecureBERT | 16,027 | 5.349 |

Kendi eğitim corpus'unda AI-Agent-Security BPE en düşük toplam token sayısını
üretti. Bu beklenen ve domain uyumuyla açıklanabilen bir sonuçtur; farklı veya
genel amaçlı corpuslarda aynı sıralamayı garanti etmez.

### Domain Terimlerinin Parçalanması

![21 July 2026 domain-term comparison](assets/hf_8192_domain_term_fragmentation.png)

| Term | AI-Agent-Security BPE | Qwen2.5 | Gemma 2 | DeepSeek-V3 | SecureBERT |
|---|---:|---:|---:|---:|---:|
| prompt injection | 4 | 2 | 2 | 3 | 3 |
| LLM agents | 2 | 3 | 3 | 3 | 3 |
| tool-using agents | 4 | 3 | 4 | 4 | 4 |
| autonomous agents | 3 | 3 | 2 | 3 | 2 |
| coding agents | 3 | 2 | 2 | 2 | 2 |
| agent red-teaming | 4 | 4 | 5 | 4 | 5 |
| skill recommendation | 3 | 2 | 2 | 2 | 2 |
| security guardrails | 3 | 3 | 3 | 3 | 4 |
| secret scanner | 4 | 2 | 2 | 2 | 2 |
| vulnerability detection | 4 | 4 | 3 | 4 | 2 |
| agentic workflows | 3 | 3 | 3 | 3 | 3 |
| supply-chain attacks | 6 | 3 | 4 | 4 | 5 |

Domain tokenizer özellikle `LLM agents` ifadesinde daha az token üretirken bazı
bileşik terimlerde büyük tokenizerlardan daha fazla parçalama yaptı. Full-corpus
sıkıştırma başarısı ile her tekil terimin en az parçaya ayrılması aynı ölçüt
değildir.

Bu güncellemeyi yeniden üretmek için:

```bash
.venv/bin/python scripts/compare_hf_tokenizer_8192.py
```

Makine tarafından okunabilir sonuçlar `output/hf_tokenizer_8192_comparison.json`,
tablo özeti ise `output/hf_tokenizer_8192_comparison.md` dosyasındadır.

---

# Security BPE Tokenizer

Bu repo, Magibu Uygulamalı Yapay Zeka Mimarisi eğitimi kapsamında hazırlanan **BPE tokenizer** çalışmasını içerir.

İlk denemede corpus tüm `cs.CR` siber güvenlik alanını kapsıyordu. Bu geniş corpus, küçük `vocab_size=300` tokenizer'ın büyük üretim tokenizerlarına göre çok fazla token üretmesine yol açtı. Bu sürümde deney daha doğru hale getirildi: corpus **AI agents + cybersecurity** alt alanına daraltıldı ve BPE tokenizer üç farklı vocabulary boyutuyla eğitildi.

> Bu repo şimdilik sadece **Part 1 - BPE tokenizer** çalışmasını kapsar. Karakter tabanlı minyatür model eğitimi ayrı bir çalışma olarak ele alınacaktır.

## Özet

| Parça | Açıklama |
|---|---|
| Ana tema | AI agents and cybersecurity |
| Kaynak | arXiv `cs.CR` recent papers |
| Filtrelenen alt alan | LLM agents, prompt injection, agent red-teaming, coding agents, secrets, guardrails |
| Seçilen makale sayısı | 50 |
| Corpus boyutu | 85,723 karakter |
| BPE implementasyonları | Sıfırdan BPE, HF GPT-2 pre-tokenized BPE, HF `tokenizers` ByteLevel BPE |
| Vocab varyantları | 300, 1024, 3000 |
| Karşılaştırılan tokenizerlar | Qwen2.5, Gemma 2, DeepSeek-V3, SecureBERT |

## Veri Kaynağı ve Alt Alan Seçimi

Önce arXiv `cs.CR` kategorisinden en yeni 100 makalenin başlık ve abstract metinleri çekildi. Ardından bu geniş corpus içinden AI-agent-security ile ilgili olanlar filtrelendi.

Filtrede kullanılan bazı anahtar kelimeler:

```text
agent, agents, agentic, LLM, prompt injection, tool-using,
coding agents, autonomous, red-teaming, skill, jailbreak,
guardrails, secrets, authorization, vulnerability
```

Bu filtre sonunda 50 makale seçildi ve yeni corpus oluşturuldu:

- Ham arXiv metadata: `data/raw/arxiv_cs_cr_recent.json`
- Filtrelenmiş makale metadata: `data/processed/ai_agent_security_papers.json`
- Yeni corpus: `data/processed/ai_agent_security_corpus.txt`

Bu daraltma bilinçli yapıldı. BPE frekans tabanlı çalıştığı için dar bir domain içinde sık tekrar eden ifadeleri daha iyi yakalar:

```text
prompt injection
LLM agents
tool-using agents
autonomous agents
agent red-teaming
security guardrails
secret scanner
vulnerability detection
```

## BPE Tokenizer Nasıl Eğitildi?

BPE algoritması hazır tokenizer kütüphanesiyle değil, `scripts/train_bpe.py` içinde sıfırdan yazıldı.

Temel akış:

1. Metin kaba tokenlara ayrılır.
2. Her kelime karakterlerine bölünür.
3. Kelime sonuna `</w>` işareti eklenir.
4. En sık yan yana gelen sembol çifti bulunur.
5. Bu çift tek token haline getirilir.
6. Hedef vocabulary boyutuna ulaşana kadar merge işlemi tekrarlanır.

Bu deneyde üç tokenizer üretildi:

| Tokenizer | Amaç |
|---|---|
| `AgentSec BPE (300)` | Küçük vocab ile başlangıç davranışını görmek |
| `AgentSec BPE (1024)` | Küçük ve büyük varyantlar arasında ara ölçekli karşılaştırma yapmak |
| `AgentSec BPE (3000)` | Domain terimlerini daha iyi sıkıştıran daha güçlü varyant |

## Üç BPE Yaklaşımı

Bu projede aynı corpus üzerinde üç farklı BPE yaklaşımı denendi.

İlk yaklaşım, tamamen sıfırdan yazılan ve kelime sonunu `</w>` ile işaretleyen eğitim amaçlı BPE'dir. İkinci yaklaşım, Hugging Face LLM Course Chapter 6.5'teki BPE gösterimi baz alınarak hazırlanmıştır; GPT-2 pre-tokenizer'ını kullanır ve kelime başındaki boşlukları `Ġ` sembolüyle korur. Üçüncü yaklaşım ise Hugging Face `tokenizers` kütüphanesiyle eğitilen ByteLevel BPE'dir; BPE modelini byte-level pre-tokenizer ve byte-level decoder ile birlikte kullanır.

| Yaklaşım | Dosya | Kelime sınırı |
|---|---|---|
| AgentSec BPE | `scripts/train_bpe.py` | Kelime sonu `</w>` |
| HF GPT-2 pre-tokenized BPE | `scripts/train_hf_style_bpe.py` | GPT-2 pre-tokenizer, kelime başı `Ġ` |
| HF tokenizers ByteLevel BPE | `scripts/train_bytelevel_bpe.py` | Byte-level pre-tokenizer + decoder |

Üçü de aynı AI-agent-security corpus üzerinde ve aynı vocab boyutlarıyla eğitildi: `300`, `1024`, `3000`.

Bu üç yaklaşımın temel farkı tokenlara geçmeden önce metni nasıl parçaladıklarıdır. `AgentSec BPE`, metni basit kelime/punctuation parçalarına ayırır ve kelime bitti bilgisini `</w>` suffix'iyle taşır. `HF GPT-2 pre-tokenized BPE`, Hugging Face dersindeki gösterime benzer şekilde GPT-2 pre-tokenizer çıktısını başlangıç noktası yapar; boşluk bilgisini yeni kelimenin başındaki `Ġ` karakteriyle korur. `HF tokenizers ByteLevel BPE` ise metni UTF-8 byte seviyesinde temsil eder; 256 karakterlik byte alphabet'i sayesinde eğitim corpus'unda görülmeyen karakterlerde daha dayanıklıdır, fakat küçük vocab boyutlarında bu alphabet maliyeti nedeniyle daha fazla token üretebilir.

Benchmark cümleleri:

| Etiket | Cümle |
|---|---|
| S1 | Prompt injection attacks target tool-using LLM agents and autonomous coding agents. |
| S2 | Agent red-teaming reveals vulnerabilities in skill recommendation systems. |
| S3 | Security guardrails reduce prompt injection risks in AI agent workflows. |
| S4 | Secret scanner agents extract credentials and access context from unstructured documents. |

![BPE algorithm comparison](assets/bpe_algorithm_comparison.png)

| Sentence | AgentSec BPE (3000) | HF GPT-2 pre-tokenized BPE (3000) | HF tokenizers ByteLevel BPE (3000) |
|---|---:|---:|---:|
| S1 | 13 | 18 | 18 |
| S2 | 10 | 14 | 14 |
| S3 | 11 | 12 | 12 |
| S4 | 16 | 16 | 16 |

Bu benchmarkta `</w>` tabanlı AgentSec BPE daha az token üretti. Bunun nedeni, seçilen domain cümlelerinde `Prompt</w>`, `injection</w>`, `agents</w>`, `autonomous</w>` gibi kelime-sonu tokenlarının güçlü biçimde öğrenilmesidir.

HF GPT-2 pre-tokenized BPE daha GPT-2 benzeri bir token görünümü verir. HF tokenizers ByteLevel BPE ise byte-level çalıştığı için unknown karakter problemine karşı daha dayanıklıdır ve decode aşaması daha standarttır. Ancak küçük/orta ölçekli vocab'ta 256 byte taban alfabesinin maliyeti vardır; bu yüzden bu dar benchmarkta AgentSec BPE kadar sıkıştırıcı çıkmamıştır.

Örnek token ayrımı:

![BPE algorithm segmentation](assets/bpe_algorithm_segmentation.png)

Bu sonuç şunu gösterir: BPE algoritmasının kendisi kadar **pre-tokenization ve kelime sınırı stratejisi** de sonucu etkiler. HF tokenizers ByteLevel BPE yaklaşımı kütüphane tabanlı ve daha standart bir tokenizer pipeline'ına yakındır; AgentSec BPE ise bu dar corpus ve seçili örneklerde daha sıkıştırıcı çıktı vermiştir.

## Vocabulary Size Etkisi

Aşağıdaki grafik yalnızca bizim üç BPE varyantımızı karşılaştırır. Aynı AI-agent-security cümlelerinde vocab büyüdükçe token sayısı net biçimde düşer.

![Vocab size effect](assets/vocab_size_effect.png)

| Sentence | AgentSec BPE (300) | AgentSec BPE (1024) | AgentSec BPE (3000) |
|---|---:|---:|---:|
| S1 | 37 | 21 | 13 |
| S2 | 33 | 18 | 10 |
| S3 | 36 | 21 | 11 |
| S4 | 40 | 27 | 16 |

Bu grafik çalışmanın en önemli sonucunu gösterir: BPE'nin kalitesi yalnızca algoritmaya değil, vocabulary boyutuna ve corpus'un domain yoğunluğuna bağlıdır.

## Büyük Tokenizerlarla Karşılaştırma

Karşılaştırılan tokenizerlar:

| Kısa ad | Kaynak | Not |
|---|---|---|
| AgentSec BPE (3000) | Bu repo | AI-agent-security corpus üzerinde eğitildi |
| Qwen2.5 | `Qwen/Qwen2.5-0.5B` | Genel amaçlı LLM tokenizer |
| Gemma 2 | `unsloth/gemma-2-2b` | Resmi `google/gemma-2-2b` gated olduğu için Gemma uyumlu açık tokenizer kullanıldı |
| DeepSeek-V3 | `deepseek-ai/DeepSeek-V3` | Genel amaçlı büyük model tokenizer |
| SecureBERT | `ehsanaghaei/SecureBERT` | Siber güvenlik alanına yakın domain-specific tokenizer |

### Aynı Cümlelerde Token Sayısı

![Token count by sentence](assets/token_count_by_sentence.png)

| Sentence | AgentSec BPE (3000) | Qwen2.5 | Gemma 2 | DeepSeek-V3 | SecureBERT |
|---|---:|---:|---:|---:|---:|
| S1 | 13 | 14 | 15 | 15 | 17 |
| S2 | 10 | 11 | 12 | 11 | 12 |
| S3 | 11 | 12 | 12 | 12 | 13 |
| S4 | 16 | 13 | 12 | 12 | 12 |

İlk üç cümlede `AgentSec BPE (3000)` büyük tokenizerlarla rekabet edebiliyor, hatta daha az token üretebiliyor. Bunun nedeni örneklerin corpus alt alanına çok yakın olmasıdır. Dördüncü cümlede ise üretim tokenizerları daha iyi sıkıştırıyor; çünkü `credentials`, `unstructured documents` gibi genel İngilizce ifadeleri daha geniş vocabulary ile daha iyi temsil ediyorlar.

### Full Corpus Sıkıştırma

![Corpus compression comparison](assets/corpus_compression_comparison.png)

| Tokenizer | Toplam token | Characters/token |
|---|---:|---:|
| AgentSec BPE (300) | 41,596 | 2.061 |
| AgentSec BPE (1024) | 28,482 | 3.010 |
| AgentSec BPE (3000) | 18,381 | 4.664 |
| HF GPT-2 pre-tokenized BPE (300) | 43,515 | 1.970 |
| HF GPT-2 pre-tokenized BPE (1024) | 28,980 | 2.958 |
| HF GPT-2 pre-tokenized BPE (3000) | 19,951 | 4.297 |
| HF tokenizers ByteLevel BPE (300) | 61,142 | 1.402 |
| HF tokenizers ByteLevel BPE (1024) | 30,624 | 2.799 |
| HF tokenizers ByteLevel BPE (3000) | 20,198 | 4.244 |
| Qwen2.5 | 16,522 | 5.188 |
| Gemma 2 | 16,521 | 5.189 |
| DeepSeek-V3 | 16,093 | 5.327 |
| SecureBERT | 16,027 | 5.349 |

Corpus genelinde büyük tokenizerlar hâlâ daha iyi sıkıştırma sağlar. Bu beklenen bir sonuçtur; çünkü yüz binlerce tokenlık vocabulary ile eğitilmişlerdir. Fakat `AgentSec BPE (3000)`, `AgentSec BPE (300)` sürümüne göre token sayısını ciddi biçimde düşürür.

### Domain Terimlerinde Parçalanma

Bu grafik ve tablo, seçilen AI-agent-security terimlerinin kaç tokena bölündüğünü gösterir.

![Domain term fragmentation](assets/domain_term_fragmentation.png)

| Term | AgentSec BPE (3000) | HF GPT-2 pre-tokenized BPE (3000) | HF tokenizers ByteLevel BPE (3000) | Qwen2.5 | Gemma 2 | DeepSeek-V3 | SecureBERT |
|---|---:|---:|---:|---:|---:|---:|---:|
| prompt injection | 2 | 4 | 4 | 2 | 2 | 3 | 3 |
| LLM agents | 2 | 2 | 2 | 3 | 3 | 3 | 3 |
| tool-using agents | 3 | 6 | 6 | 3 | 4 | 4 | 4 |
| autonomous agents | 2 | 4 | 4 | 3 | 2 | 3 | 2 |
| coding agents | 2 | 3 | 3 | 2 | 2 | 2 | 2 |
| agent red-teaming | 2 | 5 | 5 | 4 | 5 | 4 | 5 |
| skill recommendation | 3 | 4 | 4 | 2 | 2 | 2 | 2 |
| security guardrails | 2 | 3 | 3 | 3 | 3 | 3 | 4 |
| secret scanner | 3 | 5 | 5 | 2 | 2 | 2 | 2 |
| vulnerability detection | 2 | 4 | 4 | 4 | 3 | 4 | 2 |
| agentic workflows | 2 | 3 | 3 | 3 | 3 | 3 | 3 |
| supply-chain attacks | 4 | 6 | 6 | 3 | 4 | 4 | 5 |

Burada domain'e özel eğitimin etkisi daha net görünür. `AgentSec BPE (3000)` özellikle şu ifadelerde güçlüdür:

```text
agent red-teaming
security guardrails
vulnerability detection
agentic workflows
LLM agents
```

### Aynı Cümlenin Tokenlara Ayrılması

Örnek cümle:

```text
Prompt injection attacks target tool-using LLM agents and autonomous coding agents.
```

![Sample segmentation comparison](assets/sample_segmentation_comparison.png)

Bu görsel, `AgentSec BPE (3000)` tokenizer'ın corpus'ta sık geçen domain parçalarını daha büyük tokenlar halinde tutabildiğini gösterir. `▁` işareti üretim tokenizerlarında token başındaki boşluğu temsil eder.

## Bulgular

1. Geniş corpus + küçük vocab, zayıf görünen sonuç üretir.

   İlk yaklaşımda tüm cybersecurity alanı kullanıldığı için çok farklı teknik alt alanlar karışıyordu. Bu, küçük BPE vocabulary'nin odaklanmasını zorlaştırdı.

2. Dar domain, BPE için daha öğretici sonuç verir.

   AI-agent-security alt alanı tekrar eden terimler içerdiği için BPE'nin merge mantığı daha görünür hale geldi.

3. Vocab size kritik bir parametredir.

   `300 -> 1024 -> 3000` geçişinde token sayısı düzenli biçimde düştü. Bu, BPE'nin yalnızca "çalışıp çalışmadığını" değil, parametre seçiminin etkisini de gösterir.

4. Pre-tokenization stratejisi sonucu değiştirir.

   HF GPT-2 pre-tokenized BPE, GPT-2 tarzı `Ġ` kelime başı marker'ı kullandığı için GPT-2 benzeri token görünümü verir. HF tokenizers ByteLevel BPE ise unknown karakter riskini azaltır ve decode açısından daha standarttır. Ancak bu dar corpus'ta `</w>` kelime-sonu yaklaşımı daha az token üretmiştir.

5. Domain tokenizer bazı cümlelerde büyük tokenizerları yakalayabilir.

   `AgentSec BPE (3000)`, kendi domain cümlelerinde Qwen2.5, Gemma 2, DeepSeek-V3 ve SecureBERT ile rekabet edebilir. Ancak corpus genelinde büyük tokenizerlar hâlâ daha avantajlıdır.

6. Bu çalışma model eğitimi değildir.

   Buradaki amaç, BPE algoritmasının seçilen corpus üzerinde nasıl vocabulary oluşturduğunu ve farklı tokenizerların aynı metni nasıl farklı parçaladığını göstermektir.

## Çalıştırma

Kurulum:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Geniş arXiv corpus metadata'sını çekmek:

```bash
.venv/bin/python scripts/scrape_arxiv_cs_cr.py
```

AI-agent-security alt corpus'unu oluşturmak:

```bash
.venv/bin/python scripts/build_agent_security_corpus.py
```

BPE tokenizer varyantlarını eğitmek:

```bash
.venv/bin/python scripts/train_bpe.py
```

Hugging Face dersindeki GPT-2 pre-tokenized BPE varyantlarını eğitmek:

```bash
.venv/bin/python scripts/train_hf_style_bpe.py
```

HF tokenizers ByteLevel BPE varyantlarını eğitmek:

```bash
.venv/bin/python scripts/train_bytelevel_bpe.py
```

Karşılaştırma grafiklerini üretmek:

```bash
.venv/bin/python scripts/compare_tokenizers.py
```

Önemli dosyalar:

| Dosya | Açıklama |
|---|---|
| `data/processed/ai_agent_security_corpus.txt` | Daraltılmış AI-agent-security corpus |
| `data/processed/ai_agent_security_papers.json` | Filtrelenen makaleler ve keyword hit bilgileri |
| `output/agent_security_bpe_300.json` | 300 vocab BPE tokenizer |
| `output/agent_security_bpe_1024.json` | 1024 vocab BPE tokenizer |
| `output/agent_security_bpe_3000.json` | 3000 vocab BPE tokenizer |
| `output/hf_style_agent_security_bpe_300.json` | 300 vocab HF GPT-2 pre-tokenized BPE tokenizer |
| `output/hf_style_agent_security_bpe_1024.json` | 1024 vocab HF GPT-2 pre-tokenized BPE tokenizer |
| `output/hf_style_agent_security_bpe_3000.json` | 3000 vocab HF GPT-2 pre-tokenized BPE tokenizer |
| `output/bytelevel_agent_security_bpe_300.json` | 300 vocab HF tokenizers ByteLevel BPE tokenizer |
| `output/bytelevel_agent_security_bpe_1024.json` | 1024 vocab HF tokenizers ByteLevel BPE tokenizer |
| `output/bytelevel_agent_security_bpe_3000.json` | 3000 vocab HF tokenizers ByteLevel BPE tokenizer |
| `output/tokenizer_comparison.json` | Karşılaştırma metrikleri |
| `output/tokenizer_comparison.md` | Markdown tablo özeti |
| `assets/*.png` | README'de kullanılan grafikler |

## Kaynaklar

- arXiv cs.CR recent papers: https://arxiv.org/list/cs.CR/recent
- arXiv API docs: https://info.arxiv.org/help/api/index.html
- Hugging Face BPE lesson: https://huggingface.co/learn/llm-course/en/chapter6/5
- Sebastian Raschka BPE from scratch: https://sebastianraschka.com/blog/2025/bpe-from-scratch.html
- Karpathy minBPE: https://github.com/karpathy/minbpe
- Qwen2.5 tokenizer source: https://huggingface.co/Qwen/Qwen2.5-0.5B
- Gemma 2 tokenizer-compatible source: https://huggingface.co/unsloth/gemma-2-2b
- DeepSeek-V3 tokenizer source: https://huggingface.co/deepseek-ai/DeepSeek-V3
- SecureBERT tokenizer source: https://huggingface.co/ehsanaghaei/SecureBERT
