## Tokenizer Comparison Summary

### Sentence token counts

| Sentence | AgentSec BPE (300) | AgentSec BPE (1024) | AgentSec BPE (3000) | HF-style BPE (300) | HF-style BPE (1024) | HF-style BPE (3000) | ByteLevel BPE (300) | ByteLevel BPE (1024) | ByteLevel BPE (3000) | Qwen2.5 | Gemma 2 | DeepSeek-V3 | SecureBERT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | 37 | 21 | 13 | 33 | 21 | 18 | 56 | 23 | 18 | 14 | 15 | 15 | 17 |
| S2 | 33 | 18 | 10 | 34 | 18 | 14 | 51 | 21 | 14 | 11 | 12 | 11 | 12 |
| S3 | 36 | 21 | 11 | 36 | 20 | 12 | 52 | 22 | 12 | 12 | 12 | 12 | 13 |
| S4 | 40 | 27 | 16 | 40 | 24 | 16 | 61 | 25 | 16 | 13 | 12 | 12 | 12 |

### Educational BPE algorithm comparison

| Sentence | AgentSec BPE (3000) | HF-style BPE (3000) | ByteLevel BPE (3000) |
|---|---:|---:|---:|
| S1 | 13 | 18 | 18 |
| S2 | 10 | 14 | 14 |
| S3 | 11 | 12 | 12 |
| S4 | 16 | 16 | 16 |

### Corpus compression

| Tokenizer | Total tokens | Characters/token |
|---|---:|---:|
| AgentSec BPE (300) | 41,596 | 2.061 |
| AgentSec BPE (1024) | 28,482 | 3.01 |
| AgentSec BPE (3000) | 18,381 | 4.664 |
| HF-style BPE (300) | 43,515 | 1.97 |
| HF-style BPE (1024) | 28,980 | 2.958 |
| HF-style BPE (3000) | 19,951 | 4.297 |
| ByteLevel BPE (300) | 61,142 | 1.402 |
| ByteLevel BPE (1024) | 30,624 | 2.799 |
| ByteLevel BPE (3000) | 20,198 | 4.244 |
| Qwen2.5 | 16,522 | 5.188 |
| Gemma 2 | 16,521 | 5.189 |
| DeepSeek-V3 | 16,093 | 5.327 |
| SecureBERT | 16,027 | 5.349 |

### Domain term fragmentation (AgentSec BPE 3000 vs production tokenizers)

| Term | AgentSec BPE (3000) | HF-style BPE (3000) | ByteLevel BPE (3000) | Qwen2.5 | Gemma 2 | DeepSeek-V3 | SecureBERT |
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
