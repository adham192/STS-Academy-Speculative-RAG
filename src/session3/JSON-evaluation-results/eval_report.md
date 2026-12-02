# Evaluation: Speculative RAG vs Plain RAG

Questions completed: **16** of 16 | retrieval k = 20 | clusters = 2 | subsets = 5

## 1. Overall results (all questions)

| System | Final acc. | Oracle | Subset hit | Concept recall | Best-subset cov. | Distinct chunks | Subset overlap | Avg sec |
|---|---|---|---|---|---|---|---|---|
| Speculative RAG | 81.2% | 87.5% | 100.0% | 85.9% | 100.0% | 12.0 | 0.13 | 39.3 |
| Plain RAG (baseline) | 56.2% | - | - | 64.1% | - | - | - | 1.9 |

Retrieval MRR: **0.569**

## 2. Accuracy by question language

| Language | Speculative RAG | Plain RAG | Concept recall |
|---|---|---|---|
| English (8) | 62.5% | 37.5% | 71.9% |
| Arabic (8) | 100.0% | 75.0% | 100.0% |

## 2b. Same-language vs cross-language

| Setting | Speculative RAG | Plain RAG | Concept recall |
|---|---|---|---|
| Same language (question = document) (8) | 100.0% | 75.0% | 100.0% |
| Cross-language (question != document) (8) | 62.5% | 37.5% | 71.9% |

## 2. Retrieval quality (no LLM calls)

| Cutoff | Hit@n | Concept hit@n | Concept recall@n | Precision@n | nDCG@n |
|---|---|---|---|---|---|
| top-1 | 37.5% | 37.5% | 43.8% | 50.0% | 43.8% |
| top-3 | 68.8% | 68.8% | 75.0% | 41.7% | 56.4% |
| top-5 | 81.2% | 81.2% | 81.2% | 31.2% | 56.6% |
| top-10 | 100.0% | 100.0% | 100.0% | 22.5% | 66.5% |
| top-20 | 100.0% | 100.0% | 100.0% | 13.8% | 69.8% |

- **MRR** (first chunk holding every concept group): **0.569**
- Mean rank of that chunk, when one exists: 2.94 (16 of 16 questions)
- Mean rank to full concept coverage, when reached: 2.94 (16 of 16 questions)
- Questions where some concept is never retrieved: **0** of 16

_Hit@n needs one chunk to hold the whole answer; Concept hit@n and recall@n let the answer be spread over several chunks. Relevance is judged from `required_concepts` (or `ground_truth`), so these are proxies for gold-label metrics. nDCG ranks the retrieved chunks among themselves and cannot see chunks that were not retrieved._

**By difficulty (top-20):**

| Level | Hit@20 | Concept hit@20 | Concept recall@20 | MRR |
|---|---|---|---|---|
| Easy (4) | 100.0% | 100.0% | 100.0% | 0.500 |
| Medium (10) | 100.0% | 100.0% | 100.0% | 0.683 |
| Hard (2) | 100.0% | 100.0% | 100.0% | 0.139 |

## 3. LLM usage and estimated/charged cost

- Drafting model (**qwen/qwen3.5-9b**): 255,787 input tokens, 11,932 output tokens, **$0.0366135720**.
- Verification model (**qwen/qwen3.7-flash**): 121,504 input tokens, 60,415 output tokens, **$0.0114990700**.
- **Total LLM cost: $0.0481126420 USD** across 16 questions.
- Per-request costs use OpenRouter's reported `usage.cost` when available; otherwise they are estimated from configured per-million-token rates.


## 4. Accuracy by difficulty

| Level | Speculative RAG | Plain RAG |
|---|---|---|
| Easy (4) | 100.0% | 75.0% |
| Medium (10) | 80.0% | 60.0% |
| Hard (2) | 50.0% | 0.0% |

## 5. Head-to-head vs Plain RAG (final answer correct)

| Speculative better | Plain RAG better | Same outcome | Exact sign test p |
|---|---|---|---|
| 4 | 0 | 12 | 0.125 |

## 6. Per-question results

| ID | Level | Cluster sizes | Speculative RAG | Plain RAG |
|---|---|---|---|---|
| AR01 | easy | 10/10 | ✓ | ✓ |
| AR02 | easy | 6/14 | ✓ | ✓ |
| AR03 | medium | 9/11 | ✓ | ✓ |
| AR04 | medium | 7/13 | ✓ | ✓ |
| AR05 | hard | 7/13 | ✓ | ✗ |
| AR06 | medium | 9/11 | ✓ | ✗ |
| AR07 | medium | 7/13 | ✓ | ✓ |
| AR08 | medium | 13/7 | ✓ | ✓ |
| AR01-EN | easy | 11/9 | ✓ | ✗ |
| AR02-EN | easy | 8/12 | ✓ | ✓ |
| AR03-EN | medium | 12/8 | ✓ | ✓ |
| AR04-EN | medium | 10/10 | ✓ | ✓ |
| AR05-EN | hard | 7/13 | ✗ | ✗ |
| AR06-EN | medium | 9/11 | ✗ | ✗ |
| AR07-EN | medium | 6/14 | ✓ | ✗ |
| AR08-EN | medium | 12/8 | ✗ | ✗ |

## 7. Subset structure

| Distinct chunks used | Subset overlap (Jaccard) | Intra-subset similarity (lower = less repeated) | Mean chunk distance (lower = closer to question) |
|---|---|---|---|
| 12.0 | 0.13 | 0.529 | 0.599 |

## 8. Reading the results

- **Speculative RAG**: final accuracy 81.2%, concept recall 85.9%.
Speculative RAG scored higher on final accuracy (81.2% vs 56.2%).