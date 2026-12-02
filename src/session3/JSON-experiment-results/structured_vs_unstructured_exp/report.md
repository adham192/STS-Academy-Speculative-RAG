# Experimental evaluation: Speculative RAG vs Plain RAG

Run **run_20261129_005422** | questions completed **69** of 69 selected (69 in the ground-truth file) | retrieval k = 5 | clusters = 2 | subsets = 5
Drafting model `qwen/qwen3.5-9b` (reasoning: off) | verifier `qwen/qwen3.7-flash` | ground truth `../../JSON-Test-cases/experiment_ground_truth.json`

## 1. Headline results

| System | Accuracy, lenient (95% CI) | Accuracy, strict | Concept recall | Token precision | Token recall | Token F1 | Avg sec |
|---|---|---|---|---|---|---|---|
| Speculative RAG | 91.3% (82%-96%) | 87.0% | 92.0% | 16.2% | 93.8% | 26.9% | 28.9 |
| Plain RAG (baseline) | 88.4% (79%-94%) | 84.1% | 89.1% | 15.0% | 89.2% | 25.0% | 1.2 |

Token precision / recall / F1 cover the 64 single-fact questions. Speculative RAG oracle accuracy (at least one of its drafts correct, lenient): **95.7% (88%-99%)**. Generation errors: Speculative 1, Plain 0 (counted as wrong).

## 2. How much did accepting alternative phrasings matter?

Strict accepts only the canonical phrasing; lenient accepts every phrasing listed in the ground truth. The gap is the number of correct answers a single fixed phrase would have marked wrong.

| System | Strict | Lenient | Rescued by a variant | Which variant matched |
|---|---|---|---|---|
| Speculative RAG | 87.0% | 91.3% | 3 | XAR09: 18 مايو 1756; XXA04: بيتون مانينغ; XXE03: more than 37 million |
| Plain RAG | 84.1% | 88.4% | 3 | XAR09: 18 مايو 1756; XXA04: بيتون مانينغ; XXE03: more than 37 million |

## 3. Results by question type

**By data type:**

| Data Type | N | Spec. accuracy | Plain accuracy | Spec. concept recall | Plain concept recall | Retrieval hit@5 | MRR |
|---|---|---|---|---|---|---|---|
| structured | 29 | 82.8% | 72.4% | 84.5% | 74.1% | 86.2% | 0.845 |
| unstructured | 40 | 97.5% | 100.0% | 97.5% | 100.0% | 100.0% | 1.000 |

**By language pair:**

| Language Pair | N | Spec. accuracy | Plain accuracy | Spec. concept recall | Plain concept recall | Retrieval hit@5 | MRR |
|---|---|---|---|---|---|---|---|
| ar->ar | 16 | 93.8% | 100.0% | 93.8% | 100.0% | 100.0% | 1.000 |
| ar->en | 4 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 |
| en->ar | 4 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 |
| en->en | 45 | 88.9% | 82.2% | 90.0% | 83.3% | 91.1% | 0.900 |

**By level:**

| Level | N | Spec. accuracy | Plain accuracy | Spec. concept recall | Plain concept recall | Retrieval hit@5 | MRR |
|---|---|---|---|---|---|---|---|
| easy | 21 | 81.0% | 66.7% | 81.0% | 66.7% | 85.7% | 0.833 |
| hard | 8 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 |
| medium | 40 | 95.0% | 97.5% | 96.2% | 98.8% | 97.5% | 0.975 |

**By category:**

| Category | N | Spec. accuracy | Plain accuracy | Spec. concept recall | Plain concept recall | Retrieval hit@5 | MRR |
|---|---|---|---|---|---|---|---|
| count | 12 | 91.7% | 100.0% | 91.7% | 100.0% | 100.0% | 1.000 |
| cross_language | 8 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 |
| date | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 |
| director | 4 | 75.0% | 50.0% | 75.0% | 50.0% | 25.0% | 0.250 |
| genre | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 |
| gross | 2 | 50.0% | 0.0% | 50.0% | 0.0% | 100.0% | 1.000 |
| metascore | 1 | 100.0% | 0.0% | 100.0% | 0.0% | 100.0% | 1.000 |
| multi_dir_year | 1 | 0.0% | 0.0% | 50.0% | 50.0% | 0.0% | 0.000 |
| multi_star_runtime | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 |
| name | 12 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 |
| percent | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 |
| rating | 3 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 |
| runtime | 3 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.833 |
| semantic_title | 4 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 |
| star | 3 | 33.3% | 33.3% | 33.3% | 33.3% | 100.0% | 1.000 |
| votes | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 |
| year | 8 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 |

## 4. Head-to-head (lenient accuracy)

| Speculative better | Plain RAG better | Same outcome | Exact sign test p |
|---|---|---|---|
| 3 | 1 | 65 | 0.625 |

With a small question set a gap of a few questions is usually not significant: look at the p-value and the confidence intervals before drawing conclusions.

## 5. Retrieval quality (no LLM involved)

| Cutoff | Hit@n | Concept hit@n | Concept recall@n | Precision@n (strict) | Precision@n (any group) | nDCG@n |
|---|---|---|---|---|---|---|
| top-1 | 92.8% | 92.8% | 95.9% | 92.8% | 98.6% | 98.6% |
| top-3 | 94.2% | 95.7% | 98.1% | 34.3% | 39.1% | 98.3% |
| top-5 | 94.2% | 95.7% | 98.1% | 20.9% | 24.6% | 99.0% |

- **MRR**: **0.935**
- Questions where one chunk holds all the evidence: **65** of 69 (mean rank of that chunk 1.02, median 1)
- Questions where no retrieved chunk holds all the evidence at top-5: **4**

**Retrieval by group:**

| Split | Group | Hit@5 | Hit@5 | Concept hit@5 | Precision@5 (strict) | MRR |
|---|---|---|---|---|---|---|
| Data type | structured (29) | 86.2% | 86.2% | 89.7% | 18.6% | 0.845 |
| Data type | unstructured (40) | 100.0% | 100.0% | 100.0% | 22.5% | 1.000 |
| Language pair | ar->ar (16) | 100.0% | 100.0% | 100.0% | 23.8% | 1.000 |
| Language pair | ar->en (4) | 100.0% | 100.0% | 100.0% | 20.0% | 1.000 |
| Language pair | en->ar (4) | 100.0% | 100.0% | 100.0% | 25.0% | 1.000 |
| Language pair | en->en (45) | 91.1% | 91.1% | 93.3% | 19.6% | 0.900 |
| Category | count (12) | 100.0% | 100.0% | 100.0% | 26.7% | 1.000 |
| Category | cross_language (8) | 100.0% | 100.0% | 100.0% | 22.5% | 1.000 |
| Category | date (2) | 100.0% | 100.0% | 100.0% | 20.0% | 1.000 |
| Category | director (4) | 25.0% | 25.0% | 50.0% | 10.0% | 0.250 |
| Category | genre (2) | 100.0% | 100.0% | 100.0% | 20.0% | 1.000 |
| Category | gross (2) | 100.0% | 100.0% | 100.0% | 20.0% | 1.000 |
| Category | metascore (1) | 100.0% | 100.0% | 100.0% | 20.0% | 1.000 |
| Category | multi_dir_year (1) | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 |
| Category | multi_star_runtime (1) | 100.0% | 100.0% | 100.0% | 20.0% | 1.000 |
| Category | name (12) | 100.0% | 100.0% | 100.0% | 20.0% | 1.000 |
| Category | percent (2) | 100.0% | 100.0% | 100.0% | 20.0% | 1.000 |
| Category | rating (3) | 100.0% | 100.0% | 100.0% | 20.0% | 1.000 |
| Category | runtime (3) | 100.0% | 100.0% | 100.0% | 20.0% | 0.833 |
| Category | semantic_title (4) | 100.0% | 100.0% | 100.0% | 20.0% | 1.000 |
| Category | star (3) | 100.0% | 100.0% | 100.0% | 20.0% | 1.000 |
| Category | votes (1) | 100.0% | 100.0% | 100.0% | 20.0% | 1.000 |
| Category | year (8) | 100.0% | 100.0% | 100.0% | 22.5% | 1.000 |

## 6. LLM usage and cost

- Drafting (`qwen/qwen3.5-9b`): 684,400 input / 43,856 output tokens, $0.079012
- Verification (`qwen/qwen3.7-flash`): 327,808 input / 199,252 output tokens, $0.035633
- **Total LLM cost: $0.114645** over 69 questions (embedding costs are not included)

## 7. Per-question results

✓ = correct with the canonical phrasing, ✓* = correct only through an alternative phrasing, ✗ = wrong.

| ID | Type | Category | Lang | Speculative | Plain | 1st relevant chunk | Recall (spec.) |
|---|---|---|---|---|---|---|---|
| IMDB01 | struc | year | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB02 | struc | director | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB03 | struc | year | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB04 | struc | year | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB05 | struc | year | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB06 | struc | director | en->en | ✓ | ✗ | none | 100.0% |
| IMDB07 | struc | director | en->en | ✗ | ✗ | none | 0.0% |
| IMDB08 | struc | director | en->en | ✓ | ✓ | none | 100.0% |
| IMDB09 | struc | star | en->en | ✗ | ✗ | #1 | 0.0% |
| IMDB10 | struc | star | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB11 | struc | star | en->en | ✗ | ✗ | #1 | 0.0% |
| IMDB12 | struc | rating | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB13 | struc | rating | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB14 | struc | rating | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB15 | struc | runtime | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB16 | struc | runtime | en->en | ✓ | ✓ | #2 | 100.0% |
| IMDB17 | struc | runtime | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB18 | struc | genre | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB19 | struc | genre | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB20 | struc | gross | en->en | ✗ | ✗ | #1 | 0.0% |
| IMDB21 | struc | gross | en->en | ✓ | ✗ | #1 | 100.0% |
| IMDB22 | struc | votes | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB23 | struc | metascore | en->en | ✓ | ✗ | #1 | 100.0% |
| IMDB24 | struc | semantic_title | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB25 | struc | semantic_title | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB26 | struc | semantic_title | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB27 | struc | semantic_title | en->en | ✓ | ✓ | #1 | 100.0% |
| IMDB28 | struc | multi_dir_year | en->en | ✗ | ✗ | none | 50.0% |
| IMDB29 | struc | multi_star_runtime | en->en | ✓ | ✓ | #1 | 100.0% |
| XEN01 | unstr | count | en->en | ✓ | ✓ | #1 | 100.0% |
| XAR01 | unstr | count | ar->ar | ✓ | ✓ | #1 | 100.0% |
| XEN02 | unstr | count | en->en | ✓ | ✓ | #1 | 100.0% |
| XAR02 | unstr | count | ar->ar | ✓ | ✓ | #1 | 100.0% |
| XEN03 | unstr | year | en->en | ✓ | ✓ | #1 | 100.0% |
| XAR03 | unstr | year | ar->ar | ✓ | ✓ | #1 | 100.0% |
| XEN04 | unstr | year | en->en | ✓ | ✓ | #1 | 100.0% |
| XAR04 | unstr | year | ar->ar | ✓ | ✓ | #1 | 100.0% |
| XEN05 | unstr | percent | en->en | ✓ | ✓ | #1 | 100.0% |
| XAR05 | unstr | percent | ar->ar | ✓ | ✓ | #1 | 100.0% |
| XEN06 | unstr | count | en->en | ✓ | ✓ | #1 | 100.0% |
| XAR06 | unstr | count | ar->ar | ✓ | ✓ | #1 | 100.0% |
| XEN07 | unstr | count | en->en | ✓ | ✓ | #1 | 100.0% |
| XAR07 | unstr | count | ar->ar | ✓ | ✓ | #1 | 100.0% |
| XEN08 | unstr | count | en->en | ✓ | ✓ | #1 | 100.0% |
| XAR08 | unstr | count | ar->ar | ✗ | ✓ | #1 | 0.0% |
| XEN09 | unstr | date | en->en | ✓ | ✓ | #1 | 100.0% |
| XAR09 | unstr | date | ar->ar | ✓* | ✓* | #1 | 100.0% |
| XEN10 | unstr | count | en->en | ✓ | ✓ | #1 | 100.0% |
| XAR10 | unstr | count | ar->ar | ✓ | ✓ | #1 | 100.0% |
| XEN11 | unstr | name | en->en | ✓ | ✓ | #1 | 100.0% |
| XAR11 | unstr | name | ar->ar | ✓ | ✓ | #1 | 100.0% |
| XEN12 | unstr | name | en->en | ✓ | ✓ | #1 | 100.0% |
| XAR12 | unstr | name | ar->ar | ✓ | ✓ | #1 | 100.0% |
| XEN13 | unstr | name | en->en | ✓ | ✓ | #1 | 100.0% |
| XAR13 | unstr | name | ar->ar | ✓ | ✓ | #1 | 100.0% |
| XEN14 | unstr | name | en->en | ✓ | ✓ | #1 | 100.0% |
| XAR14 | unstr | name | ar->ar | ✓ | ✓ | #1 | 100.0% |
| XEN15 | unstr | name | en->en | ✓ | ✓ | #1 | 100.0% |
| XAR15 | unstr | name | ar->ar | ✓ | ✓ | #1 | 100.0% |
| XEN16 | unstr | name | en->en | ✓ | ✓ | #1 | 100.0% |
| XAR16 | unstr | name | ar->ar | ✓ | ✓ | #1 | 100.0% |
| XXA01 | unstr | cross_language | ar->en | ✓ | ✓ | #1 | 100.0% |
| XXA02 | unstr | cross_language | ar->en | ✓ | ✓ | #1 | 100.0% |
| XXA03 | unstr | cross_language | ar->en | ✓ | ✓ | #1 | 100.0% |
| XXA04 | unstr | cross_language | ar->en | ✓* | ✓* | #1 | 100.0% |
| XXE01 | unstr | cross_language | en->ar | ✓ | ✓ | #1 | 100.0% |
| XXE02 | unstr | cross_language | en->ar | ✓ | ✓ | #1 | 100.0% |
| XXE03 | unstr | cross_language | en->ar | ✓* | ✓* | #1 | 100.0% |
| XXE04 | unstr | cross_language | en->ar | ✓ | ✓ | #1 | 100.0% |

## 8. Questions where a system was wrong

**IMDB06** (director, en->en) Who is the director of Children of Men?
- expected: `Alfonso Cuarón` | first chunk with all evidence: none retrieved
- Speculative: ✓ The director of Children of Men is Alfonso Cuarón.
- Plain: ✗ The director of Children of Men is Fabián Bielinsky.

**IMDB07** (director, en->en) Who directed the film The Prestige?
- expected: `Christopher Nolan` | first chunk with all evidence: none retrieved
- Speculative: ✗ The film The Prestige was directed by Damien Chazelle.
- Plain: ✗ The film The Prestige was directed by Damien Chazelle.

**IMDB09** (star, en->en) Who is listed as the first star of Taxi Driver?
- expected: `Robert De Niro` | first chunk with all evidence: #1
- Speculative: ✗ Jürgen Prochnow is listed as the first star of Taxi Driver.
- Plain: ✗ Jürgen Prochnow is listed as the first star of Taxi Driver.

**IMDB11** (star, en->en) Who is the first star listed for Home Alone?
- expected: `Macaulay Culkin` | first chunk with all evidence: #1
- Speculative: ✗ The first star listed for Home Alone is Jean-Pierre Jeunet.
- Plain: ✗ The first star listed for Home Alone is Jean-Pierre Jeunet.

**IMDB20** (gross, en->en) How much money did Rogue One gross?
- expected: `532,177,324` | first chunk with all evidence: #1
- Speculative: ✗ Rogue One grossed 435,266.
- Plain: ✗ Rogue One grossed 435,266.

**IMDB21** (gross, en->en) What was the gross of The Help?
- expected: `169,708,112` | first chunk with all evidence: #1
- Speculative: ✓ The gross of The Help was 169,708,112.
- Plain: ✗ The gross of The Help was 138,797,449.

**IMDB23** (metascore, en->en) What is the Metascore of Edge of Tomorrow?
- expected: `71` | first chunk with all evidence: #1
- Speculative: ✓ The Metascore of Edge of Tomorrow is 71.
- Plain: ✗ The Metascore of Edge of Tomorrow is 89.

**IMDB28** (multi_dir_year, en->en) Who directed Fight Club and in which year was it released?
- expected: `David Fincher; 1999` | first chunk with all evidence: none retrieved
- Speculative: ✗ Fight Club was directed by Christopher Nolan and was released in 1999.
- Plain: ✗ Fight Club was directed by Christopher Nolan and was released in 1999.

**XAR08** (count, ar->ar) اعتباراً من يناير 2016 ، كم عدد الأرقام التي يتكون منها العدد الأولي المعروف؟
- expected: `22،338،618` | first chunk with all evidence: #1
- Speculative: ✗ RuntimeError: Verifier strict tie-break failed after 3 attempts: Tie-breaker selected draft 0, which was not in the tied candidates
- Plain: ✓ اعتباراً من يناير 2016، يتكون أكبر عدد أولي معروف من 22,338,618 خرقاً.


## Metric definitions

| Metric | Meaning |
|---|---|
| Accuracy (lenient) | Share of questions whose answer contains one accepted phrasing of EVERY required fact. Whole-word matching, so 136 does not match 1136. |
| Accuracy (strict) | Same, but only the canonical (first) phrasing of each fact is accepted. |
| Concept recall (answer) | Average share of the required facts found in the answer (partial credit for multi-fact questions). |
| Token precision / recall / F1 | SQuAD-style word overlap with the best accepted phrasing, single-fact questions only. Long answers lower precision, so use it to compare systems, not to expect 100%. |
| Oracle accuracy | At least one of the drafts was correct: the ceiling the verifier could reach. |
| Hit@n | A single chunk among the top n holds ALL the evidence. |
| Concept hit@n / recall@n | The top n chunks TOGETHER hold all (hit) / the average share of (recall) the evidence facts. |
| Precision@n (strict) | Share of the top n chunks that hold ALL the evidence. Low by design when n is large: usually only 1-2 chunks can hold the answer. |
| Precision@n (any group) | Share of the top n chunks that hold at least one evidence fact. |
| nDCG@n | Ranking quality inside the retrieved set (1.0 = the most useful chunks come first). |
| MRR | Mean of 1 / rank of the first chunk holding all the evidence. |
| 95% CI | Wilson score interval. With few questions it is wide: that is the honest uncertainty. |

Relevance of a chunk is judged from `evidence_concepts` (a proxy for human gold-chunk labels): for CSV questions the film title AND the value, for text questions the answer-bearing sentence.