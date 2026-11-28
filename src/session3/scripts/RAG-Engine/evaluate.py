"""
Unified Evaluation & Experiment Runner for Speculative RAG vs Plain RAG.

Merges:
  1. answer_matching.py  (strict/lenient phrase matching, token P/R/F1, Wilson CI)
  2. eval_2.py           (experimental evaluation writing to JSON-experiment-results/run_<timestamp>/)
  3. evaluate.py         (standard evaluation writing to JSON-evaluation-results/ with full traces)

Modes
  * Default (standard mode): runs the exact logic of `evaluate.py`, writing to
    `JSON-evaluation-results/` (`eval_results.json`, `eval_report.md`, `eval_trace.md`,
    `eval_retrieval_trace.md`).
  * `--experiment` (or any experiment-only flag: `--out-dir`, `--subsets`, `--data-types`,
    `--categories`, `--retrieval-only`, `--skip-index`): runs the exact logic of
    `eval_2.py` using the integrated `answer_matching` helpers, writing to
    `JSON-experiment-results/run_<timestamp>/` (`report.md`, `results.json`,
    `per_question.csv`, `ground_truth_used.json`).
"""
import argparse
import csv
import json
import logging
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from math import comb, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
SESSION_DIR = HERE.parents[2] if len(HERE.parents) > 2 else HERE.parent
SRC_DIR = HERE.parents[3] if len(HERE.parents) > 3 else HERE.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

try:
    from logging_config import setup_logging  # noqa: E402
except ImportError:
    setup_logging = None

from Speculative_RAG import (  # noqa: E402
    build_index,
    list_documents,
    retrieve,
    cluster,
    build_subsets,
    draft,
    run_drafts,
    verify,
    count_question_tokens,
    count_output_tokens,
    MIN_INTERVAL,
    DEFAULT_RETRIEVAL_K,
    DEFAULT_N_CLUSTERS,
    DEFAULT_N_SUBSETS,
    DRAFT_MODEL,
    DRAFT_REASONING,
    VERIFY_MODEL,
)


# =========================================================================== #
# SECTION 1: answer_matching.py (unchanged logic, exposed as `am` & top-level)
# =========================================================================== #
_AM_ARABIC_MARKS = re.compile(r"[\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")   # diacritics + tatweel
_AM_ARABIC_FOLD = str.maketrans({
    "\u0623": "\u0627", "\u0625": "\u0627", "\u0622": "\u0627", "\u0671": "\u0627",  # alef forms -> alef
    "\u0649": "\u064a",                                                              # alef maqsura -> ya
    "\u0629": "\u0647",                                                              # ta marbuta -> ha
    **{chr(0x0660 + i): str(i) for i in range(10)},                                  # Arabic-Indic digits
    **{chr(0x06F0 + i): str(i) for i in range(10)},                                  # Persian digits
})
_AM_THOUSANDS = re.compile(r"(?<=\d)[,\u060c\u066c](?=\d{3}(?!\d))")   # 1,388  1،388  1٬388
_AM_DECIMAL = re.compile(r"(?<=\d)[.,\u066b](?=\d)")                    # 56.2   56,2   56٫2
_AM_NON_WORD = re.compile(r"[^\w\u0600-\u06ff]+", re.UNICODE)
_AM_HAS_ARABIC = re.compile(r"[\u0600-\u06ff]")


def norm(text):
    """Normalise text for matching (see module docstring)."""
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    text = _AM_ARABIC_MARKS.sub("", text).translate(_AM_ARABIC_FOLD)
    text = _AM_THOUSANDS.sub("", text)
    text = _AM_DECIMAL.sub("_", text)          # "_" is a word character, so 56.2 stays one token
    return _AM_NON_WORD.sub(" ", text).strip()


@lru_cache(maxsize=4096)
def _phrase_regex(phrase):
    needle = norm(phrase)
    if not needle:
        return None
    if _AM_HAS_ARABIC.search(needle):
        return re.compile(re.escape(needle))
    # whole word/number: not glued to Latin letters, digits or "_" (Arabic letters may touch,
    # because Arabic attaches prefixes and suffixes: "و1388", "1388م")
    edge = r"[^\W\u0600-\u06ff]"
    return re.compile(rf"(?<!{edge})" + re.escape(needle) + rf"(?!{edge})")


def phrase_in(norm_text, phrase):
    """True if `phrase` occurs in already-normalised text."""
    rx = _phrase_regex(phrase)
    return bool(rx and rx.search(norm_text))


def match_group(text, alternatives, strict=False, normalized=False):
    """Return the first accepted phrasing found in text, or None.
    strict=True looks for the canonical (first) phrasing only."""
    norm_text = text if normalized else norm(text)
    for phrase in (alternatives[:1] if strict else alternatives):
        if phrase_in(norm_text, phrase):
            return phrase
    return None


def am_groups_found(text, groups, strict=False):
    """One bool per concept group (from answer_matching.py)."""
    norm_text = norm(text)
    return [match_group(norm_text, g, strict, normalized=True) is not None for g in groups]


def matched_phrases(text, groups, strict=False):
    """The phrasing that matched in each group (None where the group is missing)."""
    norm_text = norm(text)
    return [match_group(norm_text, g, strict, normalized=True) for g in groups]


def is_correct(text, groups, strict=False):
    return all(am_groups_found(text, groups, strict))


def concept_recall(text, groups, strict=False):
    found = am_groups_found(text, groups, strict)
    return sum(found) / len(found) if found else 0.0


def token_prf(answer, references):
    """SQuAD-style bag-of-words precision / recall / F1 of `answer` against the best-scoring
    reference phrase. Verbose answers lower precision: compare systems with each other."""
    pred = norm(answer).split()
    best = (0.0, 0.0, 0.0)
    for reference in references:
        ref = norm(reference).split()
        overlap = sum((Counter(pred) & Counter(ref)).values())
        if not pred or not ref or overlap == 0:
            continue
        p, r = overlap / len(pred), overlap / len(ref)
        f1 = 2 * p * r / (p + r)
        if f1 > best[2]:
            best = (p, r, f1)
    return best


def wilson(successes, n, z=1.96):
    """95% Wilson score interval for a proportion -> (low, high). Sensible for small n."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


class _AnswerMatchingNamespace:
    norm = staticmethod(norm)
    phrase_in = staticmethod(phrase_in)
    match_group = staticmethod(match_group)
    groups_found = staticmethod(am_groups_found)
    matched_phrases = staticmethod(matched_phrases)
    is_correct = staticmethod(is_correct)
    concept_recall = staticmethod(concept_recall)
    token_prf = staticmethod(token_prf)
    wilson = staticmethod(wilson)


am = _AnswerMatchingNamespace()


# =========================================================================== #
# SECTION 2: eval_2.py (Experimental Evaluation logic, completely unchanged)
# =========================================================================== #
exp_logger = logging.getLogger("experiment")

DEFAULT_GT = SESSION_DIR / "JSON-Test-cases" / "experiment_ground_truth.json"
DEFAULT_OUT_ROOT = SESSION_DIR / "JSON-experiment-results"
VERIFIER_DOWN_MARKERS = ("verifier quota is exhausted", "resource_exhausted", "verifier model")
SYSTEMS = (("speculative_rag", "Speculative RAG"), ("baseline", "Plain RAG"))
ZERO_SCORES = {"correct_strict": False, "correct_lenient": False, "concept_recall": 0.0,
               "matched_phrases": [], "token_precision": None, "token_recall": None, "token_f1": None}


def exp_concept_groups(item):
    """required_concepts, or the ground_truth phrase(s) as a single group."""
    groups = item.get("required_concepts")
    if groups:
        return groups
    truth = item["ground_truth"]
    return [[truth] if isinstance(truth, str) else list(truth)]


def exp_evidence_groups(item):
    return item.get("evidence_concepts") or exp_concept_groups(item)


def exp_source_key(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def exp_indexed_names():
    docs = list_documents()
    names = []
    for entry in docs:
        names.append(entry if isinstance(entry, str) else (entry.get("source") or entry.get("name")))
    return [n for n in names if n]


def exp_resolve_sources(items, names):
    """'xquad.en.json' and 'xquad_en.json' are the same document: match ignoring . _ - and case."""
    by_key = {exp_source_key(n): n for n in names}
    mapping, missing = {}, set()
    for item in items:
        src = item.get("source")
        if not src or src in mapping:
            continue
        if src in names:
            mapping[src] = src
        elif exp_source_key(src) in by_key:
            mapping[src] = by_key[exp_source_key(src)]
        else:
            missing.add(src)
    if missing:
        raise SystemExit(
            f"These sources are not indexed: {sorted(missing)}\n"
            f"Indexed documents: {sorted(names)}\n"
            "Put the files in the project's pdfs folder and run again (or drop --skip-index)."
        )
    return mapping


def exp_score_answer(answer, groups):
    scores = {
        "correct_strict": am.is_correct(answer, groups, strict=True),
        "correct_lenient": am.is_correct(answer, groups),
        "concept_recall": am.concept_recall(answer, groups),
        "matched_phrases": am.matched_phrases(answer, groups),
        "token_precision": None, "token_recall": None, "token_f1": None,
    }
    if len(groups) == 1:        # token P/R/F1 are only defined for single-fact questions
        p, r, f1 = am.token_prf(answer, groups[0])
        scores.update(token_precision=p, token_recall=r, token_f1=f1)
    return scores


def exp_retrieval_cutoffs(n_docs):
    return sorted({c for c in (1, 3, 5, 10) if c < n_docs} | {n_docs})


def exp_retrieval_scores(docs, groups, cutoffs):
    """Retrieval quality of the ranked chunk list; relevance comes from evidence_concepts."""
    n_groups = len(groups)
    per_chunk = [am.groups_found(doc, groups) for doc in docs]
    full_rank = next((r for r, found in enumerate(per_chunk, start=1) if all(found)), None)
    gains = [sum(found) / n_groups for found in per_chunk]
    ideal = sorted(gains, reverse=True)

    def dcg(values):
        return sum(g / np.log2(i + 2) for i, g in enumerate(values))

    at_k = {}
    for c in cutoffs:
        top = per_chunk[:c]
        covered = [any(found[g] for found in top) for g in range(n_groups)]
        best = dcg(ideal[:c])
        at_k[str(c)] = {
            "hit": any(all(found) for found in top),
            "concept_hit": all(covered),
            "recall": sum(covered) / n_groups,
            "precision_strict": sum(all(found) for found in top) / len(top) if top else 0.0,
            "precision_any": sum(any(found) for found in top) / len(top) if top else 0.0,
            "ndcg": dcg(gains[:c]) / best if best > 0 else 0.0,
        }
    return {
        "n_chunks": len(docs),
        "first_answer_bearing_rank": full_rank,
        "reciprocal_rank": 1.0 / full_rank if full_rank else 0.0,
        "chunk_groups_found": [[g + 1 for g, hit in enumerate(found) if hit] for found in per_chunk],
        "at_k": at_k,
    }


def exp_new_token_tracker(question):
    tracker = {"question_tokens": count_question_tokens(question)}
    for prefix in ("draft", "verifier"):
        tracker.update({f"{prefix}_openrouter_input": 0, f"{prefix}_openrouter_output": 0,
                        f"{prefix}_openrouter_cost": 0.0,
                        f"{prefix}_openrouter_cost_provider_reported_calls": 0,
                        f"{prefix}_openrouter_cost_estimated_calls": 0})
    return tracker


def exp_run_question(item, source, k, n_clusters, n_subsets, retrieval_only):
    question = item["question"]
    groups, ev_groups = exp_concept_groups(item), exp_evidence_groups(item)
    base = {key: item.get(key) for key in (
        "id", "question", "ground_truth", "level", "data_type", "category", "qa_id",
        "question_language", "doc_language", "cross_language")}
    base.update(source=source, canonical_groups=[g[0] for g in groups])

    docs, metas, embeddings, distances = retrieve(question, k=k, return_distances=True, source=source)
    if not docs:
        return {**base, "status": "no_retrieval"}
    rm = exp_retrieval_scores(docs, ev_groups, exp_retrieval_cutoffs(len(docs)))
    row = {**base, "status": "ok", "retrieval": {
        **rm, "retrieved": [
            {"rank": i, "distance": float(distances[i - 1]) if distances is not None else None,
             "holds_groups": rm["chunk_groups_found"][i - 1],
             "snippet": " ".join(str(doc).split())[:220]}
            for i, doc in enumerate(docs, start=1)]}}
    if retrieval_only:
        return row

    tracker = exp_new_token_tracker(question)

    # --- Speculative RAG ----------------------------------------------------- #
    try:
        started = time.perf_counter()
        labels = cluster(embeddings, n_clusters=n_clusters)
        subsets = build_subsets(docs, labels, n_subsets=n_subsets, distances=distances, embeddings=embeddings)
        drafts = run_drafts(question, subsets, tracker)
        if all(d.get("failed") for d in drafts):
            raise RuntimeError("All drafts failed (drafting model timed out or returned empty replies)")
        scores, best, tie_reason, final = verify(question, drafts, subsets, token_tracker=tracker)
        draft_scores = [exp_score_answer(d["answer"], groups) for d in drafts]
        row["speculative_rag"] = {
            "status": "ok", "answer": final, "scores": exp_score_answer(final, groups),
            "draft_answers": [d["answer"] for d in drafts], "verifier_scores": scores,
            "best_draft_index": best, "verifier_decision": tie_reason,
            "oracle_lenient": any(s["correct_lenient"] for s in draft_scores),
            "oracle_strict": any(s["correct_strict"] for s in draft_scores),
            "seconds": time.perf_counter() - started,
        }
    except Exception as error:
        if any(t in str(error).lower() for t in VERIFIER_DOWN_MARKERS):
            raise
        exp_logger.exception("Speculative RAG failed for %s", item.get("id"))
        row["speculative_rag"] = {"status": "error", "error": f"{type(error).__name__}: {error}",
                                  "answer": "", "scores": dict(ZERO_SCORES),
                                  "oracle_lenient": False, "oracle_strict": False, "seconds": 0.0}

    # --- Plain RAG baseline -------------------------------------------------- #
    started = time.perf_counter()
    try:
        answer = draft(question, docs, draft_idx="baseline", token_tracker=tracker)["answer"]
        row["baseline"] = {"status": "ok", "answer": answer, "scores": exp_score_answer(answer, groups),
                           "seconds": time.perf_counter() - started}
    except Exception as error:
        if any(t in str(error).lower() for t in VERIFIER_DOWN_MARKERS):
            raise
        exp_logger.exception("Plain RAG failed for %s", item.get("id"))
        row["baseline"] = {"status": "error", "error": f"{type(error).__name__}: {error}",
                           "answer": "", "scores": dict(ZERO_SCORES), "seconds": 0.0}

    row["llm_usage"] = {**tracker, "total_llm_cost_usd":
                        tracker["draft_openrouter_cost"] + tracker["verifier_openrouter_cost"]}
    return row


def exp_mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else 0.0


def pct(x):
    return f"{x:.1%}"


def pct_ci(successes, n):
    if not n:
        return "-"
    lo, hi = am.wilson(successes, n)
    return f"{successes / n:.1%} ({lo:.0%}-{hi:.0%})"


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def sign_test_p(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(wins, losses) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def exp_scores_of(row, key):
    return (row.get(key) or {}).get("scores") or ZERO_SCORES


def exp_at(row, cutoff):
    """Retrieval metrics at a cutoff (a question with fewer chunks uses its largest cutoff)."""
    table = row["retrieval"]["at_k"]
    keys = sorted(int(c) for c in table)
    usable = [c for c in keys if c <= cutoff]
    return table[str(usable[-1] if usable else keys[0])]


def exp_system_summary(rows, key):
    sc = [exp_scores_of(r, key) for r in rows]
    n = len(sc)
    strict = sum(s["correct_strict"] for s in sc)
    lenient = sum(s["correct_lenient"] for s in sc)
    single = [s for s in sc if s.get("token_f1") is not None]
    return {
        "n": n, "strict": strict, "lenient": lenient,
        "recall": exp_mean(s["concept_recall"] for s in sc),
        "tok_p": exp_mean(s["token_precision"] for s in single), "tok_r": exp_mean(s["token_recall"] for s in single),
        "tok_f1": exp_mean(s["token_f1"] for s in single), "n_single": len(single),
        "seconds": exp_mean((r.get(key) or {}).get("seconds") for r in rows),
        "errors": sum((r.get(key) or {}).get("status") == "error" for r in rows),
    }


def exp_retrieval_section(rows, top, heading="## Retrieval quality (no LLM involved)"):
    out = ["", heading, ""]
    if not rows:
        return out + ["No retrieval metrics were recorded."]
    cutoffs = sorted({int(c) for r in rows for c in r["retrieval"]["at_k"]})
    table = [[f"top-{c}"] + [pct(exp_mean(exp_at(r, c)[m] for r in rows)) for m in
                              ("hit", "concept_hit", "recall", "precision_strict", "precision_any", "ndcg")]
             for c in cutoffs]
    out.append(md_table(["Cutoff", "Hit@n", "Concept hit@n", "Concept recall@n",
                         "Precision@n (strict)", "Precision@n (any group)", "nDCG@n"], table))
    ranks = [r["retrieval"]["first_answer_bearing_rank"] for r in rows if r["retrieval"]["first_answer_bearing_rank"]]
    out += ["", f"- **MRR**: **{exp_mean(r['retrieval']['reciprocal_rank'] for r in rows):.3f}**",
            f"- Questions where one chunk holds all the evidence: **{len(ranks)}** of {len(rows)} "
            f"(mean rank of that chunk {exp_mean(ranks):.2f}, median {float(np.median(ranks)) if ranks else 0:.0f})",
            f"- Questions where no retrieved chunk holds all the evidence at top-{top}: "
            f"**{sum(not exp_at(r, top)['hit'] for r in rows)}**"]

    groups = []
    for label, keyfn in (("Data type", lambda r: r.get("data_type")), ("Language pair", exp_language_pair),
                         ("Category", lambda r: r.get("category"))):
        values = sorted({keyfn(r) for r in rows if keyfn(r)})
        if len(values) > 1:
            for v in values:
                g = [r for r in rows if keyfn(r) == v]
                groups.append([label, f"{v} ({len(g)})", pct(exp_mean(exp_at(r, 5)["hit"] for r in g)),
                               pct(exp_mean(exp_at(r, top)["hit"] for r in g)), pct(exp_mean(exp_at(r, top)["concept_hit"] for r in g)),
                               pct(exp_mean(exp_at(r, 5)["precision_strict"] for r in g)),
                               f"{exp_mean(r['retrieval']['reciprocal_rank'] for r in g):.3f}"])
    if groups:
        out += ["", "**Retrieval by group:**", "", md_table(
            ["Split", "Group", "Hit@5", f"Hit@{top}", f"Concept hit@{top}", "Precision@5 (strict)", "MRR"], groups)]
    return out


def exp_language_pair(row):
    ql, dl = row.get("question_language"), row.get("doc_language")
    return f"{ql}->{dl}" if ql and dl else None


def exp_breakdown_table(rows, label, keyfn, top):
    values = sorted({keyfn(r) for r in rows if keyfn(r)})
    table = []
    for v in values:
        g = [r for r in rows if keyfn(r) == v]
        s, b = exp_system_summary(g, "speculative_rag"), exp_system_summary(g, "baseline")
        table.append([f"{v}", len(g), pct(s["lenient"] / len(g)), pct(b["lenient"] / len(g)),
                      pct(s["recall"]), pct(b["recall"]), pct(exp_mean(exp_at(r, top)["hit"] for r in g)),
                      f"{exp_mean(r['retrieval']['reciprocal_rank'] for r in g):.3f}"])
    return ["", f"**By {label}:**", "", md_table(
        [label.title(), "N", "Spec. accuracy", "Plain accuracy", "Spec. concept recall",
         "Plain concept recall", f"Retrieval hit@{top}", "MRR"], table)]


def exp_build_report(meta, results):
    ok = [r for r in results if r.get("status") == "ok"]
    top = meta["k"]
    out = ["# Experimental evaluation: Speculative RAG vs Plain RAG", "",
           f"Run **{meta['run_id']}** | questions completed **{len(ok)}** of {meta['n_selected']} selected "
           f"({meta['n_in_file']} in the ground-truth file) | retrieval k = {top} | clusters = {meta['clusters']} "
           f"| subsets = {meta['subsets']}",
           f"Drafting model `{meta['draft_model']}` (reasoning: {meta['draft_reasoning']}) | "
           f"verifier `{meta['verify_model']}` | ground truth `{meta['ground_truth']}`"]
    not_ok = [r for r in results if r.get("status") != "ok"]
    if not_ok:
        out.append(f"\n**{len(not_ok)} question(s) did not complete** (no chunks retrieved or an error): "
                   + ", ".join(str(r.get("id")) for r in not_ok))
    if not ok:
        return "\n".join(out + ["", "No completed questions, so no metrics can be calculated."])

    if meta["retrieval_only"]:
        out += ["", "_Retrieval-only run: no answers were generated, so only retrieval metrics follow._"]
        out += exp_retrieval_section(ok, top, "## 1. Retrieval quality (no LLM involved)")
        out += exp_glossary()
        return "\n".join(out)

    s, b = exp_system_summary(ok, "speculative_rag"), exp_system_summary(ok, "baseline")
    n = len(ok)
    oracle = sum((r.get("speculative_rag") or {}).get("oracle_lenient", False) for r in ok)
    head = []
    for name, sm in (("Speculative RAG", s), ("Plain RAG (baseline)", b)):
        head.append([name, pct_ci(sm["lenient"], n), pct(sm["strict"] / n), pct(sm["recall"]),
                     pct(sm["tok_p"]), pct(sm["tok_r"]), pct(sm["tok_f1"]), f"{sm['seconds']:.1f}"])
    out += ["", "## 1. Headline results", "",
            md_table(["System", "Accuracy, lenient (95% CI)", "Accuracy, strict", "Concept recall",
                      "Token precision", "Token recall", "Token F1", "Avg sec"], head), "",
            f"Token precision / recall / F1 cover the {s['n_single']} single-fact questions. "
            f"Speculative RAG oracle accuracy (at least one of its drafts correct, lenient): "
            f"**{pct_ci(oracle, n)}**. Generation errors: Speculative {s['errors']}, Plain {b['errors']} "
            f"(counted as wrong)."]

    # -- phrase mismatch --------------------------------------------------------- #
    out += ["", "## 2. How much did accepting alternative phrasings matter?", "",
            "Strict accepts only the canonical phrasing; lenient accepts every phrasing listed in the "
            "ground truth. The gap is the number of correct answers a single fixed phrase would have "
            "marked wrong.", ""]
    mm_rows = []
    for key, name in SYSTEMS:
        sm = exp_system_summary(ok, key)
        gap = [r for r in ok if exp_scores_of(r, key)["correct_lenient"] and not exp_scores_of(r, key)["correct_strict"]]
        shown = "; ".join(f"{r['id']}: " + " + ".join(str(p) for p in exp_scores_of(r, key)["matched_phrases"]
                                                       if p is not None) for r in gap[:12])
        mm_rows.append([name, pct(sm["strict"] / n), pct(sm["lenient"] / n), len(gap),
                        shown + (" ..." if len(gap) > 12 else "")])
    out.append(md_table(["System", "Strict", "Lenient", "Rescued by a variant", "Which variant matched"], mm_rows))

    # -- breakdowns ---------------------------------------------------------------- #
    out += ["", "## 3. Results by question type"]
    out += exp_breakdown_table(ok, "data type", lambda r: r.get("data_type"), top)
    out += exp_breakdown_table(ok, "language pair", exp_language_pair, top)
    out += exp_breakdown_table(ok, "level", lambda r: r.get("level"), top)
    out += exp_breakdown_table(ok, "category", lambda r: r.get("category"), top)

    # -- head to head ---------------------------------------------------------------- #
    wins = sum(exp_scores_of(r, "speculative_rag")["correct_lenient"] and not exp_scores_of(r, "baseline")["correct_lenient"] for r in ok)
    losses = sum(exp_scores_of(r, "baseline")["correct_lenient"] and not exp_scores_of(r, "speculative_rag")["correct_lenient"] for r in ok)
    out += ["", "## 4. Head-to-head (lenient accuracy)", "",
            md_table(["Speculative better", "Plain RAG better", "Same outcome", "Exact sign test p"],
                     [[wins, losses, n - wins - losses, f"{sign_test_p(wins, losses):.3f}"]]), "",
            "With a small question set a gap of a few questions is usually not significant: look at the "
            "p-value and the confidence intervals before drawing conclusions."]

    out += exp_retrieval_section(ok, top, "## 5. Retrieval quality (no LLM involved)")

    # -- usage ----------------------------------------------------------------------- #
    usage = [r["llm_usage"] for r in ok if r.get("llm_usage")]
    if usage:
        out += ["", "## 6. LLM usage and cost", "",
                f"- Drafting (`{meta['draft_model']}`): {sum(u['draft_openrouter_input'] for u in usage):,} input / "
                f"{sum(u['draft_openrouter_output'] for u in usage):,} output tokens, "
                f"${sum(u['draft_openrouter_cost'] for u in usage):.6f}",
                f"- Verification (`{meta['verify_model']}`): {sum(u['verifier_openrouter_input'] for u in usage):,} input / "
                f"{sum(u['verifier_openrouter_output'] for u in usage):,} output tokens, "
                f"${sum(u['verifier_openrouter_cost'] for u in usage):.6f}",
                f"- **Total LLM cost: ${sum(u['total_llm_cost_usd'] for u in usage):.6f}** over {len(usage)} questions "
                "(embedding costs are not included)"]

    # -- per question ---------------------------------------------------------------- #
    def mark(row, key):
        sc = exp_scores_of(row, key)
        return "✓" if sc["correct_strict"] else ("✓*" if sc["correct_lenient"] else "✗")

    out += ["", "## 7. Per-question results", "",
            "✓ = correct with the canonical phrasing, ✓* = correct only through an alternative phrasing, ✗ = wrong.",
            "", md_table(["ID", "Type", "Category", "Lang", "Speculative", "Plain", "1st relevant chunk", "Recall (spec.)"],
                        [[r["id"], r.get("data_type", "")[:5], r.get("category", ""), exp_language_pair(r) or "",
                          mark(r, "speculative_rag"), mark(r, "baseline"),
                          f"#{r['retrieval']['first_answer_bearing_rank']}" if r["retrieval"]["first_answer_bearing_rank"] else "none",
                          pct(exp_scores_of(r, "speculative_rag")["concept_recall"])] for r in ok])]

    wrong = [r for r in ok if not (exp_scores_of(r, "speculative_rag")["correct_lenient"]
                                   and exp_scores_of(r, "baseline")["correct_lenient"])]
    if wrong:
        out += ["", "## 8. Questions where a system was wrong", ""]
        for r in wrong:
            first = r["retrieval"]["first_answer_bearing_rank"]
            out += [f"**{r['id']}** ({r.get('category')}, {exp_language_pair(r)}) {r['question']}",
                    f"- expected: `{r['ground_truth']}` | first chunk with all evidence: "
                    f"{('#' + str(first)) if first else 'none retrieved'}",
                    f"- Speculative: {mark(r, 'speculative_rag')} {exp_clip(r['speculative_rag'].get('answer') or r['speculative_rag'].get('error'))}",
                    f"- Plain: {mark(r, 'baseline')} {exp_clip(r['baseline'].get('answer') or r['baseline'].get('error'))}", ""]

    out += exp_glossary()
    return "\n".join(out)


def exp_clip(text, limit=220):
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit].rstrip() + " ..."


def exp_glossary():
    return ["", "## Metric definitions", "",
            md_table(["Metric", "Meaning"], [
                ["Accuracy (lenient)", "Share of questions whose answer contains one accepted phrasing of EVERY required fact. Whole-word matching, so 136 does not match 1136."],
                ["Accuracy (strict)", "Same, but only the canonical (first) phrasing of each fact is accepted."],
                ["Concept recall (answer)", "Average share of the required facts found in the answer (partial credit for multi-fact questions)."],
                ["Token precision / recall / F1", "SQuAD-style word overlap with the best accepted phrasing, single-fact questions only. Long answers lower precision, so use it to compare systems, not to expect 100%."],
                ["Oracle accuracy", "At least one of the drafts was correct: the ceiling the verifier could reach."],
                ["Hit@n", "A single chunk among the top n holds ALL the evidence."],
                ["Concept hit@n / recall@n", "The top n chunks TOGETHER hold all (hit) / the average share of (recall) the evidence facts."],
                ["Precision@n (strict)", "Share of the top n chunks that hold ALL the evidence. Low by design when n is large: usually only 1-2 chunks can hold the answer."],
                ["Precision@n (any group)", "Share of the top n chunks that hold at least one evidence fact."],
                ["nDCG@n", "Ranking quality inside the retrieved set (1.0 = the most useful chunks come first)."],
                ["MRR", "Mean of 1 / rank of the first chunk holding all the evidence."],
                ["95% CI", "Wilson score interval. With few questions it is wide: that is the honest uncertainty."],
            ]),
            "", "Relevance of a chunk is judged from `evidence_concepts` (a proxy for human gold-chunk labels): "
            "for CSV questions the film title AND the value, for text questions the answer-bearing sentence."]


def exp_write_csv(path, results):
    cols = ["id", "data_type", "category", "level", "question_language", "doc_language", "cross_language",
            "source", "question", "ground_truth", "first_relevant_rank", "reciprocal_rank", "hit_at_k",
            "spec_strict", "spec_lenient", "spec_concept_recall", "spec_token_f1", "spec_oracle",
            "plain_strict", "plain_lenient", "plain_concept_recall", "plain_token_f1",
            "spec_answer", "plain_answer", "spec_seconds", "plain_seconds", "llm_cost_usd"]
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for r in results:
            row = {c: r.get(c, "") for c in ("id", "data_type", "category", "level", "question_language",
                                            "doc_language", "cross_language", "source", "question", "ground_truth")}
            if r.get("status") == "ok":
                ret = r["retrieval"]
                top = max(int(c) for c in ret["at_k"])
                row.update(first_relevant_rank=ret["first_answer_bearing_rank"] or "", reciprocal_rank=f"{ret['reciprocal_rank']:.4f}",
                           hit_at_k=ret["at_k"][str(top)]["hit"])
                for prefix, key in (("spec", "speculative_rag"), ("plain", "baseline")):
                    if key in r:
                        sc = exp_scores_of(r, key)
                        row.update({f"{prefix}_strict": sc["correct_strict"], f"{prefix}_lenient": sc["correct_lenient"],
                                    f"{prefix}_concept_recall": f"{sc['concept_recall']:.3f}",
                                    f"{prefix}_token_f1": "" if sc["token_f1"] is None else f"{sc['token_f1']:.3f}",
                                    f"{prefix}_answer": exp_clip(r[key].get("answer"), 600),
                                    f"{prefix}_seconds": f"{r[key].get('seconds', 0):.1f}"})
                row["spec_oracle"] = (r.get("speculative_rag") or {}).get("oracle_lenient", "")
                row["llm_cost_usd"] = f"{(r.get('llm_usage') or {}).get('total_llm_cost_usd', 0):.8f}"
            writer.writerow(row)


def exp_make_run_dir(root):
    root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path, n = root / f"run_{stamp}", 1
    while path.exists():                     # never reuse (and so never append to) an existing folder
        n += 1
        path = root / f"run_{stamp}_{n}"
    path.mkdir()
    return path


def run_experiment(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--experiment", action="store_true", help="run experimental evaluation mode")
    ap.add_argument("--ground-truth", default=str(DEFAULT_GT), help="ground-truth json (default: %(default)s)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_ROOT), help="parent folder for run folders (default: %(default)s)")
    ap.add_argument("--k", type=int, default=DEFAULT_RETRIEVAL_K, help="chunks to retrieve (default %(default)s)")
    ap.add_argument("--clusters", type=int, default=DEFAULT_N_CLUSTERS)
    ap.add_argument("--subsets", type=int, default=DEFAULT_N_SUBSETS)
    ap.add_argument("--ids", nargs="*", help="only these question ids")
    ap.add_argument("--data-types", nargs="*", choices=["structured", "unstructured"])
    ap.add_argument("--categories", nargs="*", help="only these categories, e.g. year director name cross_language")
    ap.add_argument("--levels", nargs="*", help="only these levels: easy medium hard")
    ap.add_argument("--limit", type=int, help="only the first N selected questions")
    ap.add_argument("--retrieval-only", action="store_true", help="retrieval metrics only, no drafting or verification")
    ap.add_argument("--skip-index", action="store_true", help="do not call build_index() first (index already built)")
    args = ap.parse_args(argv)

    gt_path = Path(args.ground_truth)
    items = json.loads(gt_path.read_text(encoding="utf-8"))
    n_in_file = len(items)
    for flag, field in ((args.ids, "id"), (args.data_types, "data_type"),
                        (args.categories, "category"), (args.levels, "level")):
        if flag:
            items = [i for i in items if i.get(field) in set(flag)]
    if args.limit:
        items = items[:args.limit]
    if not items:
        raise SystemExit("No questions selected.")

    if not args.skip_index:
        build_index()
    mapping = exp_resolve_sources(items, exp_indexed_names())

    run_dir = exp_make_run_dir(Path(args.out_dir))
    meta = {"run_id": run_dir.name, "ground_truth": str(gt_path), "n_in_file": n_in_file, "n_selected": len(items),
            "k": args.k, "clusters": args.clusters, "subsets": args.subsets, "draft_model": DRAFT_MODEL,
            "draft_reasoning": DRAFT_REASONING, "verify_model": VERIFY_MODEL, "retrieval_only": args.retrieval_only,
            "source_map": mapping, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    used = [{**i, "source": mapping.get(i.get("source"), i.get("source"))} for i in items]
    (run_dir / "ground_truth_used.json").write_text(json.dumps(used, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Run folder: {run_dir}\nLoaded {len(items)} of {n_in_file} questions | k={args.k} | "
          f"{'retrieval only' if args.retrieval_only else f'draft={DRAFT_MODEL}, verifier={VERIFY_MODEL}'}", flush=True)

    results = []
    for index, item in enumerate(items, start=1):
        label = f"[{index}/{len(items)}] {item['id']}"
        print(f"{label} {exp_clip(item['question'], 90)}", flush=True)
        try:
            row = exp_run_question(item, mapping.get(item.get("source")), args.k, args.clusters, args.subsets,
                                   args.retrieval_only)
            results.append(row)
            if row.get("status") == "ok":
                first = row["retrieval"]["first_answer_bearing_rank"]
                line = f"    retrieval: first relevant chunk {('#' + str(first)) if first else 'NOT retrieved'}"
                if not args.retrieval_only:
                    sp, pl = exp_scores_of(row, "speculative_rag"), exp_scores_of(row, "baseline")
                    flag = lambda s: "correct" if s["correct_lenient"] else "wrong"
                    line += f" | Speculative {flag(sp)} | Plain {flag(pl)} | {row['speculative_rag'].get('seconds', 0):.1f}s"
                print(line, flush=True)
        except Exception as error:
            exp_logger.exception("Question %s failed", item.get("id"))
            results.append({"id": item.get("id"), "question": item["question"], "status": "error", "error": str(error)})
            if any(t in str(error).lower() for t in VERIFIER_DOWN_MARKERS):
                print("Stopping: the verifier is unavailable or credits are exhausted.")
                break
        (run_dir / "results.json").write_text(
            json.dumps({"meta": meta, "results": results}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (run_dir / "results.json").write_text(
        json.dumps({"meta": meta, "results": results}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    report = exp_build_report(meta, results)
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    exp_write_csv(run_dir / "per_question.csv", results)
    print("\n" + report)
    print(f"\nAll files are in: {run_dir}")


# =========================================================================== #
# SECTION 3: evaluate.py (Standard Evaluation logic, completely unchanged)
# =========================================================================== #
logger = logging.getLogger("evaluate")

EVAL_PATH = SESSION_DIR / "JSON-Test-cases/cluster_comparison_ground_truth.json"
RESULTS_PATH = SESSION_DIR / "JSON-evaluation-results/eval_results.json"
REPORT_PATH = RESULTS_PATH.with_name("eval_report.md")

K = DEFAULT_RETRIEVAL_K
N_SUBSETS = DEFAULT_N_SUBSETS
N_CLUSTERS = DEFAULT_N_CLUSTERS
TRACE = True            # print a human-readable trace of every step (see --quiet)
TRACE_CHARS = 0         # 0 = show every chunk in full; set --chunk-chars N to clip the terminal
TRACE_PATH = RESULTS_PATH.with_name("eval_trace.md")
# Retrieval evaluation gets its own file so eval_trace.md is never overwritten by it.
RETRIEVAL_TRACE_PATH = RESULTS_PATH.with_name("eval_retrieval_trace.md")
RETRIEVAL_SNIPPET_CHARS = 160
TRACE_RETRIEVAL_EVAL = os.getenv("TRACE_RETRIEVAL_EVAL", "1").strip().lower() not in (
    "0", "false", "no", "off")
MIRROR_TO_DOCKER_LOGS = os.getenv("MIRROR_TO_DOCKER_LOGS", "1").strip().lower() not in (
    "0", "false", "no", "off")


def contains(text, truths):
    """Return True if an accepted ground-truth phrase appears in text."""
    if isinstance(truths, str):
        truths = [truths]
    text_norm = _norm(text)
    for truth in truths:
        needle = _norm(truth)
        if needle and needle in text_norm:
            return True
    return False


def matches_item(text, item):
    """
    Require at least one phrase from every required_concepts group.
    This is stricter than a single substring but tolerates common paraphrases.
    Falls back to ground_truth phrase matching for older test-set records.
    """
    groups = item.get("required_concepts")
    if not groups:
        return contains(text, item["ground_truth"])
    normalized = _norm(text)
    for alternatives in groups:
        if not any(
            _norm(phrase) in normalized
            for phrase in alternatives
        ):
            return False
    return True


def stage(progress, method, text):
    """Always-visible stage line: which method (SUBSETS / PLAIN RAG) the model is
    working on right now. Goes to the terminal and the app log (so also to
    `docker compose logs`); it is NOT written to eval_trace.md or eval_retrieval_trace.md."""
    line = f">>> {progress}[{method}] {text}"
    print("  " + line, flush=True)
    logger.info(line)


def run_drafts_and_verification(question, subsets, token_tracker=None, method=None, progress=""):
    """Write one draft per evidence group with OpenRouter, then verify them with OpenRouter.
    `method` only controls the stage lines that are printed (e.g. "SUBSETS")."""
    if method:
        stage(progress, method, f"STAGE 1/2 drafting: {len(subsets)} drafts in parallel ...")
    drafts = run_drafts(question, subsets, token_tracker)
    if all(d.get("failed") for d in drafts):
        raise RuntimeError("All drafts failed (drafting model timed out or returned empty replies)")
    if method:
        stage(progress, method, f"STAGE 2/2 verifying: scoring {len(drafts)} drafts ...")
    scores, best, tie_reason, final_answer = verify(
        question, drafts, subsets, token_tracker=token_tracker,
    )
    return {
        "answer": final_answer,
        "drafts": drafts,
        "scores": scores,
        "best_draft_index": best,
        "verifier_decision": tie_reason,
    }


def concept_coverage(text, item):
    """Share of required_concepts groups found in text (1.0 = all groups)."""
    groups = item.get("required_concepts")
    if not groups:
        return 1.0 if matches_item(text, item) else 0.0
    found = sum(
        matches_item(text, {"required_concepts": [group], "ground_truth": item["ground_truth"]})
        for group in groups
    )
    return found / len(groups)


def concept_groups(item):
    """required_concepts, or the ground_truth phrases as one group of alternatives."""
    groups = item.get("required_concepts")
    if groups:
        return groups
    truths = item["ground_truth"]
    return [[truths] if isinstance(truths, str) else list(truths)]


_ARABIC_MARKS = re.compile(r"[\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")   # diacritics + tatweel
_ARABIC_FOLD = str.maketrans({
    "\u0623": "\u0627", "\u0625": "\u0627", "\u0622": "\u0627", "\u0671": "\u0627",  # alef forms -> alef
    "\u0649": "\u064a",                                                              # alef maqsura -> ya
    "\u0629": "\u0647",                                                              # ta marbuta -> ha
    **{chr(0x0660 + i): str(i) for i in range(10)},                                  # Arabic-Indic digits
    **{chr(0x06F0 + i): str(i) for i in range(10)},                                  # Persian digits
})


def _norm(text):
    """Casefold, fold Arabic spelling variants (diacritics, alef/ya/ta-marbuta, digits), drop punctuation."""
    text = _ARABIC_MARKS.sub("", str(text).casefold()).translate(_ARABIC_FOLD)
    return re.sub(r"[^\w\u0600-\u06ff]+", " ", text, flags=re.UNICODE).strip()


def evidence_item(item):
    """The item as seen by the *chunk* checks (retrieval metrics, subset coverage).

    Cross-language test cases have `required_concepts` written in the language of the
    question/answer, while the retrieved chunks are in the document's language. Such a
    case also carries `evidence_concepts` (document language); when present they replace
    `required_concepts` for every check made on chunks. Answers are always checked with
    `required_concepts`.
    """
    evidence = item.get("evidence_concepts")
    return {**item, "required_concepts": evidence} if evidence else item


def _has_phrase(norm_text, phrase):
    needle = _norm(phrase)
    return bool(needle) and needle in norm_text


def groups_found(text, groups):
    """One bool per concept group: does text contain at least one alternative of it?"""
    norm_text = _norm(text)
    return [any(_has_phrase(norm_text, phrase) for phrase in alternatives) for alternatives in groups]


def retrieval_cutoffs(n_docs):
    """Cutoffs reported for hit@n / recall@n: 1, 3, 5, 10 and the full retrieved set."""
    return sorted({c for c in (1, 3, 5, 10) if c < n_docs} | {n_docs})


def retrieval_metrics(docs, item, cutoffs):
    """
    Retrieval quality of the ranked chunk list, without gold chunk labels.
    A concept group counts as retrieved when any of its phrases appears in a chunk.
    """
    groups = concept_groups(evidence_item(item))
    n_groups = len(groups)
    per_chunk = [groups_found(doc, groups) for doc in docs]

    first_rank_per_group = [
        next((rank for rank, found in enumerate(per_chunk, start=1) if found[g]), None)
        for g in range(n_groups)
    ]
    full_chunk_rank = next(
        (rank for rank, found in enumerate(per_chunk, start=1) if all(found)), None
    )
    gains_all = [sum(found) / n_groups for found in per_chunk]
    ideal_order = sorted(gains_all, reverse=True)

    def dcg(gains):
        return sum(g / np.log2(i + 2) for i, g in enumerate(gains))

    at_k = {}
    for c in cutoffs:
        top = per_chunk[:c]
        covered = [any(found[g] for found in top) for g in range(n_groups)]
        ideal = dcg(ideal_order[:c])
        at_k[str(c)] = {
            "hit": any(all(found) for found in top),
            "concept_hit": all(covered),
            "recall": sum(covered) / n_groups,
            "precision": sum(any(found) for found in top) / len(top) if top else 0.0,
            "ndcg": dcg(gains_all[:c]) / ideal if ideal > 0 else 0.0,
        }

    missing = [groups[g][0] for g in range(n_groups) if first_rank_per_group[g] is None]
    return {
        "group_labels": [alternatives[0] for alternatives in groups],
        # 1-based concept group numbers held by each retrieved chunk, in rank order
        "chunk_groups_found": [[g + 1 for g, hit in enumerate(found) if hit] for found in per_chunk],
        "first_answer_bearing_rank": full_chunk_rank,
        "reciprocal_rank": 1.0 / full_chunk_rank if full_chunk_rank else 0.0,
        "rank_to_full_coverage": (
            max(first_rank_per_group) if all(r is not None for r in first_rank_per_group) else None
        ),
        "chunk_concept_matches": [sum(found) for found in per_chunk],
        "n_concept_groups": n_groups,
        "missing_concepts": missing,
        "at_k": at_k,
    }


def mean_pairwise_jaccard(position_sets):
    """Average overlap between subsets (0 = disjoint, 1 = identical)."""
    sets = [set(s) for s in position_sets]
    values = [
        len(a & b) / len(a | b)
        for i, a in enumerate(sets) for b in sets[i + 1:]
        if a | b
    ]
    return float(np.mean(values)) if values else 1.0


def positions_of(docs, subsets):
    return [[docs.index(doc) + 1 for doc in subset] for subset in subsets]


def cluster_sizes(labels):
    return {str(int(l)): int(sum(int(x) == int(l) for x in labels)) for l in sorted(set(labels))}


def build_subsets_timed(docs, labels, distances, embeddings):
    """Build chain subsets; return (subsets, seconds, error_text)."""
    started = time.perf_counter()
    try:
        subsets = build_subsets(
            docs, labels, n_subsets=N_SUBSETS, distances=distances, embeddings=embeddings,
        )
        return subsets, time.perf_counter() - started, None
    except Exception as error:
        logger.exception("Chain subset construction failed")
        return None, time.perf_counter() - started, str(error)


def subset_structure(positions, embeddings, distances):
    """Properties of the subsets themselves (no LLM needed), from 1-based chunk positions."""
    vectors = np.asarray(embeddings, dtype=float)
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    sims = []
    for pos in positions:
        idx = [p - 1 for p in pos]
        sims += [float(vectors[a] @ vectors[b]) for i, a in enumerate(idx) for b in idx[i + 1:]]
    used = sorted({p - 1 for pos in positions for p in pos})
    return {
        "distinct_chunks_used": len(used),
        "mean_subset_overlap": mean_pairwise_jaccard(positions),
        # mean cosine similarity between chunks inside one subset (lower = less repeated content)
        "intra_subset_similarity": float(np.mean(sims)) if sims else 0.0,
        # mean retrieval distance of the chunks used (lower = closer to the question)
        "mean_chunk_distance": (
            float(np.mean([float(distances[i]) for i in used]))
            if distances is not None and used else 0.0
        ),
    }


def score_speculative(item, subsets, positions, generated, construction_seconds,
                      generation_seconds, structure):
    final_correct = matches_item(generated["answer"], item)
    best = generated["best_draft_index"]
    return {
        "status": "ok",
        "answer": generated["answer"],
        "draft_answers": [d["answer"] for d in generated["drafts"]],
        "verifier_scores": generated["scores"],
        "best_draft_index": best,
        "verifier_decision": generated["verifier_decision"],
        "subset_chunk_positions": positions,
        "final_correct": final_correct,
        "oracle_draft_correct": any(matches_item(d["answer"], item) for d in generated["drafts"]),
        "subset_hit": any(matches_item(doc, evidence_item(item)) for subset in subsets for doc in subset),
        "answer_concept_recall": concept_coverage(generated["answer"], item),
        "best_subset_concept_coverage": max(
            concept_coverage(" ".join(subset), evidence_item(item)) for subset in subsets
        ),
        **structure,
        "subset_construction_seconds": construction_seconds,
        "draft_and_verification_seconds": generation_seconds,
    }


def failed_speculative(error):
    return {
        "status": "error", "error": error, "final_correct": False,
        "oracle_draft_correct": False, "subset_hit": False,
        "answer_concept_recall": 0.0, "best_subset_concept_coverage": 0.0,
        "distinct_chunks_used": 0, "mean_subset_overlap": 1.0,
        "intra_subset_similarity": 0.0, "mean_chunk_distance": 0.0,
        "subset_construction_seconds": 0.0, "draft_and_verification_seconds": 0.0,
    }


def _clip(text, full):
    text = " ".join(str(text).split())
    if full or TRACE_CHARS <= 0 or len(text) <= TRACE_CHARS:
        return text
    return text[:TRACE_CHARS].rstrip() + " ..."


def emit(build):
    """build(full) returns a list of lines. The terminal gets the clipped version,
    the trace file gets the complete one."""
    if not TRACE:
        return
    print("\n".join(build(False)), flush=True)
    with open(TRACE_PATH, "a", encoding="utf-8") as file:
        file.write("\n".join(build(True)) + "\n")


def _ids(positions):
    return " ".join(f"#{p}" for p in positions)


def trace_retrieval(docs, metas, distances, k):
    def build(full):
        lines = ["", f"  == RETRIEVED CHUNKS ({len(docs)} of k={k}, #1 = most similar) =="]
        for i, doc in enumerate(docs, start=1):
            dist = f"dist {float(distances[i - 1]):.3f}  " if distances is not None else ""
            src = (metas[i - 1] or {}).get("source", "?") if metas else "?"
            lines.append(f"  #{i:<2} {dist}[{src}]")
            lines.append(f"{_clip(doc, full)}")
        return lines
    emit(build)


def _stdout_is_container_log():
    """True when this process writes to the same stream `docker compose logs` reads (PID 1's stdout)."""
    try:
        mine, container = os.fstat(1), os.stat("/proc/1/fd/1")
        return (mine.st_dev, mine.st_ino) == (container.st_dev, container.st_ino)
    except OSError:
        return False


def _mirror_to_container_logs(text):
    """
    `docker compose logs` shows only what PID 1 writes. A script started with
    `docker compose exec backend python evaluate.py` writes to its own terminal instead,
    so copy the record to PID 1's stdout. Skipped when stdout already is the container log.
    """
    if not MIRROR_TO_DOCKER_LOGS or _stdout_is_container_log():
        return
    try:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open("/proc/1/fd/1", "a", encoding="utf-8") as stream:
            stream.write(f"{stamp} INFO evaluate: {text}\n")
    except OSError:
        pass  # not in a container, or no permission: the app log still has it


def emit_retrieval(lines):
    """One record per block: eval_retrieval_trace.md + app log (INFO) + docker compose logs."""
    if not TRACE_RETRIEVAL_EVAL:
        return
    text = "\n".join(lines)
    with open(RETRIEVAL_TRACE_PATH, "a", encoding="utf-8") as file:
        file.write(text + "\n\n")
    logger.info("%s", text)
    _mirror_to_container_logs(text)


def retrieval_trace_lines(item, docs, metas, distances, rm):
    labels = rm["group_labels"]
    lines = [
        f"### RETRIEVAL EVAL | {item.get('id', '?')} [{item.get('level', '?')}] {item['question']}",
        f"Required concept groups ({len(labels)}): "
        + "; ".join(f"G{i}={label}" for i, label in enumerate(labels, start=1)),
        "Retrieved chunks (#1 = most similar) and the concept groups each one holds:",
    ]
    for i, doc in enumerate(docs, start=1):
        dist = f"dist {float(distances[i - 1]):.3f}  " if distances is not None else ""
        src = (metas[i - 1] or {}).get("source", "?") if metas else "?"
        held = " ".join(f"G{g}" for g in rm["chunk_groups_found"][i - 1]) or "-"
        snippet = " ".join(str(doc).split())[:RETRIEVAL_SNIPPET_CHARS]
        lines.append(f"  #{i:<2} {dist}[{src}] holds: {held}")
        lines.append(f"      {snippet}")
    for c, m in rm["at_k"].items():
        lines.append(
            f"  @{c:<3} hit={'Y' if m['hit'] else 'n'}  concept_hit={'Y' if m['concept_hit'] else 'n'}  "
            f"recall={m['recall']:.2f}  precision={m['precision']:.2f}  ndcg={m['ndcg']:.2f}"
        )
    first = rm["first_answer_bearing_rank"]
    lines.append(
        f"  First chunk holding ALL groups: {('#' + str(first)) if first else 'none'}"
        f"  | reciprocal rank {rm['reciprocal_rank']:.3f}"
        f"  | rank to full coverage: {rm['rank_to_full_coverage'] or 'never'}"
    )
    if rm["missing_concepts"]:
        lines.append("  Never retrieved: " + "; ".join(rm["missing_concepts"]))
    return lines


def trace_clusters(docs, labels):
    def build(full):
        lines = ["", "  == K-MEANS CLUSTERS =="]
        for label in sorted({int(x) for x in labels}):
            members = [i for i, x in enumerate(labels, start=1) if int(x) == label]
            lines.append(f"  Cluster {label}  ({len(members)} chunks): {_ids(members)}")
            for i in members:
                lines.append(f"      #{i:<2} {_clip(docs[i - 1], full)}")
        return lines
    emit(build)


def trace_subsets(docs, labels, positions):
    def build(full):
        lines = ["", "  == SUBSETS =="]
        for n, pos in enumerate(positions, start=1):
            by_cluster = {}
            for p in pos:
                by_cluster.setdefault(int(labels[p - 1]), []).append(p)
            detail = "; ".join(f"cluster {c}: {_ids(v)}" for c, v in sorted(by_cluster.items()))
            lines.append(f"  Subset {n}: {_ids(pos)}   ({detail})")
            for p in pos:
                lines.append(f"      #{p:<2} {_clip(docs[p - 1], full)}")
        used = {p for pos in positions for p in pos}
        unused = [i for i in range(1, len(docs) + 1) if i not in used]
        lines.append(f"  Chunks used by at least one subset: {_ids(sorted(used))}")
        lines.append("  Chunks NOT given to any draft: " + (_ids(unused) if unused else "none"))
        return lines
    emit(build)


def trace_generation(generated, positions):
    def build(full):
        lines = ["", "  == DRAFTS AND VERIFICATION =="]
        for n, d in enumerate(generated["drafts"]):
            mark = "  <== selected" if n == generated["best_draft_index"] else ""
            lines.append(f"  Draft {n + 1}  (subset {n + 1}: {_ids(positions[n])})  "
                         f"verifier score {generated['scores'][n]}{mark}")
            lines.append(f"      Answer   : {_clip(d['answer'], full)}")
            lines.append(f"      Rationale: {_clip(d['rationale'], full)}")
        lines.append(f"  FINAL ANSWER: {_clip(generated['answer'], full)}")
        return lines
    emit(build)


def begin_trace_file(path, title):
    """Append a run header; create the file (with its title) only if it does not exist yet."""
    is_new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", encoding="utf-8") as file:
        if is_new:
            file.write(f"# {title}\n")
        file.write(f"\n## Run started {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")


def score_one_question(item, k, subsets_only, progress=""):
    question = item["question"]
    # Optional label from the test-case JSON (e.g. "question_language": "ar"); used only
    # for the per-language report, never for routing.
    language = item.get("question_language") or item.get("language")
    source = item.get("source") or None
    q_tokens = count_question_tokens(question)
    logger.info("Evaluating %s | question_tokens=%d", item.get("id", "?"), q_tokens)

    docs, metas, embeddings, distances = retrieve(
        question, k=k, return_distances=True, source=source
    )
    base = {
        "id": item.get("id"),
        "question": question,
        "level": item.get("level"),
        "topic": item.get("topic"),
        "ground_truth": item["ground_truth"],
        "source": source,
        "language": language,
        "doc_language": item.get("doc_language"),
        "cross_language": bool(item.get("cross_language")),
        "draft_model": DRAFT_MODEL,
        "verifier_model": VERIFY_MODEL,
    }
    if not docs:
        return {**base, "status": "no_retrieval"}

    labels = cluster(embeddings, n_clusters=N_CLUSTERS)

    rm = retrieval_metrics(docs, item, retrieval_cutoffs(len(docs)))
    retrieval_rank = rm["first_answer_bearing_rank"] or 0

    trace_retrieval(docs, metas, distances, k)
    emit_retrieval(retrieval_trace_lines(item, docs, metas, distances, rm))
    trace_clusters(docs, labels)

    if not subsets_only:
        stage(progress, "SUBSETS", f"building {N_SUBSETS} chain subsets from the K-Means clusters ...")
    subsets, construct_sec, error_msg = build_subsets_timed(docs, labels, distances, embeddings)
    positions = positions_of(docs, subsets) if subsets else None
    if subsets:
        trace_subsets(docs, labels, positions)

    record = {
        **base,
        "status": "ok",
        "retrieval": {
            "retrieved_chunks": len(docs),
            "answer_bearing_chunk_found": retrieval_rank > 0,
            "first_answer_bearing_rank": retrieval_rank or None,
            "reciprocal_rank": rm["reciprocal_rank"],
            "rank_to_full_coverage": rm["rank_to_full_coverage"],
            "n_concept_groups": rm["n_concept_groups"],
            "missing_concepts": rm["missing_concepts"],
            "chunk_concept_matches": rm["chunk_concept_matches"],
            "group_labels": rm["group_labels"],
            "chunk_groups_found": rm["chunk_groups_found"],
            "at_k": rm["at_k"],
            "cluster_sizes": cluster_sizes(labels),
        },
    }
    if subsets_only:
        record["speculative_rag"] = (
            {"subset_positions": positions, "subset_error": None,
             **subset_structure(positions, embeddings, distances)}
            if subsets else {"subset_positions": None, "subset_error": error_msg}
        )
        record["subset_positions"] = record["speculative_rag"].get("subset_positions")
        record["subset_error"] = record["speculative_rag"].get("subset_error")
        emit(lambda full: ["  " + "-" * 70])
        return record

    token_tracker = {
        "question_tokens": q_tokens,
        "draft_openrouter_input": 0,
        "draft_openrouter_output": 0,
        "draft_openrouter_cost": 0.0,
        "draft_openrouter_cost_provider_reported_calls": 0,
        "draft_openrouter_cost_estimated_calls": 0,
        "verifier_openrouter_input": 0,
        "verifier_openrouter_output": 0,
        "verifier_openrouter_cost": 0.0,
        "verifier_openrouter_cost_provider_reported_calls": 0,
        "verifier_openrouter_cost_estimated_calls": 0,
    }

    # --- Speculative RAG (chain subsets) --------------------------------- #
    if not subsets:
        record["speculative_rag"] = failed_speculative(error_msg)
    else:
        structure = subset_structure(positions, embeddings, distances)
        try:
            started = time.perf_counter()
            generated = run_drafts_and_verification(
                question, subsets, token_tracker=token_tracker, method="SUBSETS", progress=progress
            )
            seconds_spec = time.perf_counter() - started
            trace_generation(generated, positions)
            record["speculative_rag"] = score_speculative(
                item, subsets, positions, generated, construct_sec, seconds_spec, structure
            )
        except Exception as error:
            # A failed subsets run must not stop the plain-RAG stage.
            if any(t in str(error).lower() for t in VERIFIER_DOWN_MARKERS):
                raise
            logger.exception("Subsets run failed for %s", item.get("id"))
            record["speculative_rag"] = failed_speculative(f"{type(error).__name__}: {error}")
    spec = record["speculative_rag"]
    if spec.get("status") == "ok":
        stage(progress, "SUBSETS", f"DONE in {construct_sec + spec['draft_and_verification_seconds']:.1f}s "
              f"-> {'CORRECT' if spec['final_correct'] else 'wrong'}")
    else:
        stage(progress, "SUBSETS", f"FAILED: {spec.get('error')}")

    # --- Plain RAG baseline ---------------------------------------------- #
    stage(progress, "PLAIN RAG", "STAGE 1/1 drafting from all retrieved chunks ...")
    started = time.perf_counter()
    try:
        baseline_answer = draft(
            question,
            docs,
            draft_idx="baseline",
            token_tracker=token_tracker,
        )["answer"]
        baseline_error = None
    except Exception as error:
        if any(t in str(error).lower() for t in VERIFIER_DOWN_MARKERS):
            raise
        logger.exception("Plain RAG failed for %s", item.get("id"))
        baseline_answer, baseline_error = "", f"{type(error).__name__}: {error}"
        stage(progress, "PLAIN RAG", f"FAILED: {error}")
    emit(lambda full: ["", "  == PLAIN RAG (all retrieved chunks in one prompt) ==",
                       f"  Answer: {_clip(baseline_answer, full)}"])
    record["baseline"] = {
        "answer": baseline_answer,
        "correct": matches_item(baseline_answer, item),
        "answer_concept_recall": concept_coverage(baseline_answer, item),
        "seconds": time.perf_counter() - started,
        **({"status": "error", "error": baseline_error} if baseline_error else {}),
    }

    logger.info(
        "[EVAL TOKEN SUMMARY | %s] question_tokens=%d | final_answer_tokens=%d | "
        "OpenRouter drafting(in=%d, out=%d) | OpenRouter verification(in=%d, out=%d)",
        item.get("id", "?"),
        q_tokens,
        count_output_tokens(spec.get("answer", "")),
        token_tracker["draft_openrouter_input"],
        token_tracker["draft_openrouter_output"],
        token_tracker["verifier_openrouter_input"],
        token_tracker["verifier_openrouter_output"],
    )
    record["llm_usage"] = {
        "draft_model": DRAFT_MODEL,
        "verifier_model": VERIFY_MODEL,
        **token_tracker,
        "total_llm_cost_usd": (token_tracker["draft_openrouter_cost"]
                               + token_tracker["verifier_openrouter_cost"]),
    }
    logger.info(
        "[EVAL COST SUMMARY | %s] drafting=$%.10f (provider-reported=%d, estimated=%d) | "
        "verification=$%.10f (provider-reported=%d, estimated=%d) | total=$%.10f USD",
        item.get("id", "?"),
        token_tracker["draft_openrouter_cost"],
        token_tracker["draft_openrouter_cost_provider_reported_calls"],
        token_tracker["draft_openrouter_cost_estimated_calls"],
        token_tracker["verifier_openrouter_cost"],
        token_tracker["verifier_openrouter_cost_provider_reported_calls"],
        token_tracker["verifier_openrouter_cost_estimated_calls"],
        record["llm_usage"]["total_llm_cost_usd"],
    )

    def final_lines(full):
        selected = spec.get("best_draft_index")
        return [
            "", "  == FINAL ANSWERS ==",
            f"  Speculative RAG: {_clip(spec.get('answer', '(no answer)'), True)}",
            f"      -> selected draft {selected + 1 if selected is not None else '-'}, "
            f"{'CORRECT' if spec['final_correct'] else 'wrong'} by phrase matching",
            f"  Plain RAG      : {_clip(baseline_answer, True)}",
            "", "  == RESULT ==",
            f"  Expected       : {_clip(item['ground_truth'], full)}",
            f"  Speculative RAG: {'CORRECT' if spec['final_correct'] else 'wrong'}",
            f"  Plain RAG      : {'CORRECT' if record['baseline']['correct'] else 'wrong'}",
            "  " + "-" * 70,
        ]
    emit(final_lines)
    return record


def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else 0.0


def summary_row(rows):
    v = [r["speculative_rag"] for r in rows]
    return {
        "accuracy": mean(x["final_correct"] for x in v),
        "oracle": mean(x["oracle_draft_correct"] for x in v),
        "subset_hit": mean(x["subset_hit"] for x in v),
        "concept_recall": mean(x["answer_concept_recall"] for x in v),
        "best_subset_cov": mean(x["best_subset_concept_coverage"] for x in v),
        "distinct_chunks": mean(x["distinct_chunks_used"] for x in v),
        "overlap": mean(x["mean_subset_overlap"] for x in v),
        "intra_sim": mean(x["intra_subset_similarity"] for x in v),
        "chunk_distance": mean(x["mean_chunk_distance"] for x in v),
        "seconds": mean(
            x["subset_construction_seconds"] + x["draft_and_verification_seconds"] for x in v
        ),
    }


def structure_table(rows):
    """Properties of the subsets themselves; works without any LLM calls."""
    v = [r["speculative_rag"] for r in rows
         if r["speculative_rag"].get("subset_positions") or r["speculative_rag"].get("subset_chunk_positions")]
    headers = ["Distinct chunks used", "Subset overlap (Jaccard)",
               "Intra-subset similarity (lower = less repeated)",
               "Mean chunk distance (lower = closer to question)"]
    if not v:
        return md_table(headers, [["-", "-", "-", "-"]])
    return md_table(headers, [[
        f"{mean(x['distinct_chunks_used'] for x in v):.1f}",
        f"{mean(x['mean_subset_overlap'] for x in v):.2f}",
        f"{mean(x['intra_subset_similarity'] for x in v):.3f}",
        f"{mean(x['mean_chunk_distance'] for x in v):.3f}",
    ]])


def _at(row, cutoff):
    """Metrics at a cutoff; a question with fewer chunks than the cutoff uses its largest one."""
    table = row["retrieval"]["at_k"]
    keys = sorted(int(c) for c in table)
    usable = [c for c in keys if c <= cutoff]
    return table[str(usable[-1] if usable else keys[0])]


def retrieval_section(ok, number=None):
    rows = [r for r in ok if r.get("retrieval", {}).get("at_k")]
    title = "Retrieval quality (no LLM calls)"
    out = ["", f"## {number}. {title}" if number else f"## {title}", ""]
    if not rows:
        return out + ["No retrieval metrics were recorded."]
    cutoffs = sorted({int(c) for r in rows for c in r["retrieval"]["at_k"]})
    top = cutoffs[-1]

    table = [
        [f"top-{c}"] + [pct(mean(_at(r, c)[key] for r in rows))
                        for key in ("hit", "concept_hit", "recall", "precision", "ndcg")]
        for c in cutoffs
    ]
    out.append(md_table(
        ["Cutoff", "Hit@n", "Concept hit@n", "Concept recall@n", "Precision@n", "nDCG@n"], table))

    full_ranks = [r["retrieval"]["first_answer_bearing_rank"] for r in rows
                  if r["retrieval"]["first_answer_bearing_rank"]]
    cover_ranks = [r["retrieval"]["rank_to_full_coverage"] for r in rows
                   if r["retrieval"]["rank_to_full_coverage"]]
    never = [r for r in rows if not r["retrieval"]["rank_to_full_coverage"]]
    out += [
        "",
        f"- **MRR** (first chunk holding every concept group): "
        f"**{mean(r['retrieval']['reciprocal_rank'] for r in rows):.3f}**",
        f"- Mean rank of that chunk, when one exists: "
        f"{mean(full_ranks):.2f} ({len(full_ranks)} of {len(rows)} questions)",
        f"- Mean rank to full concept coverage, when reached: "
        f"{mean(cover_ranks):.2f} ({len(cover_ranks)} of {len(rows)} questions)",
        f"- Questions where some concept is never retrieved: **{len(never)}** of {len(rows)}",
        "",
        "_Hit@n needs one chunk to hold the whole answer; Concept hit@n and recall@n let the "
        "answer be spread over several chunks. Relevance is judged from `required_concepts` "
        "(or `ground_truth`), so these are proxies for gold-label metrics. nDCG ranks the "
        "retrieved chunks among themselves and cannot see chunks that were not retrieved._",
    ]

    level_rows = []
    for level in ("easy", "medium", "hard"):
        group = [r for r in rows if r.get("level") == level]
        if group:
            level_rows.append([
                f"{level.title()} ({len(group)})",
                pct(mean(_at(r, top)["hit"] for r in group)),
                pct(mean(_at(r, top)["concept_hit"] for r in group)),
                pct(mean(_at(r, top)["recall"] for r in group)),
                f"{mean(r['retrieval']['reciprocal_rank'] for r in group):.3f}",
            ])
    if level_rows:
        out += ["", f"**By difficulty (top-{top}):**", "", md_table(
            ["Level", f"Hit@{top}", f"Concept hit@{top}", f"Concept recall@{top}", "MRR"], level_rows)]

    failures = [r for r in rows if _at(r, top)["recall"] < 1.0]
    if failures:
        out += ["", f"**Questions with incomplete concept recall at top-{top}:**", "", md_table(
            ["ID", "Level", f"Recall@{top}", "Concept groups never retrieved"],
            [[r["id"], r.get("level", "?"), pct(_at(r, top)["recall"]),
              "; ".join(r["retrieval"]["missing_concepts"]) or "-"] for r in failures])]
    return out


def build_report(results, k, subsets_only):
    ok = [r for r in results if r.get("status") == "ok"]
    out = ["# Evaluation: Speculative RAG vs Plain RAG", ""]
    out.append(
        f"Questions completed: **{len(ok)}** of {len(results)} | retrieval k = {k} | "
        f"clusters = {N_CLUSTERS} | subsets = {N_SUBSETS}"
    )
    if not ok:
        out.append("\nNo completed questions, so no metrics can be calculated.")
        return "\n".join(out)

    if subsets_only:
        out += ["", "_Subsets-only run: no drafts or verification were executed, so no "
                "accuracy metrics were produced. The table below describes the subsets only._",
                "", "## Subset structure", "", structure_table(ok)]
        out += retrieval_section(ok, 2)
        return "\n".join(out)

    base_acc = mean(r["baseline"]["correct"] for r in ok)
    base_recall = mean(r["baseline"]["answer_concept_recall"] for r in ok)
    base_sec = mean(r["baseline"]["seconds"] for r in ok)
    mrr = mean(r["retrieval"]["reciprocal_rank"] for r in ok)
    spec = summary_row(ok)

    rows = [
        ["Speculative RAG", pct(spec["accuracy"]), pct(spec["oracle"]), pct(spec["subset_hit"]),
         pct(spec["concept_recall"]), pct(spec["best_subset_cov"]),
         f"{spec['distinct_chunks']:.1f}", f"{spec['overlap']:.2f}", f"{spec['seconds']:.1f}"],
        ["Plain RAG (baseline)", pct(base_acc), "-", "-", pct(base_recall), "-", "-", "-",
         f"{base_sec:.1f}"],
    ]
    out += ["", "## 1. Overall results (all questions)", "", md_table(
        ["System", "Final acc.", "Oracle", "Subset hit", "Concept recall",
         "Best-subset cov.", "Distinct chunks", "Subset overlap", "Avg sec"], rows,
    ), "", f"Retrieval MRR: **{mrr:.3f}**"]
    language_rows = []
    for language, label in (("en", "English"), ("ar", "Arabic")):
        group = [r for r in ok if r.get("language") == language]
        if group:
            language_rows.append([
                f"{label} ({len(group)})",
                pct(summary_row(group)["accuracy"]),
                pct(mean(r["baseline"]["correct"] for r in group)),
                pct(summary_row(group)["concept_recall"]),
            ])
    if language_rows:
        out += ["", "## 2. Accuracy by question language", "",
                md_table(["Language", "Speculative RAG", "Plain RAG", "Concept recall"], language_rows)]
    cross_rows = []
    for flag, label in ((False, "Same language (question = document)"),
                        (True, "Cross-language (question != document)")):
        group = [r for r in ok if bool(r.get("cross_language")) == flag]
        if group and any(r.get("cross_language") for r in ok):
            cross_rows.append([
                f"{label} ({len(group)})",
                pct(summary_row(group)["accuracy"]),
                pct(mean(r["baseline"]["correct"] for r in group)),
                pct(summary_row(group)["concept_recall"]),
            ])
    if cross_rows:
        out += ["", "## 2b. Same-language vs cross-language", "",
                md_table(["Setting", "Speculative RAG", "Plain RAG", "Concept recall"], cross_rows)]
    out += retrieval_section(ok, 2)

    usage_rows = [r.get("llm_usage", {}) for r in ok if r.get("llm_usage")]
    if usage_rows:
        draft_cost = sum(float(u.get("draft_openrouter_cost", 0.0)) for u in usage_rows)
        verify_cost = sum(float(u.get("verifier_openrouter_cost", 0.0)) for u in usage_rows)
        total_cost = sum(float(u.get("total_llm_cost_usd", 0.0)) for u in usage_rows)
        draft_in = sum(int(u.get("draft_openrouter_input", 0)) for u in usage_rows)
        draft_out = sum(int(u.get("draft_openrouter_output", 0)) for u in usage_rows)
        verify_in = sum(int(u.get("verifier_openrouter_input", 0)) for u in usage_rows)
        verify_out = sum(int(u.get("verifier_openrouter_output", 0)) for u in usage_rows)
        out += ["", "## 3. LLM usage and estimated/charged cost", "",
                f"- Drafting model (**{DRAFT_MODEL}**): {draft_in:,} input tokens, "
                f"{draft_out:,} output tokens, **${draft_cost:.10f}**.",
                f"- Verification model (**{VERIFY_MODEL}**): {verify_in:,} input tokens, "
                f"{verify_out:,} output tokens, **${verify_cost:.10f}**.",
                f"- **Total LLM cost: ${total_cost:.10f} USD** across {len(usage_rows)} questions.",
                "- Per-request costs use OpenRouter's reported `usage.cost` when available; "
                "otherwise they are estimated from configured per-million-token rates."]
        out += [""]
        difficulty_section = 4
    else:
        difficulty_section = 3

    out += ["", f"## {difficulty_section}. Accuracy by difficulty", ""]
    level_rows = []
    for level in ("easy", "medium", "hard"):
        group = [r for r in ok if r.get("level") == level]
        if group:
            level_rows.append([
                f"{level.title()} ({len(group)})",
                pct(summary_row(group)["accuracy"]),
                pct(mean(r["baseline"]["correct"] for r in group)),
            ])
    out.append(md_table(["Level", "Speculative RAG", "Plain RAG"], level_rows))

    wins = sum(r["speculative_rag"]["final_correct"] and not r["baseline"]["correct"] for r in ok)
    losses = sum(r["baseline"]["correct"] and not r["speculative_rag"]["final_correct"] for r in ok)
    out += ["", f"## {difficulty_section + 1}. Head-to-head vs Plain RAG (final answer correct)", "",
            md_table(["Speculative better", "Plain RAG better", "Same outcome", "Exact sign test p"],
                     [[wins, losses, len(ok) - wins - losses, f"{sign_test_p(wins, losses):.3f}"]])]

    section = difficulty_section + 2
    out += ["", f"## {section}. Per-question results", "", md_table(
        ["ID", "Level", "Cluster sizes", "Speculative RAG", "Plain RAG"],
        [[r["id"], r["level"], "/".join(map(str, r["retrieval"]["cluster_sizes"].values())),
          "✓" if r["speculative_rag"]["final_correct"] else "✗",
          "✓" if r["baseline"]["correct"] else "✗"] for r in ok],
    )]
    section += 1

    out += ["", f"## {section}. Subset structure", "", structure_table(ok)]
    section += 1

    out += ["", f"## {section}. Reading the results", "",
            f"- **Speculative RAG**: final accuracy {pct(spec['accuracy'])}, "
            f"concept recall {pct(spec['concept_recall'])}."]
    if spec["accuracy"] > base_acc:
        out.append(f"Speculative RAG scored higher on final accuracy ({pct(spec['accuracy'])} vs "
                   f"{pct(base_acc)}).")
    elif spec["accuracy"] < base_acc:
        out.append(f"Plain RAG scored higher on final accuracy ({pct(base_acc)} vs "
                   f"{pct(spec['accuracy'])}).")
    else:
        out.append(f"Final accuracy is tied ({pct(spec['accuracy'])}); compare concept recall "
                   f"({pct(spec['concept_recall'])} vs {pct(base_recall)}) above.")
    return "\n".join(out)


def evaluate(argv=None):
    global N_CLUSTERS, TRACE, TRACE_CHARS, EVAL_PATH
    if setup_logging is not None:
        setup_logging(SESSION_DIR)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--k", type=int, default=K, help=f"chunks to retrieve (default {K})")
    parser.add_argument("--clusters", type=int, default=N_CLUSTERS,
                        help=f"number of K-Means clusters (default {N_CLUSTERS})")
    parser.add_argument("--quiet", action="store_true",
                        help="turn off the step-by-step trace (chunks, clusters, subsets, drafts)")
    parser.add_argument("--chunk-chars", type=int, default=TRACE_CHARS,
                        help="clip each chunk to N characters in the terminal (default 0 = show everything). "
                             "The saved trace file always has the full text.")
    parser.add_argument("--ground-truth", default=str(EVAL_PATH),
                        help="ground-truth json; every question in it is run unless "
                             "--ids/--levels/--limit narrow it (default: %(default)s)")
    parser.add_argument("--subsets-only", action="store_true",
                        help="build clusters/subsets but skip all LLM calls")
    parser.add_argument("--ids", nargs="*", help="only these question ids, e.g. E01 H02")
    parser.add_argument("--levels", nargs="*", help="only these levels: easy medium hard")
    parser.add_argument("--limit", type=int, help="only the first N selected questions")
    args = parser.parse_args(argv)
    if args.clusters != 2:
        raise SystemExit(
            f"--clusters {args.clusters} is not supported: build_subsets() takes chunks from "
            "only the first TWO clusters, so any extra cluster would be silently dropped "
            "(together with whatever chunks it holds). Use --clusters 2, or change "
            "build_subsets() first."
        )
    N_CLUSTERS = args.clusters
    EVAL_PATH = Path(args.ground_truth)
    TRACE, TRACE_CHARS = not args.quiet, args.chunk_chars
    # Traces are appended to, never truncated: earlier runs stay in the files.
    if TRACE:
        begin_trace_file(TRACE_PATH, "Evaluation trace (full chunk text)")
    if TRACE_RETRIEVAL_EVAL:
        begin_trace_file(RETRIEVAL_TRACE_PATH, "Retrieval evaluation trace")

    with open(EVAL_PATH, encoding="utf-8") as file:
        items = json.load(file)
    if args.ids:
        items = [i for i in items if i.get("id") in set(args.ids)]
    if args.levels:
        items = [i for i in items if i.get("level") in set(args.levels)]
    if args.limit:
        items = items[:args.limit]
    if not items:
        raise SystemExit("No questions selected.")

    total_in_file = len(json.loads(EVAL_PATH.read_text(encoding="utf-8")))
    print(f"Loaded {len(items)} of {total_in_file} questions from {EVAL_PATH}")
    print(f"Retrieval k={args.k}; clusters={N_CLUSTERS}; subsets={N_SUBSETS}; "
          f"draft model={DRAFT_MODEL}; draft reasoning={DRAFT_REASONING}")
    if not args.subsets_only and MIN_INTERVAL > 0:
        print(f"Verifier pacing: {MIN_INTERVAL:g}s minimum interval between calls.")

    build_index()
    indexed = list_documents()
    unknown = sorted({i["source"] for i in items if i.get("source") and i["source"] not in indexed})
    if unknown:
        raise ValueError(
            f"The following source PDFs are not indexed: {unknown}. "
            f"Indexed documents: {sorted(indexed)}. Place them in the project's pdfs folder and rerun."
        )

    results = []
    for index, item in enumerate(items, start=1):
        print(f"\n[{index}/{len(items)}] [{item.get('level', '?')}] {item.get('id', '')} "
              f"{item['question']}", flush=True)
        progress = f"[{index}/{len(items)}] {item.get('id', '')} "
        try:
            results.append(score_one_question(item, args.k, args.subsets_only, progress))
        except Exception as error:
            logger.exception("Question %s failed", item.get("id"))
            results.append({"id": item.get("id"), "question": item["question"],
                            "level": item.get("level"), "status": "error",
                            "evaluation_error": str(error)})
            text = str(error).lower()
            if any(t in text for t in VERIFIER_DOWN_MARKERS):
                print("Stopping: verifier is unavailable or credits are exhausted.")
                break
        with open(RESULTS_PATH, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2, ensure_ascii=False, default=str)

    done = [r for r in results if r.get("status") == "ok"]
    emit_retrieval([f"### RETRIEVAL EVAL SUMMARY | {len(done)} of {len(results)} questions | k={args.k}"]
                   + retrieval_section(done)[1:])

    report = build_report(results, args.k, args.subsets_only)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"\nDetailed results: {RESULTS_PATH}\nReadable report : {REPORT_PATH}")
    if TRACE:
        print(f"Full trace      : {TRACE_PATH}")
    if TRACE_RETRIEVAL_EVAL:
        print(f"Retrieval trace : {RETRIEVAL_TRACE_PATH}")


# =========================================================================== #
# Entrypoint router
# =========================================================================== #
_EXPERIMENT_ONLY_FLAGS = {
    "--experiment",
    "--out-dir",
    "--subsets",
    "--data-types",
    "--categories",
    "--retrieval-only",
    "--skip-index",
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    use_experiment = any(
        arg in _EXPERIMENT_ONLY_FLAGS or any(arg.startswith(f + "=") for f in _EXPERIMENT_ONLY_FLAGS)
        for arg in argv
    )
    if use_experiment:
        run_experiment(argv)
    else:
        evaluate(argv)


if __name__ == "__main__":
    main()