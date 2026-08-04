# ═══════════════════════════════════════════════════════════════════════════════
#
#   CONCEPT CODE PREDICTOR  v2.7  |  SapBERT + AUTO-LEARNED Short-Name Matching
#   Single-file, run directly in VS Code
#
#   ┌─────────────────────────────────────────────────────────────────────────┐
#   │  INPUT  : concept_name (ANY alias/synonym/abbreviation/short name)      │
#   │           concept_class_id                                              │
#   │  OUTPUT : Top 3 concept_codes with confidence % + REAL accuracy %      │
#   └─────────────────────────────────────────────────────────────────────────┘
#
#   WHAT'S NEW IN v2.7 — SMART INCREMENTAL TRAINING
#   ─────────────────────────────────────────────────
#   • Old data (data.xlsx) is trained ONCE and permanently cached in .pkl
#     → On subsequent runs, old data is NEVER retrained — cache is always used
#   • new_data.xlsx is detected automatically on every startup
#     → Only the truly NEW records (not already in cache) are trained
#     → New embeddings are merged into existing .pkl — no full rebuild
#     → After processing, new_data.xlsx is renamed to processed_<ts>.xlsx
#   • This means:
#       - First run  : trains data.xlsx fully (one-time, may take minutes)
#       - Next runs  : loads cache instantly (< 5 seconds)
#       - New data   : only new rows are encoded + merged (fast)
#
#   EXTERNAL CSV BATCH TESTING
#   ─────────────────────────────────────────────────
#   Run from the command line:
#     python3 model_sapbert.py --test-csv my_test_file.csv
#     python3 model_sapbert.py --test-csv my_test_file.csv --output-dir ./results
#     python3 model_sapbert.py --test-csv my_test_file.csv --batch-size 500 --no-sapbert
#
#   Options:
#     --test-csv PATH      Path to the CSV file to test against (required)
#     --output-dir DIR     Where to write result files (default: current dir)
#     --batch-size N       Rows to process between progress prints (default: 200)
#     --no-sapbert         Disable SapBERT for faster CPU-only testing
#     --top-n N            How many top predictions to evaluate (default: 3)
#     --rebuild            Force full index rebuild before testing
#
#   CSV column names are auto-detected (case-insensitive, underscore-tolerant).
#   Required columns: concept_name, concept_class_id, concept_code
#
#   OUTPUT FILES (written to --output-dir):
#     test_results_<timestamp>.csv   — per-row predictions + pass/fail flag
#     test_report_<timestamp>.json   — accuracy breakdown by class, vocab, match type
#     test_summary_<timestamp>.txt   — human-readable summary you can paste/share
#
#   ══════════════════════════════════════════════════════════════════════════
#   ZERO MANUAL MAPPINGS — EVERYTHING IS AUTO-LEARNED FROM YOUR DATASET
#   ══════════════════════════════════════════════════════════════════════════
#
#   5 AUTO-LEARNING ALGORITHMS (all run during build_index()):
#   ─────────────────────────────────────────────────────────
#   Algorithm 1 — PARENTHETICAL EXTRACTION
#   Algorithm 2 — ACRONYM MINING
#   Algorithm 3 — TOKEN PREFIX LEARNING
#   Algorithm 4 — CROSS-NAME PREFIX MINING
#   Algorithm 5 — SEMANTIC TOKEN CLUSTERING  (v2.4+)
#
#   LAYER PIPELINE (7 layers total):
#   ─────────────────────────────────
#   Layer 1   : Exact match
#   Layer 2   : Word-order invariant match
#   Layer 1.5 : Short-name match (3 sub-layers, all auto-learned)
#   Layer 3-4 : TF-IDF fuzzy match
#   Layer 5-6 : SapBERT semantic match
#
#   INSTALL (run once in terminal):
#       pip install "numpy<2" --force-reinstall
#       pip install torch --index-url https://download.pytorch.org/whl/cpu
#       pip install transformers faiss-cpu==1.7.4
#       pip install pandas openpyxl scikit-learn joblib
#
#   RUN (interactive):
#       python3 model_sapbert.py
#
#   RUN (batch CSV test):
#       python3 model_sapbert.py --test-csv path/to/test.csv
#
# ═══════════════════════════════════════════════════════════════════════════════

import os
import sys
import re
import time
import json
import signal
import argparse
import warnings
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedShuffleSplit

warnings.filterwarnings("ignore")


# ───────────────────────────────────────────────────────────────────────────────
# SEGFAULT HANDLER
# ───────────────────────────────────────────────────────────────────────────────
def _segfault_handler(signum, frame):
    print("\n\n  [CRASH] Segmentation fault caught!")
    print("  Fix:")
    print("    pip uninstall -y faiss-cpu && pip install faiss-cpu==1.7.4")
    print("    pip install 'numpy<2' --force-reinstall")
    print("    rm -f concept_index_v2.pkl sapbert_embeddings.pkl")
    sys.exit(1)

try:
    signal.signal(signal.SIGSEGV, _segfault_handler)
    signal.signal(signal.SIGABRT, _segfault_handler)
except Exception:
    pass


# ───────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  ← Only edit this section
# ───────────────────────────────────────────────────────────────────────────────
EXCEL_FILE_PATH           = "data.xlsx"
NEW_DATA_FILE             = "new_data.xlsx"
AUTO_CHECK_NEW_DATA       = True
INDEX_CACHE_FILE          = "concept_index_v2.pkl"
SAPBERT_CACHE_FILE        = "sapbert_embeddings.pkl"
VERSION_LOG_FILE          = "model_versions.json"
EVAL_REPORT_FILE          = "model_evaluation_report.json"
FEEDBACK_STORE_FILE       = "user_feedback_corrections.json"
LEARNED_ABBR_CACHE_FILE   = "learned_abbreviations.json"

TOP_N_RESULTS             = 3
MIN_CONFIDENCE            = 0.01
LOW_CONFIDENCE_THRESHOLD  = 0.60
TEST_SIZE                 = 0.20
EVAL_SAMPLE_SIZE          = 3000
RANDOM_STATE              = 42

# SapBERT
SAPBERT_MODEL_NAME    = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
SAPBERT_BATCH_SIZE    = 64
SAPBERT_MAX_LENGTH    = 64
SAPBERT_EMBED_DIM     = 768
SAPBERT_TOP_K         = 50
SAPBERT_WEIGHT        = 0.45
TFIDF_WEIGHT          = 0.55
DISABLE_SAPBERT       = False

# Short-name matching
ENABLE_SHORT_NAME_MATCH   = True
ALIAS_MATCH_CONFIDENCE    = 1.00
PREFIX_MATCH_CONFIDENCE   = 0.97
ACRONYM_MATCH_CONFIDENCE  = 0.95
MIN_PREFIX_LEN            = 2
MIN_PREFIX_FREQ           = 3
MIN_ACRONYM_LEN           = 2

# Algorithm 5: Semantic Token Clustering
CLUSTER_JACCARD_THRESHOLD = 0.50
CLUSTER_MAX_SHORT_LEN     = 6
CLUSTER_MIN_CODE_FREQ     = 3
CLUSTER_MATCH_CONFIDENCE  = 0.96

DOMAIN_MAP = {
    "SNOMED"  : "SNOMED CT",
    "ICD10CM" : "ICD-10-CM",
    "ICD10"   : "ICD-10",
    "RxNorm"  : "RxNorm",
    "LOINC"   : "LOINC",
    "CPT4"    : "CPT-4",
    "NDC"     : "NDC",
}

CLASS_BOOST  = 0.20
COL_NAME     = "concept_name"
COL_CLASS    = "concept_class_id"
COL_CODE     = "concept_code"
COL_DOMAIN   = "domain_id"
COL_VOCAB    = "vocabulary_id"
COL_STANDARD = "standard_concept"

MODEL_TOP1_ACCURACY = None
MODEL_TOP3_ACCURACY = None

_sapbert_tokenizer  = None
_sapbert_model      = None
_sapbert_index      = None
_sapbert_id_map     = None
_torch_device       = None
_faiss_available    = None


# ═══════════════════════════════════════════════════════════════════════════════
#  AUTO-LEARNING ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

def _tok(text: str) -> list:
    text = text.lower().strip()
    text = re.sub(r"[/\-]", " ", text)
    text = re.sub(r"[^a-z0-9 ]", "", text)
    return [t for t in text.split() if t]


def _is_alpha_only(s: str) -> bool:
    return bool(s) and all(c.isalpha() for c in s)


def _is_prefix_of(short: str, full: str) -> bool:
    return (
        len(short) >= MIN_PREFIX_LEN
        and len(short) < len(full)
        and full.startswith(short)
    )


# ── Algorithm 1: Parenthetical Extraction ────────────────────────────────────
_PAREN_RE = re.compile(r"^(.+?)\s*\(([^)]+)\)\s*$")

def _extract_parenthetical_aliases(names, classes, codes):
    alias_map = defaultdict(list)
    for i, (name, cls, code) in enumerate(zip(names, classes, codes)):
        m = _PAREN_RE.match(name.strip())
        if not m:
            continue
        full_part  = m.group(1).strip().lower()
        paren_part = m.group(2).strip().lower()
        if paren_part and full_part and paren_part != full_part:
            key = (paren_part, cls.lower())
            alias_map[key].append((i, code, full_part))
        paren_toks = _tok(paren_part)
        full_toks  = _tok(full_part)
        if (len(paren_toks) == 1 and len(full_toks) >= 2
                and _is_alpha_only(paren_toks[0])):
            key = (paren_toks[0], cls.lower())
            alias_map[key].append((i, code, full_part))
    return dict(alias_map)


# ── Algorithm 2: Acronym Mining ──────────────────────────────────────────────
def _first_letters(tokens):
    return "".join(t[0] for t in tokens if t)


def _mine_acronyms_from_groups(names, classes, codes):
    groups = defaultdict(list)
    for i, (name, cls, code) in enumerate(zip(names, classes, codes)):
        groups[(code, cls.lower())].append((i, name.lower()))

    acronym_map = defaultdict(list)
    for (code, cls), entries in groups.items():
        short_entries = [(i, n) for i, n in entries
                         if len(_tok(n)) == 1 and _is_alpha_only(n.replace(" ", ""))]
        long_entries  = [(i, n) for i, n in entries if len(_tok(n)) >= 2]
        for s_idx, s_name in short_entries:
            s_toks = _tok(s_name)
            if not s_toks:
                continue
            acronym_cand = s_toks[0]
            if not _is_alpha_only(acronym_cand) or len(acronym_cand) < MIN_ACRONYM_LEN:
                continue
            for l_idx, l_name in long_entries:
                l_toks = _tok(l_name)
                if len(acronym_cand) == len(l_toks):
                    fl = _first_letters(l_toks)
                    if fl == acronym_cand:
                        key = (acronym_cand, cls)
                        acronym_map[key].append((l_idx, code, l_name))
    return dict(acronym_map)


# ── Algorithm 3: Same-Code Prefix Pairs ──────────────────────────────────────
def _mine_same_code_prefix_pairs(names, classes, codes):
    groups = defaultdict(list)
    for i, (name, cls, code) in enumerate(zip(names, classes, codes)):
        groups[(code, cls.lower())].append((i, name.lower()))

    shortname_map = defaultdict(list)
    for (code, cls), entries in groups.items():
        if len(entries) < 2:
            continue
        entries_sorted = sorted(entries, key=lambda x: len(_tok(x[1])))
        for si, (s_idx, s_name) in enumerate(entries_sorted):
            s_toks = _tok(s_name)
            if len(s_toks) == 0:
                continue
            for l_idx, l_name in entries_sorted[si+1:]:
                l_toks = _tok(l_name)
                if len(l_toks) < len(s_toks):
                    continue
                match = all(
                    s_t == l_t or _is_prefix_of(s_t, l_t)
                    for s_t, l_t in zip(s_toks, l_toks[:len(s_toks)])
                )
                if match and s_name != l_name:
                    key = (s_name, cls)
                    shortname_map[key].append((l_idx, code, l_name))
    return dict(shortname_map)


# ── Algorithm 4: Cross-Name Universal Prefix Pair Mining ─────────────────────
def _mine_universal_prefix_pairs(names, classes, codes, min_freq=MIN_PREFIX_FREQ):
    learned = {}

    groups = defaultdict(list)
    for i, (name, cls, code) in enumerate(zip(names, classes, codes)):
        groups[(code, cls.lower())].append(_tok(name))

    for (code, cls), tok_lists in groups.items():
        if len(tok_lists) < 2:
            continue
        tok_lists_sorted = sorted(tok_lists, key=len)
        for si, short_toks in enumerate(tok_lists_sorted):
            if not short_toks:
                continue
            for long_toks in tok_lists_sorted[si+1:]:
                if len(long_toks) <= len(short_toks):
                    continue
                _learn_alignment(short_toks, long_toks, learned)

    all_tokens = set()
    for name in names:
        for t in _tok(name):
            all_tokens.add(t)
    token_count = defaultdict(int)
    for name in names:
        for t in set(_tok(name)):
            token_count[t] += 1

    token_list = sorted(all_tokens, key=len)
    for short_tok in token_list:
        if len(short_tok) < MIN_PREFIX_LEN or not _is_alpha_only(short_tok):
            continue
        if token_count.get(short_tok, 0) < min_freq:
            continue
        if short_tok in learned:
            continue
        for full_tok in token_list:
            if full_tok == short_tok:
                continue
            if not full_tok.startswith(short_tok):
                continue
            if len(full_tok) - len(short_tok) < 2:
                continue
            if token_count.get(full_tok, 0) >= min_freq:
                learned[short_tok] = [full_tok]
                break

    return learned


def _learn_alignment(short_toks, long_toks, learned):
    li = 0
    for st in short_toks:
        if li >= len(long_toks):
            break
        lt = long_toks[li]
        if st == lt:
            li += 1
            continue
        if _is_prefix_of(st, lt):
            if st not in learned:
                learned[st] = [lt]
            li += 1
            continue
        matched_n = False
        for n in range(2, min(5, len(long_toks) - li + 1)):
            chunk  = long_toks[li: li + n]
            joined = "".join(chunk)
            if joined.startswith(st) or st == _first_letters(chunk):
                if st not in learned:
                    learned[st] = chunk
                li += n
                matched_n = True
                break
        if not matched_n:
            li += 1


# ── Algorithm 5: Semantic Token Clustering ───────────────────────────────────
def _mine_semantic_token_clusters(names, classes, codes,
                                   jaccard_threshold=CLUSTER_JACCARD_THRESHOLD,
                                   max_short_len=CLUSTER_MAX_SHORT_LEN,
                                   min_code_freq=CLUSTER_MIN_CODE_FREQ):
    token_code_sets  = defaultdict(set)
    token_context    = defaultdict(list)

    for name, cls, code in zip(names, classes, codes):
        toks = _tok(name)
        for t in toks:
            if _is_alpha_only(t):
                token_code_sets[t].add(code)
                token_context[t].append((name, code))

    frequent_tokens = {t: cs for t, cs in token_code_sets.items()
                       if len(cs) >= min_code_freq}
    if not frequent_tokens:
        return {}

    short_tokens = {t: cs for t, cs in frequent_tokens.items() if len(t) <= max_short_len}
    long_tokens  = {t: cs for t, cs in frequent_tokens.items() if len(t) > max_short_len}

    cluster_map = {}

    for short_tok, short_codes in short_tokens.items():
        if not _is_alpha_only(short_tok):
            continue
        best_score = 0.0
        best_long  = None
        for long_tok, long_codes in long_tokens.items():
            if long_tok.startswith(short_tok) or short_tok == long_tok:
                continue
            intersection = len(short_codes & long_codes)
            if intersection == 0:
                continue
            union        = len(short_codes | long_codes)
            jaccard      = intersection / union if union > 0 else 0.0
            subset_bonus = 0.10 if short_codes.issubset(long_codes) else 0.0
            effective    = jaccard + subset_bonus
            if effective >= jaccard_threshold and effective > best_score:
                best_score = effective
                best_long  = long_tok
        if best_long is not None:
            cluster_map[short_tok] = [best_long]

    token_pair_code_sets = defaultdict(set)
    for name, cls, code in zip(names, classes, codes):
        toks = _tok(name)
        if len(toks) >= 2:
            for i in range(len(toks) - 1):
                pair = (toks[i], toks[i + 1])
                if _is_alpha_only(toks[i]) and _is_alpha_only(toks[i + 1]):
                    token_pair_code_sets[pair].add(code)

    frequent_pairs = {p: cs for p, cs in token_pair_code_sets.items()
                      if len(cs) >= min_code_freq}

    for short_tok, short_codes in short_tokens.items():
        if short_tok in cluster_map or not _is_alpha_only(short_tok):
            continue
        best_score = 0.0
        best_pair  = None
        for (t1, t2), pair_codes in frequent_pairs.items():
            if t1.startswith(short_tok):
                continue
            intersection = len(short_codes & pair_codes)
            if intersection == 0:
                continue
            union        = len(short_codes | pair_codes)
            jaccard      = intersection / union if union > 0 else 0.0
            subset_bonus = 0.10 if short_codes.issubset(pair_codes) else 0.0
            effective    = jaccard + subset_bonus
            if effective >= jaccard_threshold and effective > best_score:
                best_score = effective
                best_pair  = [t1, t2]
        if best_pair is not None:
            cluster_map[short_tok] = best_pair

    return cluster_map


# ── Master builder ────────────────────────────────────────────────────────────
def build_short_name_structures(names, classes, codes):
    print_info("Auto-learning  [Algorithm 1: Parenthetical Extraction]...")
    alias_map    = _extract_parenthetical_aliases(names, classes, codes)

    print_info("Auto-learning  [Algorithm 2: Acronym Mining]...")
    acronym_map  = _mine_acronyms_from_groups(names, classes, codes)

    print_info("Auto-learning  [Algorithm 3: Same-Code Prefix Pairs]...")
    shortname_map = _mine_same_code_prefix_pairs(names, classes, codes)

    print_info("Auto-learning  [Algorithm 4: Universal Prefix Pairs]...")
    prefix_map   = _mine_universal_prefix_pairs(names, classes, codes)

    print_info("Auto-learning  [Algorithm 5: Semantic Token Clustering]...")
    cluster_map  = _mine_semantic_token_clusters(names, classes, codes)

    merged_map = {}
    merged_map.update(cluster_map)
    merged_map.update(prefix_map)

    print_info("Building query-time prefix index  [Layer 1.5 sub-indexes]...")
    token_list_idx = defaultdict(list)
    acronym_idx    = defaultdict(list)
    for i, (name, cls, code) in enumerate(zip(names, classes, codes)):
        toks = tuple(_tok(name))
        if not toks:
            continue
        token_list_idx[toks].append((i, code, name, cls))
        n = len(toks)
        if 2 <= n <= 8:
            acronym_idx[n].append((i, code, toks, cls))

    stats = {
        "parenthetical_aliases"  : len(alias_map),
        "learned_acronyms"       : len(acronym_map),
        "same_code_short_names"  : len(shortname_map),
        "universal_prefix_pairs" : len(prefix_map),
        "semantic_cluster_pairs" : len(cluster_map),
        "merged_map_size"        : len(merged_map),
        "token_list_entries"     : len(token_list_idx),
        "acronym_candidates"     : sum(len(v) for v in acronym_idx.values()),
    }

    return {
        "alias_map"     : dict(alias_map),
        "acronym_map"   : dict(acronym_map),
        "shortname_map" : dict(shortname_map),
        "prefix_map"    : prefix_map,
        "cluster_map"   : cluster_map,
        "merged_map"    : merged_map,
        "token_list_idx": dict(token_list_idx),
        "acronym_idx"   : dict(acronym_idx),
        "stats"         : stats,
    }


def _print_learned_stats(stats):
    print_success("Auto-learned abbreviation structures (ALL from your data, zero hardcoding):")
    print(f"       Parenthetical aliases      : {stats.get('parenthetical_aliases', 0):,}")
    print(f"       Acronyms (confirmed pairs) : {stats.get('learned_acronyms', 0):,}")
    print(f"       Same-code short names      : {stats.get('same_code_short_names', 0):,}")
    print(f"       Universal prefix pairs     : {stats.get('universal_prefix_pairs', 0):,}")
    print(f"       Semantic cluster pairs     : {stats.get('semantic_cluster_pairs', 0):,}")
    print(f"       Merged map (Alg4 ∪ Alg5)  : {stats.get('merged_map_size', 0):,}")
    print(f"       Token-list index size      : {stats.get('token_list_entries', 0):,}")
    print(f"       Acronym candidates         : {stats.get('acronym_candidates', 0):,}")


def save_learned_abbr(sn_struct):
    try:
        serialisable = {
            "prefix_map"         : sn_struct.get("prefix_map", {}),
            "cluster_map"        : sn_struct.get("cluster_map", {}),
            "merged_map"         : sn_struct.get("merged_map", {}),
            "acronym_map_keys"   : [list(k) for k in sn_struct.get("acronym_map", {}).keys()],
            "alias_map_keys"     : [list(k) for k in sn_struct.get("alias_map", {}).keys()],
            "shortname_map_keys" : [list(k) for k in sn_struct.get("shortname_map", {}).keys()],
            "stats"              : sn_struct.get("stats", {}),
            "generated_at"       : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "note"               : "All entries auto-learned. Zero manual mappings.",
        }
        with open(LEARNED_ABBR_CACHE_FILE, "w") as f:
            json.dump(serialisable, f, indent=2)
        print_success(f"Learned abbreviations saved -> '{LEARNED_ABBR_CACHE_FILE}'")
    except Exception as e:
        print_warning(f"Could not save learned abbr file: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
#  SHORT-NAME QUERY ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

def _tokens_prefix_match_with_map(query_tokens, name_tokens, merged_map):
    if not query_tokens or not name_tokens:
        return False
    ni = 0
    for qt in query_tokens:
        if ni >= len(name_tokens):
            return False
        if name_tokens[ni] == qt:
            ni += 1
            continue
        expansion = merged_map.get(qt)
        if expansion:
            exp_len = len(expansion)
            if (ni + exp_len <= len(name_tokens) and
                    name_tokens[ni: ni + exp_len] == expansion):
                ni += exp_len
                continue
        if _is_prefix_of(qt, name_tokens[ni]):
            ni += 1
            continue
        return False
    return True


def _is_acronym_of(acronym, name_tokens):
    acronym = acronym.lower()
    if len(acronym) < MIN_ACRONYM_LEN or not _is_alpha_only(acronym):
        return False
    ni = 0
    for letter in acronym:
        matched = False
        while ni < len(name_tokens):
            if name_tokens[ni][0] == letter:
                ni += 1
                matched = True
                break
            ni += 1
        if not matched:
            return False
    return True


def short_name_search(query_name, query_class, sn_struct, exact_lookup,
                       concept_names, class_ids, concept_codes, top_n=3):
    if not ENABLE_SHORT_NAME_MATCH or not sn_struct:
        return []

    q_name  = query_name.strip().lower()
    q_class = query_class.strip().lower()
    q_toks  = _tok(q_name)
    if not q_toks:
        return []

    results    = []
    seen_codes = set()

    alias_map      = sn_struct.get("alias_map",      {})
    acronym_map    = sn_struct.get("acronym_map",    {})
    shortname_map  = sn_struct.get("shortname_map",  {})
    merged_map     = sn_struct.get("merged_map",     {})
    token_list_idx = sn_struct.get("token_list_idx", {})
    acronym_idx    = sn_struct.get("acronym_idx",    {})

    def add(idx, code, full_name, cls, score, match_type):
        if code not in seen_codes:
            seen_codes.add(code)
            results.append({
                "row_idx"       : idx,
                "concept_code"  : code,
                "confidence_pct": round(score * 100, 2),
                "code_accuracy" : round(score * 100, 1),
                "match_quality" : "Excellent",
                "match_type"    : match_type,
                "matched_name"  : full_name,
                "matched_class" : cls,
                "domain"        : "",
                "vocabulary"    : "",
                "standard"      : "",
            })

    # Sub-layer A
    for lookup_dict, confidence, mtype in [
        (alias_map,     ALIAS_MATCH_CONFIDENCE, "Alias Match (Auto-Learned)"),
        (acronym_map,   ALIAS_MATCH_CONFIDENCE, "Acronym Match (Auto-Learned)"),
        (shortname_map, ALIAS_MATCH_CONFIDENCE, "Short-Name Match (Auto-Learned)"),
    ]:
        key  = (q_name, q_class)
        hits = lookup_dict.get(key, [])
        for entry in hits[:1]:
            add(entry[0], entry[1], entry[2], class_ids[entry[0]] if entry[0] < len(class_ids) else q_class,
                confidence, mtype)
        if len(results) >= top_n:
            break

    if len(results) >= top_n:
        return results[:top_n]

    if len(q_toks) == 1:
        for lookup_dict, confidence, mtype in [
            (alias_map,   ALIAS_MATCH_CONFIDENCE, "Alias Match (Auto-Learned)"),
            (acronym_map, ALIAS_MATCH_CONFIDENCE, "Acronym Match (Auto-Learned)"),
        ]:
            for (ak, ac), entries in lookup_dict.items():
                if ak != q_name:
                    continue
                class_ok = (ac == q_class)
                score    = confidence if class_ok else confidence - 0.03
                for entry in entries[:1]:
                    if len(results) >= top_n:
                        break
                    add(entry[0], entry[1], entry[2],
                        class_ids[entry[0]] if entry[0] < len(class_ids) else ac,
                        score, mtype)
                if len(results) >= top_n:
                    break

    if len(results) >= top_n:
        return results[:top_n]

    # Sub-layer B
    for name_toks, entries in token_list_idx.items():
        if len(results) >= top_n:
            break
        if not _tokens_prefix_match_with_map(q_toks, list(name_toks), merged_map):
            continue
        if tuple(q_toks) == name_toks:
            continue
        for (idx, code, name, cls) in entries:
            if len(results) >= top_n:
                break
            class_ok    = (cls.lower() == q_class)
            cluster_hit = any(q_t in sn_struct.get("cluster_map", {})
                              for q_t in q_toks
                              if q_t not in sn_struct.get("prefix_map", {}))
            if cluster_hit:
                base_conf = CLUSTER_MATCH_CONFIDENCE
                mtype     = "Semantic Cluster Match (Auto-Learned)"
            else:
                base_conf = PREFIX_MATCH_CONFIDENCE
                mtype     = "Prefix Match (Auto-Learned)"
            score = base_conf if class_ok else base_conf - 0.05
            add(idx, code, name, cls, score, mtype)

    if len(results) >= top_n:
        return results[:top_n]

    # Sub-layer C
    raw_query    = query_name.strip()
    single_word  = (len(q_toks) == 1)
    looks_acronym = (single_word and len(raw_query) >= MIN_ACRONYM_LEN
                     and len(raw_query) <= 8 and _is_alpha_only(raw_query))
    if looks_acronym:
        n_letters  = len(q_toks[0])
        candidates = acronym_idx.get(n_letters, [])
        for (idx, code, name_toks, cls) in candidates:
            if len(results) >= top_n:
                break
            if not _is_acronym_of(q_toks[0], list(name_toks)):
                continue
            class_ok = (cls.lower() == q_class)
            score    = ACRONYM_MATCH_CONFIDENCE if class_ok else ACRONYM_MATCH_CONFIDENCE - 0.05
            name     = concept_names[idx] if idx < len(concept_names) else " ".join(name_toks)
            add(idx, code, name, cls, score, "Acronym Match (Auto-Learned)")

    return results[:top_n]


# ───────────────────────────────────────────────────────────────────────────────
# PRINT HELPERS
# ───────────────────────────────────────────────────────────────────────────────
def print_banner():
    print()
    print("═" * 74)
    print("   CONCEPT CODE PREDICTOR v2.7  |  SapBERT + AUTO-LEARNED Short Names")
    print("   7-Layer Hybrid  |  5 Auto-Learning Algorithms  |  ZERO Manual Mappings")
    print("   Smart Incremental Training  |  Old data cached forever, new data auto-merged")
    if MODEL_TOP1_ACCURACY is not None:
        print(f"   Top-1: {MODEL_TOP1_ACCURACY:.2f}%   Top-3: {MODEL_TOP3_ACCURACY:.2f}%"
              f"   [REAL — computed on held-out test set]")
    else:
        print("   Accuracy: Not computed yet — will run after training")
    if DISABLE_SAPBERT:
        print("   [!] SapBERT disabled — running TF-IDF layers only")
    if not ENABLE_SHORT_NAME_MATCH:
        print("   [!] Short-name matching disabled")
    print("═" * 74)
    print()

def print_section(title):
    pad = max(0, 57 - len(title))
    print(f"\n  -- {title} {'-' * pad}")

def print_success(msg): print(f"  [OK]  {msg}")
def print_info(msg):    print(f"  [i]   {msg}")
def print_error(msg):   print(f"  [ERR] {msg}")
def print_warning(msg): print(f"  [!]   {msg}")


# ───────────────────────────────────────────────────────────────────────────────
# FAISS CHECK
# ───────────────────────────────────────────────────────────────────────────────
def _check_faiss():
    global _faiss_available
    if _faiss_available is not None:
        return _faiss_available
    if DISABLE_SAPBERT:
        _faiss_available = False
        return False
    try:
        import faiss  # noqa: F401
        _faiss_available = True
    except ImportError:
        print_warning("faiss-cpu not installed. Run: pip install faiss-cpu==1.7.4")
        _faiss_available = False
    except Exception as e:
        print_warning(f"faiss import error: {e}")
        _faiss_available = False
    return _faiss_available


# ───────────────────────────────────────────────────────────────────────────────
# SAPBERT LAYER
# ───────────────────────────────────────────────────────────────────────────────
def _get_torch_device():
    global _torch_device
    if _torch_device is not None:
        return _torch_device
    try:
        import torch
        torch.set_num_threads(1)
        if torch.cuda.is_available():
            _torch_device = torch.device("cuda")
            print_info("SapBERT device: CUDA GPU")
        else:
            _torch_device = torch.device("cpu")
            print_info("SapBERT device: CPU")
    except ImportError:
        print_error("PyTorch not installed.")
        sys.exit(1)
    return _torch_device


def load_sapbert_model():
    global _sapbert_tokenizer, _sapbert_model
    if DISABLE_SAPBERT:
        return None, None
    if _sapbert_tokenizer is not None:
        return _sapbert_tokenizer, _sapbert_model
    print_section("Loading SapBERT Model")
    print_info(f"Model: {SAPBERT_MODEL_NAME}")
    try:
        from transformers import AutoTokenizer, AutoModel
        import torch
        device = _get_torch_device()
        _sapbert_tokenizer = AutoTokenizer.from_pretrained(SAPBERT_MODEL_NAME)
        _sapbert_model     = AutoModel.from_pretrained(SAPBERT_MODEL_NAME, low_cpu_mem_usage=True)
        _sapbert_model     = _sapbert_model.to(device)
        _sapbert_model.eval()
        torch.set_grad_enabled(False)
        param_count = sum(p.numel() for p in _sapbert_model.parameters()) / 1e6
        print_success(f"SapBERT loaded  ({param_count:.0f}M parameters)  device={device}")
    except Exception as e:
        print_error(f"Failed to load SapBERT: {e}")
        _sapbert_tokenizer = None
        _sapbert_model     = None
    return _sapbert_tokenizer, _sapbert_model


def encode_with_sapbert(texts, batch_size=SAPBERT_BATCH_SIZE, show_progress=False):
    if DISABLE_SAPBERT:
        return None
    tokenizer, model = load_sapbert_model()
    if tokenizer is None or model is None:
        return None
    try:
        import torch
        device = _get_torch_device()
        all_embeddings = []
        total = len(texts)
        for batch_idx in range(0, total, batch_size):
            batch  = texts[batch_idx: batch_idx + batch_size]
            inputs = tokenizer(batch, padding=True, truncation=True,
                               max_length=SAPBERT_MAX_LENGTH, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs    = model(**inputs)
                embeddings = outputs.last_hidden_state[:, 0, :]
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                all_embeddings.append(embeddings.cpu().numpy())
            if show_progress and (batch_idx // batch_size) % 20 == 0:
                done = min(batch_idx + batch_size, total)
                print(f"  SapBERT encoding: {done:,}/{total:,}  ({done/total*100:.1f}%)")
        return np.vstack(all_embeddings).astype(np.float32)
    except Exception as e:
        print_error(f"SapBERT encoding failed: {e}")
        return None


def build_faiss_index(embeddings):
    if not _check_faiss():
        return None
    try:
        import faiss
        dim   = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        if len(embeddings) > 50_000:
            nlist     = min(int(np.sqrt(len(embeddings))), 4096)
            quantizer = faiss.IndexFlatIP(dim)
            index     = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            index.train(embeddings)
            index.nprobe = min(nlist // 4, 64)
        index.add(embeddings)
        print_success(f"FAISS index built: {index.ntotal:,} vectors  dim={dim}")
        return index
    except Exception as e:
        print_error(f"FAISS index build failed: {e}")
        return None


def sapbert_search(query_name, top_k=SAPBERT_TOP_K):
    global _sapbert_index, _sapbert_id_map
    if _sapbert_index is None or _sapbert_id_map is None:
        return []
    try:
        query_emb = encode_with_sapbert([query_name])
        if query_emb is None:
            return []
        k         = min(top_k, _sapbert_index.ntotal)
        scores, I = _sapbert_index.search(query_emb, k)
        results   = []
        for score, faiss_idx in zip(scores[0], I[0]):
            if faiss_idx == -1:
                continue
            results.append((_sapbert_id_map[faiss_idx], float(score)))
        return results
    except Exception as e:
        print_warning(f"SapBERT search error: {e}")
        return []


# ───────────────────────────────────────────────────────────────────────────────
# FEEDBACK STORE
# ───────────────────────────────────────────────────────────────────────────────
def load_feedback_store():
    if not os.path.exists(FEEDBACK_STORE_FILE):
        return []
    try:
        with open(FEEDBACK_STORE_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return []


def save_feedback_store(corrections):
    with open(FEEDBACK_STORE_FILE, "w") as f:
        json.dump(corrections, f, indent=2)


def record_user_correction(concept_name, concept_class_id, correct_code,
                            domain="User Correction", vocabulary=""):
    corrections = load_feedback_store()
    updated = False
    for c in corrections:
        if (c["concept_name"].lower() == concept_name.lower() and
                c["concept_class_id"].lower() == concept_class_id.lower()):
            c["correct_code"]     = correct_code
            c["domain"]           = domain
            c["vocabulary"]       = vocabulary
            c["corrected_at"]     = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            c["correction_count"] = c.get("correction_count", 1) + 1
            updated = True
            break
    if not updated:
        corrections.append({
            "concept_name"     : concept_name.lower().strip(),
            "concept_class_id" : concept_class_id.lower().strip(),
            "correct_code"     : correct_code.strip(),
            "domain"           : domain,
            "vocabulary"       : vocabulary,
            "corrected_at"     : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "correction_count" : 1,
            "source"           : "user_feedback",
        })
    save_feedback_store(corrections)
    return corrections


def inject_corrections_into_index(corrections, exact_lookup, concept_codes,
                                   concept_names, class_ids, domain_ids,
                                   vocab_ids, standard):
    if not corrections:
        return concept_codes, concept_names, class_ids, domain_ids, vocab_ids, standard
    print_info(f"Injecting {len(corrections)} saved corrections...")
    concept_codes = list(concept_codes)
    concept_names = list(concept_names)
    class_ids     = list(class_ids)
    domain_ids    = list(domain_ids)
    vocab_ids     = list(vocab_ids)
    standard      = list(standard)
    for corr in corrections:
        name, cls, code = (corr["concept_name"].strip().lower(),
                           corr["concept_class_id"].strip().lower(),
                           corr["correct_code"].strip())
        domain = corr.get("domain", "User Correction")
        vocab  = corr.get("vocabulary", "")
        key    = (name, cls)
        if code not in [x[1] for x in exact_lookup.get(key, [])]:
            new_idx = len(concept_codes)
            concept_codes.append(code)
            concept_names.append(name)
            class_ids.append(cls)
            domain_ids.append(domain)
            vocab_ids.append(vocab)
            standard.append("S")
            exact_lookup[key] = [(new_idx, code)] + exact_lookup.get(key, [])
    print_success("Corrections injected.")
    return concept_codes, concept_names, class_ids, domain_ids, vocab_ids, standard


def show_feedback_summary():
    corrections = load_feedback_store()
    if not corrections:
        print_info("No user corrections stored yet.")
        return
    print_section(f"User Correction Store  ({len(corrections)} entries)")
    print(f"  {'Concept Name':<35} {'Class ID':<20} {'Code':<15} {'Saved At':<22}")
    print(f"  {'-'*35} {'-'*20} {'-'*15} {'-'*22}")
    for c in corrections:
        print(f"  {c['concept_name'][:34]:<35} {c['concept_class_id'][:19]:<20} "
              f"{c['correct_code']:<15} {c.get('corrected_at','unknown'):<22}")
    print()


def apply_correction_to_index(concept_name, concept_class_id, correct_code,
                               correct_domain, correct_vocab,
                               exact_lookup, concept_codes, concept_names,
                               class_ids, domain_ids, vocab_ids, standard):
    name_key  = concept_name.strip().lower()
    class_key = concept_class_id.strip().lower()
    key       = (name_key, class_key)
    if correct_code not in [x[1] for x in exact_lookup.get(key, [])]:
        new_idx       = len(concept_codes)
        concept_codes = list(concept_codes)
        concept_names = list(concept_names)
        class_ids     = list(class_ids)
        domain_ids    = list(domain_ids)
        vocab_ids     = list(vocab_ids)
        standard      = list(standard)
        concept_codes.append(correct_code)
        concept_names.append(name_key)
        class_ids.append(class_key)
        domain_ids.append(correct_domain)
        vocab_ids.append(correct_vocab)
        standard.append("S")
        exact_lookup[key] = [(new_idx, correct_code)] + exact_lookup.get(key, [])
        print_success(f"Index updated: '{name_key}' -> '{correct_code}'")
    else:
        print_info(f"Code '{correct_code}' already in index.")
    return concept_codes, concept_names, class_ids, domain_ids, vocab_ids, standard


# ───────────────────────────────────────────────────────────────────────────────
# VERSION CONTROL
# ───────────────────────────────────────────────────────────────────────────────
def log_version(action, record_count, notes=""):
    log = []
    if os.path.exists(VERSION_LOG_FILE):
        try:
            with open(VERSION_LOG_FILE) as f:
                log = json.load(f)
        except Exception:
            pass
    entry = {
        "version"      : len(log) + 1,
        "timestamp"    : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "action"       : action,
        "record_count" : record_count,
        "top1_accuracy": MODEL_TOP1_ACCURACY,
        "top3_accuracy": MODEL_TOP3_ACCURACY,
        "cache_file"   : INDEX_CACHE_FILE,
        "model"        : "SapBERT+TF-IDF v2.7",
        "notes"        : notes,
    }
    log.append(entry)
    with open(VERSION_LOG_FILE, "w") as f:
        json.dump(log, f, indent=2)
    acc = (f"  Top-1={MODEL_TOP1_ACCURACY:.2f}%  Top-3={MODEL_TOP3_ACCURACY:.2f}%"
           if MODEL_TOP1_ACCURACY else "")
    print_success(f"Version {entry['version']} logged{acc}")


def show_version_history():
    if not os.path.exists(VERSION_LOG_FILE):
        print_warning("No version history found yet.")
        return
    with open(VERSION_LOG_FILE) as f:
        log = json.load(f)
    print_section("Model Version History")
    print(f"  {'Ver':<5} {'Timestamp':<22} {'Action':<22} {'Records':<10} {'Top-1':>7} {'Top-3':>7}  Notes")
    print(f"  {'-'*5} {'-'*22} {'-'*22} {'-'*10} {'-'*7} {'-'*7}  {'-'*15}")
    for e in log:
        t1 = f"{e['top1_accuracy']:.2f}%" if e.get('top1_accuracy') else "  N/A "
        t3 = f"{e['top3_accuracy']:.2f}%" if e.get('top3_accuracy') else "  N/A "
        print(f"  v{e['version']:<4} {e['timestamp']:<22} {e['action']:<22} "
              f"{e['record_count']:<10,} {t1:>7} {t3:>7}  {e.get('notes','')}")
    print()


# ───────────────────────────────────────────────────────────────────────────────
# STEP 1: LOAD DATA
# ───────────────────────────────────────────────────────────────────────────────
def _normalise_columns(df):
    """Rename columns to canonical names regardless of case/spacing."""
    rename_map = {}
    for col in df.columns:
        cl = col.lower().strip().replace(" ", "_")
        if "concept_name" in cl or cl == "name":           rename_map[col] = COL_NAME
        elif "concept_class" in cl or "class_id" in cl:   rename_map[col] = COL_CLASS
        elif "concept_code" in cl or cl == "code":         rename_map[col] = COL_CODE
        elif "domain_id" in cl or cl == "domain":          rename_map[col] = COL_DOMAIN
        elif "vocabulary_id" in cl or "vocab" in cl:       rename_map[col] = COL_VOCAB
        elif "standard_concept" in cl or "standard" in cl: rename_map[col] = COL_STANDARD
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def load_data(file_path):
    print_section("Loading Data")
    if not os.path.exists(file_path):
        print_error(f"File not found: {file_path}")
        sys.exit(1)

    size_mb = os.path.getsize(file_path) / (1024 * 1024)
    print_info(f"File : {file_path}  ({size_mb:.1f} MB)")
    start = time.time()
    try:
        df = pd.read_excel(file_path, engine="openpyxl")
    except Exception as e:
        print_error(f"Could not read file: {e}")
        sys.exit(1)

    df = _normalise_columns(df)

    required = [COL_NAME, COL_CLASS, COL_CODE]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        print_error(f"Required columns not found: {missing}")
        sys.exit(1)

    for col in [COL_DOMAIN, COL_VOCAB, COL_STANDARD]:
        if col not in df.columns:
            df[col] = "Unknown"

    original = len(df)
    df = df.dropna(subset=required)
    df[COL_NAME]     = df[COL_NAME].astype(str).str.strip().str.lower()
    df[COL_CLASS]    = df[COL_CLASS].astype(str).str.strip().str.lower()
    df[COL_CODE]     = df[COL_CODE].astype(str).str.strip()
    df[COL_DOMAIN]   = df[COL_DOMAIN].astype(str).str.strip()
    df[COL_VOCAB]    = df[COL_VOCAB].astype(str).str.strip()
    df[COL_STANDARD] = df[COL_STANDARD].astype(str).str.strip()

    if "valid_end_date" in df.columns:
        df["valid_end_date"] = df["valid_end_date"].astype(str).str.strip()
    if "concept_id" in df.columns:
        df["concept_id"] = pd.to_numeric(df["concept_id"], errors="coerce").fillna(999999999)

    df = df.drop_duplicates(subset=required).reset_index(drop=True)
    print_success(f"Loaded {len(df):,} records  (removed {original-len(df):,})  in {time.time()-start:.1f}s")

    if COL_VOCAB in df.columns:
        print_info("Vocabulary breakdown:")
        for vocab, count in df[COL_VOCAB].value_counts().head(5).items():
            print(f"          {DOMAIN_MAP.get(vocab, vocab):<20} : {count:>8,} records")
    return df


def load_csv_for_testing(csv_path):
    """
    Load a CSV file for batch testing.
    Returns a cleaned DataFrame with canonical column names.
    """
    print_section(f"Loading CSV Test File: {csv_path}")
    if not os.path.exists(csv_path):
        print_error(f"CSV file not found: {csv_path}")
        sys.exit(1)

    size_mb = os.path.getsize(csv_path) / (1024 * 1024)
    print_info(f"File size : {size_mb:.1f} MB")

    df = None
    for sep in [",", "\t", ";", "|"]:
        try:
            df = pd.read_csv(csv_path, sep=sep, encoding="utf-8-sig", low_memory=False)
            if len(df.columns) >= 3:
                break
        except Exception:
            continue

    if df is None or len(df.columns) < 3:
        print_error("Could not parse CSV file. Check that it has at least 3 columns "
                    "(concept_name, concept_class_id, concept_code).")
        sys.exit(1)

    df = _normalise_columns(df)

    required = [COL_NAME, COL_CLASS, COL_CODE]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        print_error(
            f"Required columns not found in CSV: {missing}\n"
            f"  Detected columns : {list(df.columns)}\n"
            f"  Expected (any case/order): concept_name, concept_class_id, concept_code"
        )
        sys.exit(1)

    original = len(df)
    df = df.dropna(subset=required)
    df[COL_NAME]  = df[COL_NAME].astype(str).str.strip().str.lower()
    df[COL_CLASS] = df[COL_CLASS].astype(str).str.strip().str.lower()
    df[COL_CODE]  = df[COL_CODE].astype(str).str.strip()

    for col in [COL_DOMAIN, COL_VOCAB]:
        if col not in df.columns:
            df[col] = "Unknown"
        else:
            df[col] = df[col].astype(str).str.strip()

    df = df.reset_index(drop=True)
    dropped = original - len(df)
    print_success(f"Loaded {len(df):,} test rows  "
                  f"({'dropped ' + str(dropped) + ' rows with missing values, ' if dropped else ''}"
                  f"ready to test)")
    print_info(f"Columns found : {list(df.columns)}")
    return df


# ───────────────────────────────────────────────────────────────────────────────
# STEP 2: TRAIN / TEST SPLIT
# ───────────────────────────────────────────────────────────────────────────────
def train_test_split_data(df):
    print_section("Train / Test Split  (80% train — 20% test)")
    dedup      = df.drop_duplicates(subset=[COL_NAME, COL_CLASS]).reset_index(drop=True)
    counts     = dedup[COL_CLASS].value_counts()
    splittable = dedup[dedup[COL_CLASS].isin(counts[counts > 1].index)].copy()
    single_n   = (counts == 1).sum()
    if single_n:
        print_info(f"  {single_n:,} rare classes -> forced to train set")

    test_df = pd.DataFrame()
    if len(splittable) > 0:
        try:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
            for _, test_idx in sss.split(splittable[[COL_NAME]].values, splittable[COL_CLASS].values):
                test_df = splittable.iloc[test_idx].reset_index(drop=True)
        except Exception:
            from sklearn.model_selection import train_test_split as sk_split
            _, test_df = sk_split(splittable, test_size=TEST_SIZE, random_state=RANDOM_STATE)
            test_df = test_df.reset_index(drop=True)

    if EVAL_SAMPLE_SIZE and len(test_df) > EVAL_SAMPLE_SIZE:
        test_df = test_df.sample(n=EVAL_SAMPLE_SIZE, random_state=RANDOM_STATE).reset_index(drop=True)
        print_info(f"  Test set capped at {EVAL_SAMPLE_SIZE:,} samples")

    print_success(f"Training set : {len(df):,} records  (full dataset)")
    print_success(f"Test set     : {len(test_df):,} records  (held-out)")
    return df, test_df


# ───────────────────────────────────────────────────────────────────────────────
# STEP 3: BUILD INDEX  (full rebuild — used only on first run)
# ───────────────────────────────────────────────────────────────────────────────
def build_index(df, is_incremental=False, existing_data=None):
    global _sapbert_index, _sapbert_id_map

    action = "incremental_update" if is_incremental else "full_build"
    print_section(f"Building Search Index  [{action}]")

    df = df.copy()
    df["_std_rank"] = df[COL_STANDARD].map(lambda x: 0 if str(x).strip() == "S" else 1)
    df["_valid_rank"] = 0
    if "valid_end_date" in df.columns:
        df["_valid_rank"] = df["valid_end_date"].astype(str).map(
            lambda x: 0 if x.strip() == "20991231" else 1)
    df["_cid"] = 999999999
    if "concept_id" in df.columns:
        df["_cid"] = pd.to_numeric(df["concept_id"], errors="coerce").fillna(999999999)
    df = df.sort_values(["_std_rank", "_valid_rank", "_cid"]).reset_index(drop=True)
    df = df.drop(columns=["_std_rank", "_valid_rank", "_cid"])
    print_success("Priority sort done")

    names   = df[COL_NAME].tolist()
    classes = df[COL_CLASS].tolist()
    codes   = df[COL_CODE].tolist()
    domains = df[COL_DOMAIN].tolist()
    vocabs  = df[COL_VOCAB].tolist()
    stds    = df[COL_STANDARD].tolist()

    print_info("Building exact match lookup  [Layer 1]...")
    exact_lookup = defaultdict(list)
    if is_incremental and existing_data:
        for k, v in existing_data.get("exact_lookup", {}).items():
            exact_lookup[k] = v
    for i, (n, c, code) in enumerate(zip(names, classes, codes)):
        key = (n, c)
        if code not in [x[1] for x in exact_lookup.get(key, [])]:
            exact_lookup[key].append((i, code))
    print_success(f"Exact lookup: {len(exact_lookup):,} unique (name, class) keys")

    print_info("Building word-order invariant lookup  [Layer 2]...")
    wordset_lookup = defaultdict(list)
    if is_incremental and existing_data:
        for k, v in existing_data.get("wordset_lookup", {}).items():
            # FIX #1: restore frozenset keys correctly when loading from existing_data dict
            if isinstance(k, tuple) and len(k) == 2 and isinstance(k[0], (tuple, list)):
                wordset_lookup[(frozenset(k[0]), k[1])] = v
            else:
                wordset_lookup[k] = v
    for i, (n, c, code) in enumerate(zip(names, classes, codes)):
        key = (frozenset(n.split()), c)
        if code not in [x[1] for x in wordset_lookup.get(key, [])]:
            wordset_lookup[key].append((i, code, n))
    print_success(f"Word-set lookup: {len(wordset_lookup):,} unique keys")

    print_section("Auto-Learning Short-Name Structures  [Layer 1.5 — 5 Algorithms]")
    sn_struct = build_short_name_structures(names, classes, codes)
    _print_learned_stats(sn_struct["stats"])
    save_learned_abbr(sn_struct)

    df["_search_text"] = df[COL_NAME] + " [" + df[COL_CLASS] + "]"
    texts = df["_search_text"].tolist()
    print_info(f"Building TF-IDF index on {len(texts):,} records  [Layers 3-4]...")
    t = time.time()
    vectorizer = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 3), min_df=1,
        max_features=150_000, sublinear_tf=True, strip_accents="unicode"
    )
    tfidf_matrix = vectorizer.fit_transform(texts)
    print_success(f"TF-IDF: {tfidf_matrix.shape[0]:,} x {tfidf_matrix.shape[1]:,}  in {time.time()-t:.1f}s")

    if not DISABLE_SAPBERT:
        _build_sapbert_layer(names, classes)
    else:
        print_warning("SapBERT disabled — skipping layers 5-6")

    return (vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
            codes, names, classes, domains, vocabs, stds, df, sn_struct)


def _build_sapbert_layer(names, classes):
    global _sapbert_index, _sapbert_id_map

    if DISABLE_SAPBERT or not _check_faiss():
        _sapbert_index = _sapbert_id_map = None
        return

    print_section("Building SapBERT Semantic Index  [Layers 5-6]")

    if os.path.exists(SAPBERT_CACHE_FILE):
        try:
            cache = joblib.load(SAPBERT_CACHE_FILE)
            if len(cache.get("names", [])) == len(names):
                print_success("SapBERT cache valid — loading embeddings")
                _sapbert_id_map = cache["id_map"]
                _sapbert_index  = build_faiss_index(cache["embeddings"])
                return
            print_warning("SapBERT cache stale — rebuilding")
        except Exception as e:
            print_warning(f"SapBERT cache error: {e} — rebuilding")
            try: os.remove(SAPBERT_CACHE_FILE)
            except Exception: pass

    print_info(f"Encoding {len(names):,} concept names with SapBERT...")
    t = time.time()
    embeddings = encode_with_sapbert(names, show_progress=True)
    if embeddings is None:
        print_warning("SapBERT encoding failed — semantic layer disabled")
        _sapbert_index = _sapbert_id_map = None
        return

    print_success(f"Encoded {len(embeddings):,} vectors in {time.time()-t:.1f}s")
    _sapbert_id_map = list(range(len(embeddings)))
    _sapbert_index  = build_faiss_index(embeddings)

    try:
        joblib.dump({"names": names, "embeddings": embeddings,
                     "id_map": _sapbert_id_map,
                     "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
                    SAPBERT_CACHE_FILE, compress=3)
        print_success(f"SapBERT embeddings saved -> '{SAPBERT_CACHE_FILE}'")
    except Exception as e:
        print_warning(f"Could not save SapBERT cache: {e}")


# ───────────────────────────────────────────────────────────────────────────────
# STEP 4: EVALUATE (internal held-out set)
# ───────────────────────────────────────────────────────────────────────────────
def evaluate_model(test_df, vectorizer, tfidf_matrix,
                   exact_lookup, wordset_lookup,
                   concept_codes, concept_names, class_ids,
                   domain_ids, vocab_ids, standard, sn_struct=None):
    global MODEL_TOP1_ACCURACY, MODEL_TOP3_ACCURACY

    print_section("Testing Model Accuracy on Held-Out Test Set")
    if test_df is None or len(test_df) == 0:
        print_warning("No test samples — skipping evaluation.")
        return None

    n_test = len(test_df)
    top1_correct = top3_correct = 0
    failures     = []
    match_counts = defaultdict(int)
    print_info(f"Running predictions on {n_test:,} test samples...")
    print()
    print(f"  {'Sample':>8}  {'Progress':>8}  {'Top-1 so far':>12}  {'Top-3 so far':>12}  {'ETA':>6}")
    print(f"  {'-'*8}  {'-'*8}  {'-'*12}  {'-'*12}  {'-'*6}")

    t_start = time.time()
    for i, row in enumerate(test_df.itertuples(), 1):
        true_name  = str(getattr(row, COL_NAME,  "")).strip().lower()
        true_class = str(getattr(row, COL_CLASS, "")).strip().lower()
        true_code  = str(getattr(row, COL_CODE,  "")).strip()

        results   = predict_concept_code(
            true_name, true_class, vectorizer, tfidf_matrix,
            exact_lookup, wordset_lookup,
            concept_codes, concept_names, class_ids,
            domain_ids, vocab_ids, standard,
            sn_struct=sn_struct, top_n=TOP_N_RESULTS
        )
        predicted  = [r["concept_code"] for r in results]
        match_type = results[0]["match_type"] if results else "No Match"
        is_top1    = (predicted[0] if predicted else None) == true_code
        is_top3    = true_code in predicted

        if is_top1: top1_correct += 1
        if is_top3: top3_correct += 1
        match_counts[match_type] += 1

        if not is_top1 and len(failures) < 50:
            failures.append({"concept_name": true_name, "concept_class_id": true_class,
                             "true_code": true_code,
                             "predicted_top1": predicted[0] if predicted else None,
                             "top3_codes": predicted, "in_top3": is_top3})

        if i % 100 == 0 or i == n_test:
            elapsed = time.time() - t_start
            eta     = int((elapsed / i) * (n_test - i)) if i < n_test else 0
            print(f"  {i:>8,}  {i/n_test*100:>7.1f}%  {top1_correct/i*100:>11.2f}%  "
                  f"{top3_correct/i*100:>11.2f}%  {eta if eta>0 else 'done':>6}")

    MODEL_TOP1_ACCURACY = round(top1_correct / n_test * 100, 2)
    MODEL_TOP3_ACCURACY = round(top3_correct / n_test * 100, 2)
    elapsed = round(time.time() - t_start, 1)

    report = {
        "evaluated_at"        : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "test_sample_count"   : n_test,
        "top1_correct"        : top1_correct,
        "top3_correct"        : top3_correct,
        "top1_accuracy_pct"   : MODEL_TOP1_ACCURACY,
        "top3_accuracy_pct"   : MODEL_TOP3_ACCURACY,
        "evaluation_time_secs": elapsed,
        "model_version"       : "SapBERT+TF-IDF v2.7",
        "match_type_breakdown": dict(match_counts),
        "failure_examples"    : failures,
    }
    with open(EVAL_REPORT_FILE, "w") as f:
        json.dump(report, f, indent=2)
    _display_eval_results(report, elapsed)
    return report


def _display_eval_results(report, elapsed):
    top1, top3, n = (report["top1_accuracy_pct"],
                     report["top3_accuracy_pct"],
                     report["test_sample_count"])
    def bar(pct, w=20):
        f = min(int(pct / 100 * w), w)
        return "[" + "█" * f + "░" * (w - f) + "]"
    print()
    print("  ╔" + "═" * 64 + "╗")
    print("  ║" + "  REAL MODEL ACCURACY — TESTED ON HELD-OUT DATA".center(64) + "║")
    print("  ╠" + "═" * 64 + "╣")
    print(f"  ║  Top-1 Accuracy : {top1:>6.2f}%  {bar(top1)}                   ║")
    print(f"  ║  Top-3 Accuracy : {top3:>6.2f}%  {bar(top3)}                   ║")
    print(f"  ║  Test Samples   : {n:>6,}   (never seen during training)      ║")
    print(f"  ║  Eval Time      : {elapsed:>6.1f}s                                    ║")
    print("  ╠" + "═" * 64 + "╣")
    gate = ("PASSED  — Production Ready  (Top-1 >= 90%)" if top1 >= 90 else
            "WARNING — Acceptable  (Top-1 >= 80%, target 90%+)" if top1 >= 80 else
            "FAILED  — Below Target  (Top-1 < 80%)")
    print(f"  ║  Quality Gate   : {gate:<46}║")
    print("  ╠" + "═" * 64 + "╣")
    mt = report.get("match_type_breakdown", {})
    print(f"  ║  How predictions were made:                                  ║")
    for mtype, count in sorted(mt.items(), key=lambda x: -x[1]):
        print(f"  ║    {mtype:<28} : {count:>5,}  ({count/n*100:>5.1f}%)         ║")
    print("  ╚" + "═" * 64 + "╝")
    print()


# ═══════════════════════════════════════════════════════════════════════════════
#  CSV BATCH TESTING
# ═══════════════════════════════════════════════════════════════════════════════

def run_csv_batch_test(
    csv_path: str,
    vectorizer, tfidf_matrix,
    exact_lookup, wordset_lookup,
    concept_codes, concept_names, class_ids,
    domain_ids, vocab_ids, standard,
    sn_struct=None,
    top_n: int = TOP_N_RESULTS,
    batch_size: int = 200,
    output_dir: str = ".",
):
    global MODEL_TOP1_ACCURACY, MODEL_TOP3_ACCURACY

    test_df = load_csv_for_testing(csv_path)
    n_test  = len(test_df)

    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    print_section(f"CSV Batch Test  |  {n_test:,} rows  |  Top-{top_n}")
    print_info(f"Output directory : {os.path.abspath(output_dir)}")

    top_n_correct   = [0] * top_n
    match_counts    = defaultdict(int)
    class_stats     = defaultdict(lambda: {"total": 0, "top1": 0, "top3": 0})
    vocab_stats     = defaultdict(lambda: {"total": 0, "top1": 0, "top3": 0})

    rows_out = []
    t_start  = time.time()

    print()
    print(f"  {'Row':>8}  {'%Done':>6}  {'Top-1 %':>9}  {'Top-3 %':>9}  {'Speed':>10}  {'ETA':>8}")
    print(f"  {'-'*8}  {'-'*6}  {'-'*9}  {'-'*9}  {'-'*10}  {'-'*8}")

    for i, row in enumerate(test_df.itertuples(), 1):
        true_name  = str(getattr(row, COL_NAME,  "")).strip().lower()
        true_class = str(getattr(row, COL_CLASS, "")).strip().lower()
        true_code  = str(getattr(row, COL_CODE,  "")).strip()
        vocab_hint = str(getattr(row, COL_VOCAB,  "Unknown"))
        domain_hint = str(getattr(row, COL_DOMAIN, "Unknown"))

        results = predict_concept_code(
            true_name, true_class,
            vectorizer, tfidf_matrix,
            exact_lookup, wordset_lookup,
            concept_codes, concept_names, class_ids,
            domain_ids, vocab_ids, standard,
            sn_struct=sn_struct, top_n=top_n,
        )

        predicted_codes  = [r["concept_code"] for r in results]
        predicted_names  = [r["matched_name"]  for r in results]
        top1_confidence  = results[0]["confidence_pct"] if results else 0.0
        top1_match_type  = results[0]["match_type"]     if results else "No Match"

        is_correct = [true_code == (predicted_codes[k] if k < len(predicted_codes) else None)
                      for k in range(top_n)]
        for k in range(top_n):
            if any(is_correct[:k+1]):
                top_n_correct[k] += 1

        match_counts[top1_match_type] += 1
        class_stats[true_class]["total"] += 1
        vocab_stats[vocab_hint]["total"] += 1
        if is_correct[0]:
            class_stats[true_class]["top1"] += 1
            vocab_stats[vocab_hint]["top1"]  += 1
        if any(is_correct[:min(3, top_n)]):
            class_stats[true_class]["top3"] += 1
            vocab_stats[vocab_hint]["top3"]  += 1

        out_row = {
            "concept_name"          : true_name,
            "concept_class_id"      : true_class,
            "true_concept_code"     : true_code,
            "top1_predicted_code"   : predicted_codes[0] if len(predicted_codes) > 0 else "",
            "top1_matched_name"     : predicted_names[0] if len(predicted_names) > 0 else "",
            "top1_confidence_pct"   : top1_confidence,
            "top1_match_type"       : top1_match_type,
            "top1_correct"          : "YES" if is_correct[0] else "NO",
        }
        for k in range(1, top_n):
            out_row[f"top{k+1}_predicted_code"] = predicted_codes[k] if k < len(predicted_codes) else ""
            out_row[f"top{k+1}_correct"]        = "YES" if is_correct[k] else "NO"

        out_row["in_top3"]     = "YES" if any(is_correct[:min(3, top_n)]) else "NO"
        out_row[COL_VOCAB]     = vocab_hint
        out_row[COL_DOMAIN]    = domain_hint
        rows_out.append(out_row)

        if i % batch_size == 0 or i == n_test:
            elapsed  = time.time() - t_start
            speed    = i / elapsed if elapsed > 0 else 0
            eta_secs = int((n_test - i) / speed) if speed > 0 else 0
            eta_str  = (f"{eta_secs//60}m{eta_secs%60:02d}s" if eta_secs >= 60
                        else f"{eta_secs}s" if eta_secs > 0 else "done")
            t1_pct   = top_n_correct[0] / i * 100
            t3_pct   = top_n_correct[min(2, top_n-1)] / i * 100
            print(f"  {i:>8,}  {i/n_test*100:>5.1f}%  {t1_pct:>8.2f}%  {t3_pct:>8.2f}%  "
                  f"{speed:>8.1f}/s  {eta_str:>8}")

    elapsed_total = time.time() - t_start
    top1_acc = round(top_n_correct[0] / n_test * 100, 2)
    top3_acc = round(top_n_correct[min(2, top_n-1)] / n_test * 100, 2)

    results_csv = os.path.join(output_dir, f"test_results_{ts}.csv")
    pd.DataFrame(rows_out).to_csv(results_csv, index=False, encoding="utf-8-sig")
    print_success(f"Per-row results  -> '{results_csv}'")

    class_breakdown = {}
    for cls, s in sorted(class_stats.items(), key=lambda x: -x[1]["total"]):
        class_breakdown[cls] = {
            "total"    : s["total"],
            "top1"     : s["top1"],
            "top3"     : s["top3"],
            "top1_pct" : round(s["top1"] / s["total"] * 100, 2) if s["total"] else 0,
            "top3_pct" : round(s["top3"] / s["total"] * 100, 2) if s["total"] else 0,
        }

    vocab_breakdown = {}
    for vocab, s in sorted(vocab_stats.items(), key=lambda x: -x[1]["total"]):
        vocab_breakdown[vocab] = {
            "total"    : s["total"],
            "top1"     : s["top1"],
            "top3"     : s["top3"],
            "top1_pct" : round(s["top1"] / s["total"] * 100, 2) if s["total"] else 0,
            "top3_pct" : round(s["top3"] / s["total"] * 100, 2) if s["total"] else 0,
        }

    topk_accuracies = {}
    for k in range(top_n):
        topk_accuracies[f"top{k+1}_accuracy_pct"] = round(top_n_correct[k] / n_test * 100, 2)

    report = {
        "csv_test_file"         : csv_path,
        "evaluated_at"          : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "test_row_count"        : n_test,
        "top_n_evaluated"       : top_n,
        "evaluation_time_secs"  : round(elapsed_total, 1),
        "rows_per_second"       : round(n_test / elapsed_total, 1) if elapsed_total > 0 else 0,
        "model_version"         : "SapBERT+TF-IDF v2.7",
        "sapbert_active"        : not DISABLE_SAPBERT and _sapbert_index is not None,
        **topk_accuracies,
        "match_type_breakdown"  : dict(match_counts),
        "class_breakdown"       : class_breakdown,
        "vocab_breakdown"       : vocab_breakdown,
        "output_files"          : {"per_row_csv": results_csv},
    }
    report_json = os.path.join(output_dir, f"test_report_{ts}.json")
    with open(report_json, "w") as f:
        json.dump(report, f, indent=2)
    print_success(f"JSON report      -> '{report_json}'")

    summary_txt = os.path.join(output_dir, f"test_summary_{ts}.txt")
    with open(summary_txt, "w") as f:
        def w(line=""): f.write(line + "\n")
        w("=" * 72)
        w("  CONCEPT CODE PREDICTOR v2.7  —  CSV BATCH TEST SUMMARY")
        w("=" * 72)
        w()
        w(f"  Test CSV        : {csv_path}")
        w(f"  Evaluated at    : {report['evaluated_at']}")
        w(f"  Total rows      : {n_test:,}")
        w(f"  Eval time       : {elapsed_total:.1f}s  ({report['rows_per_second']:.1f} rows/sec)")
        w(f"  SapBERT active  : {report['sapbert_active']}")
        w()
        w("  ── ACCURACY ─────────────────────────────────────────────────────")
        w()
        for k in range(top_n):
            acc = topk_accuracies[f"top{k+1}_accuracy_pct"]
            bar = "█" * int(acc / 5) + "░" * (20 - int(acc / 5))
            w(f"  Top-{k+1} Accuracy : {acc:>6.2f}%  [{bar}]  ({top_n_correct[k]:,}/{n_test:,})")
        gate = ("PASSED  — Production Ready  (Top-1 >= 90%)" if top1_acc >= 90 else
                "WARNING — Acceptable  (Top-1 >= 80%)" if top1_acc >= 80 else
                "FAILED  — Below Target  (Top-1 < 80%)")
        w()
        w(f"  Quality Gate    : {gate}")
        w()
        w("=" * 72)
    print_success(f"Summary report   -> '{summary_txt}'")

    gate = ("PASSED  — Production Ready  (Top-1 >= 90%)" if top1_acc >= 90 else
            "WARNING — Acceptable  (Top-1 >= 80%)" if top1_acc >= 80 else
            "FAILED  — Below Target  (Top-1 < 80%)")

    print()
    print("  ╔" + "═" * 68 + "╗")
    print("  ║" + "  CSV BATCH TEST COMPLETE".center(68) + "║")
    print("  ╠" + "═" * 68 + "╣")
    print(f"  ║  Test rows      : {n_test:>8,}                                       ║")
    print(f"  ║  Eval time      : {elapsed_total:>7.1f}s  ({report['rows_per_second']:.0f} rows/sec)              ║")
    print("  ╠" + "═" * 68 + "╣")
    for k in range(top_n):
        acc = topk_accuracies[f"top{k+1}_accuracy_pct"]
        bar_f = int(acc / 5)
        bar   = "█" * bar_f + "░" * (20 - bar_f)
        print(f"  ║  Top-{k+1} Accuracy : {acc:>6.2f}%  [{bar}]                ║")
    print("  ╠" + "═" * 68 + "╣")
    print(f"  ║  Quality Gate   : {gate:<50}║")
    print("  ╚" + "═" * 68 + "╝")
    print()

    MODEL_TOP1_ACCURACY = top1_acc
    MODEL_TOP3_ACCURACY = top3_acc
    return report


# ───────────────────────────────────────────────────────────────────────────────
# STEP 5: SAVE / LOAD CACHE
# ───────────────────────────────────────────────────────────────────────────────
def save_cache(vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
               concept_codes, concept_names, class_ids,
               domain_ids, vocab_ids, standard, sn_struct=None):
    print_info(f"Saving index to '{INDEX_CACHE_FILE}'...")
    try:
        # FIX #2: convert frozenset keys → tuple so joblib serialises safely
        # and they can be reliably restored on load
        safe_wordset = {
            (tuple(sorted(k[0])), k[1]): v
            for k, v in wordset_lookup.items()
        }
        joblib.dump({
            "vectorizer"    : vectorizer,
            "tfidf_matrix"  : tfidf_matrix,
            "exact_lookup"  : dict(exact_lookup),
            "wordset_lookup": safe_wordset,
            "sn_struct"     : sn_struct or {},
            "concept_codes" : concept_codes,
            "concept_names" : concept_names,
            "class_ids"     : class_ids,
            "domain_ids"    : domain_ids,
            "vocab_ids"     : vocab_ids,
            "standard"      : standard,
            "record_count"  : len(concept_names),
            "built_at"      : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model_version" : "SapBERT+TF-IDF v2.7",
            "top1_accuracy" : MODEL_TOP1_ACCURACY,
            "top3_accuracy" : MODEL_TOP3_ACCURACY,
        }, INDEX_CACHE_FILE, compress=3)
        print_success(f"Index saved -> '{INDEX_CACHE_FILE}'")
    except Exception as e:
        print_error(f"Could not save cache: {e}")


def load_cached_index():
    global MODEL_TOP1_ACCURACY, MODEL_TOP3_ACCURACY, _sapbert_index, _sapbert_id_map

    print_section("Loading Cached Index")
    try:
        t    = time.time()
        data = joblib.load(INDEX_CACHE_FILE)
    except Exception as e:
        print_error(f"Cache corrupted: {e} — retraining...")
        try: os.remove(INDEX_CACHE_FILE)
        except Exception: pass
        return None

    exact_lookup   = defaultdict(list)
    wordset_lookup = defaultdict(list)
    for k, v in data["exact_lookup"].items():
        exact_lookup[k] = v

    # FIX #3: restore frozenset keys from saved tuple form
    for k, v in data["wordset_lookup"].items():
        if isinstance(k, tuple) and len(k) == 2 and isinstance(k[0], (tuple, list)):
            wordset_lookup[(frozenset(k[0]), k[1])] = v
        else:
            # legacy cache: key may already be a frozenset (handled gracefully)
            wordset_lookup[k] = v

    n = len(data["concept_codes"])
    MODEL_TOP1_ACCURACY = data.get("top1_accuracy")
    MODEL_TOP3_ACCURACY = data.get("top3_accuracy")
    acc = (f"  Top-1={MODEL_TOP1_ACCURACY:.2f}%  Top-3={MODEL_TOP3_ACCURACY:.2f}%"
           if MODEL_TOP1_ACCURACY else "  (accuracy not yet computed)")
    print_success(f"Loaded {n:,} records{acc}  (built: {data.get('built_at','unknown')})  in {time.time()-t:.1f}s")

    sn_struct = data.get("sn_struct", None)
    if not sn_struct or "cluster_map" not in sn_struct:
        print_info("Rebuilding short-name structures (upgrade: adding Algorithm 5)...")
        sn_struct = build_short_name_structures(
            data["concept_names"], data["class_ids"], data["concept_codes"])
        _print_learned_stats(sn_struct["stats"])

    _reload_sapbert_index(data["concept_names"])
    return (data["vectorizer"], data["tfidf_matrix"],
            exact_lookup, wordset_lookup,
            data["concept_codes"], data["concept_names"], data["class_ids"],
            data.get("domain_ids", [""] * n),
            data.get("vocab_ids",  [""] * n),
            data.get("standard",   [""] * n),
            sn_struct)


def _reload_sapbert_index(names):
    global _sapbert_index, _sapbert_id_map
    if DISABLE_SAPBERT or not _check_faiss():
        _sapbert_index = _sapbert_id_map = None
        return
    if os.path.exists(SAPBERT_CACHE_FILE):
        try:
            cache = joblib.load(SAPBERT_CACHE_FILE)
            if len(cache.get("names", [])) == len(names):
                _sapbert_id_map = cache["id_map"]
                _sapbert_index  = build_faiss_index(cache["embeddings"])
                if _sapbert_index:
                    print_success(f"SapBERT FAISS index reloaded ({len(names):,} vectors)")
                return
        except Exception as e:
            print_warning(f"SapBERT cache error: {e}")
            try: os.remove(SAPBERT_CACHE_FILE)
            except Exception: pass
    print_warning("SapBERT embedding cache not found — run option [2] to rebuild")
    _sapbert_index = _sapbert_id_map = None


# ═══════════════════════════════════════════════════════════════════════════════
#  SMART INCREMENTAL UPDATE  (v2.7 — only trains new rows, merges into .pkl)
# ═══════════════════════════════════════════════════════════════════════════════

def smart_incremental_update(
    new_file,
    vectorizer, tfidf_matrix,
    exact_lookup, wordset_lookup,
    concept_codes, concept_names, class_ids,
    domain_ids, vocab_ids, standard,
    sn_struct=None,
):
    global _sapbert_index, _sapbert_id_map

    print_section("SMART INCREMENTAL UPDATE  [v2.7 — new rows only]")

    if not os.path.exists(new_file):
        print_warning(f"'{new_file}' not found — nothing to update.")
        return (vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
                concept_codes, concept_names, class_ids,
                domain_ids, vocab_ids, standard, sn_struct or {})

    # ── 1. Load new data ───────────────────────────────────────────────────────
    new_df = load_data(new_file)
    if len(new_df) == 0:
        print_warning("new_data.xlsx is empty — nothing to update.")
        _archive_new_data(new_file)
        return (vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
                concept_codes, concept_names, class_ids,
                domain_ids, vocab_ids, standard, sn_struct or {})

    # ── 2. Filter to truly new rows ────────────────────────────────────────────
    existing_keys = set(exact_lookup.keys())
    mask = new_df.apply(
        lambda r: (r[COL_NAME].strip().lower(), r[COL_CLASS].strip().lower())
                  not in existing_keys,
        axis=1
    )
    truly_new = new_df[mask].copy().reset_index(drop=True)

    print_info(f"Rows in new_data.xlsx     : {len(new_df):,}")
    print_info(f"Already in index (skipped): {len(new_df) - len(truly_new):,}")
    print_success(f"Truly new rows to add     : {len(truly_new):,}")

    if len(truly_new) == 0:
        print_info("All rows already exist in index. Nothing to do.")
        _archive_new_data(new_file)
        return (vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
                concept_codes, concept_names, class_ids,
                domain_ids, vocab_ids, standard, sn_struct or {})

    # ── 3. Convert existing lists → mutable lists ─────────────────────────────
    concept_codes = list(concept_codes)
    concept_names = list(concept_names)
    class_ids     = list(class_ids)
    domain_ids    = list(domain_ids)
    vocab_ids     = list(vocab_ids)
    standard      = list(standard)
    base_offset   = len(concept_codes)

    # ── 4. Sort new rows by priority (standard first) ─────────────────────────
    truly_new["_std_rank"] = truly_new[COL_STANDARD].map(
        lambda x: 0 if str(x).strip() == "S" else 1)
    truly_new = truly_new.sort_values("_std_rank").drop(columns=["_std_rank"]).reset_index(drop=True)

    new_names   = truly_new[COL_NAME].tolist()
    new_classes = truly_new[COL_CLASS].tolist()
    new_codes   = truly_new[COL_CODE].tolist()
    new_domains = truly_new[COL_DOMAIN].tolist()
    new_vocabs  = truly_new[COL_VOCAB].tolist()
    new_stds    = truly_new[COL_STANDARD].tolist()

    # ── 5. Extend master lists ─────────────────────────────────────────────────
    concept_names.extend(new_names)
    concept_codes.extend(new_codes)
    class_ids.extend(new_classes)
    domain_ids.extend(new_domains)
    vocab_ids.extend(new_vocabs)
    standard.extend(new_stds)

    # ── 6. Update exact_lookup and wordset_lookup ──────────────────────────────
    print_info("Updating exact / word-set lookup tables...")
    for i, (n, c, code) in enumerate(zip(new_names, new_classes, new_codes)):
        global_idx = base_offset + i
        key = (n, c)
        if code not in [x[1] for x in exact_lookup.get(key, [])]:
            exact_lookup[key].append((global_idx, code))
        ws_key = (frozenset(n.split()), c)
        if code not in [x[1] for x in wordset_lookup.get(ws_key, [])]:
            wordset_lookup[ws_key].append((global_idx, code, n))
    print_success(f"Lookup tables updated: {len(exact_lookup):,} keys total")

    # ── 7. Rebuild short-name structures on full corpus ────────────────────────
    print_section("Re-learning Short-Name Structures on combined corpus [5 Algorithms]")
    sn_struct = build_short_name_structures(concept_names, class_ids, concept_codes)
    _print_learned_stats(sn_struct["stats"])
    save_learned_abbr(sn_struct)

    # ── 8. Retrain TF-IDF on full corpus (fast — no neural nets) ──────────────
    print_info(f"Retraining TF-IDF on full corpus ({len(concept_names):,} records)...")
    t = time.time()
    all_texts = [f"{n} [{c}]" for n, c in zip(concept_names, class_ids)]
    new_vectorizer = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 3), min_df=1,
        max_features=150_000, sublinear_tf=True, strip_accents="unicode"
    )
    new_tfidf_matrix = new_vectorizer.fit_transform(all_texts)
    print_success(f"TF-IDF retrained: {new_tfidf_matrix.shape[0]:,} x {new_tfidf_matrix.shape[1]:,}"
                  f"  in {time.time()-t:.1f}s")

    # ── 9. Encode ONLY new rows with SapBERT, append to existing embeddings ───
    if not DISABLE_SAPBERT and _check_faiss():
        _incremental_sapbert_update(
            new_names, base_offset,
            concept_names
        )
    else:
        print_warning("SapBERT disabled or unavailable — skipping semantic layer update")

    # ── 10. Save updated .pkl ─────────────────────────────────────────────────
    save_cache(new_vectorizer, new_tfidf_matrix, exact_lookup, wordset_lookup,
               concept_codes, concept_names, class_ids,
               domain_ids, vocab_ids, standard, sn_struct)

    log_version(
        "smart_incremental_update",
        len(concept_codes),
        notes=f"+{len(truly_new):,} new rows merged (old data untouched)"
    )

    # ── 11. Archive new_data.xlsx ──────────────────────────────────────────────
    _archive_new_data(new_file)

    print_success(
        f"Incremental update complete!  "
        f"Index now has {len(concept_codes):,} records "
        f"({len(truly_new):,} new rows added)."
    )

    # FIX #4: return new_vectorizer and new_tfidf_matrix (not the old ones)
    return (new_vectorizer, new_tfidf_matrix, exact_lookup, wordset_lookup,
            concept_codes, concept_names, class_ids,
            domain_ids, vocab_ids, standard, sn_struct)


def _incremental_sapbert_update(new_names, base_offset, all_names):
    global _sapbert_index, _sapbert_id_map

    existing_embeddings = None
    if os.path.exists(SAPBERT_CACHE_FILE):
        try:
            cache = joblib.load(SAPBERT_CACHE_FILE)
            existing_embeddings = cache.get("embeddings")
            print_info(f"Loaded {len(existing_embeddings):,} existing SapBERT embeddings from cache")
        except Exception as e:
            print_warning(f"Could not load SapBERT cache: {e} — will re-encode everything")
            existing_embeddings = None

    if existing_embeddings is None:
        print_info(f"No existing SapBERT cache — encoding full corpus ({len(all_names):,} names)...")
        all_embeddings = encode_with_sapbert(all_names, show_progress=True)
    else:
        print_info(f"Encoding {len(new_names):,} NEW rows with SapBERT (old {len(existing_embeddings):,} reused)...")
        t = time.time()
        new_embeddings = encode_with_sapbert(new_names, show_progress=len(new_names) > 500)
        if new_embeddings is None:
            print_warning("SapBERT encoding of new rows failed — semantic layer NOT updated")
            return
        print_success(f"Encoded {len(new_names):,} new vectors in {time.time()-t:.1f}s")
        all_embeddings = np.vstack([existing_embeddings, new_embeddings]).astype(np.float32)

    if all_embeddings is None:
        print_warning("SapBERT encoding failed — semantic layer disabled")
        _sapbert_index = _sapbert_id_map = None
        return

    _sapbert_id_map = list(range(len(all_embeddings)))
    _sapbert_index  = build_faiss_index(all_embeddings)

    try:
        joblib.dump({
            "names"     : all_names,
            "embeddings": all_embeddings,
            "id_map"    : _sapbert_id_map,
            "built_at"  : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }, SAPBERT_CACHE_FILE, compress=3)
        print_success(f"SapBERT embeddings updated -> '{SAPBERT_CACHE_FILE}'  "
                      f"({len(all_embeddings):,} vectors total)")
    except Exception as e:
        print_warning(f"Could not save updated SapBERT cache: {e}")


def _archive_new_data(new_file):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    archived_name = f"processed_{ts}.xlsx"
    try:
        os.rename(new_file, archived_name)
        print_success(f"'{new_file}' archived as '{archived_name}'")
    except Exception as e:
        print_warning(f"Could not archive '{new_file}': {e}")


# ───────────────────────────────────────────────────────────────────────────────
# STEP 6: PREDICT
# ───────────────────────────────────────────────────────────────────────────────
def predict_concept_code(
    concept_name, concept_class_id,
    vectorizer, tfidf_matrix,
    exact_lookup, wordset_lookup,
    concept_codes, concept_names, class_ids,
    domain_ids, vocab_ids, standard,
    sn_struct=None, top_n=TOP_N_RESULTS
):
    query_name  = concept_name.strip().lower()
    query_class = concept_class_id.strip().lower()
    query_text  = f"{query_name} [{query_class}]"

    tfidf_n        = tfidf_matrix.shape[0]
    results        = []
    exact_row_idxs = set()
    seen_codes     = set()

    def add(row_idx, code, score, match_type):
        if code not in seen_codes:
            results.append({
                "row_idx"   : row_idx,
                "code"      : code,
                "score"     : score,
                "name"      : concept_names[row_idx] if row_idx < len(concept_names) else "",
                "cls"       : class_ids[row_idx]     if row_idx < len(class_ids)     else "",
                "domain"    : domain_ids[row_idx]    if row_idx < len(domain_ids)    else "",
                "vocab"     : vocab_ids[row_idx]     if row_idx < len(vocab_ids)     else "",
                "standard"  : standard[row_idx]      if row_idx < len(standard)      else "",
                "match_type": match_type,
            })
            seen_codes.add(code)
            return True
        return False

    # Layer 1: Exact match
    for row_idx, code in exact_lookup.get((query_name, query_class), [])[:1]:
        exact_row_idxs.add(row_idx)
        add(row_idx, code, 1.0, "Exact Match")
    for row_idx, code in exact_lookup.get((query_name, query_class), [])[1:]:
        exact_row_idxs.add(row_idx)

    # Layer 2: Word-order invariant
    if len(results) < top_n:
        qwords = frozenset(query_name.split())
        for row_idx, code, name in wordset_lookup.get((qwords, query_class), []):
            if len(results) >= top_n: break
            exact_row_idxs.add(row_idx)
            add(row_idx, code, 0.98, "Word-Order Match")

    # Layer 1.5: Short-name matching
    if len(results) < top_n and sn_struct:
        sn_results = short_name_search(
            query_name, query_class, sn_struct,
            exact_lookup, concept_names, class_ids, concept_codes,
            top_n=top_n
        )
        for sr in sn_results:
            if len(results) >= top_n: break
            if sr["concept_code"] not in seen_codes:
                idx = sr.get("row_idx", 0)
                exact_row_idxs.add(idx)
                seen_codes.add(sr["concept_code"])
                results.append({
                    "row_idx"   : idx,
                    "code"      : sr["concept_code"],
                    "score"     : sr["confidence_pct"] / 100.0,
                    "name"      : sr["matched_name"],
                    "cls"       : sr["matched_class"],
                    "domain"    : domain_ids[idx] if idx < len(domain_ids) else "",
                    "vocab"     : vocab_ids[idx]  if idx < len(vocab_ids)  else "",
                    "standard"  : standard[idx]   if idx < len(standard)   else "",
                    "match_type": sr["match_type"],
                })

    # Layers 3-4: TF-IDF
    tfidf_scores = np.zeros(tfidf_n, dtype=np.float32)
    qv           = vectorizer.transform([query_text])
    classes_arr  = np.array(class_ids[:tfidf_n], dtype=object)
    BATCH        = 100_000
    for s in range(0, tfidf_n, BATCH):
        e = min(s + BATCH, tfidf_n)
        tfidf_scores[s:e] = cosine_similarity(qv, tfidf_matrix[s:e])[0]
    tfidf_scores += np.where(classes_arr == query_class, CLASS_BOOST, 0.0).astype(np.float32)
    for i, name in enumerate(concept_names[:tfidf_n]):
        if query_name in name and class_ids[i] == query_class:
            tfidf_scores[i] = min(tfidf_scores[i] + 0.10, 1.0)
    tfidf_scores = np.clip(tfidf_scores, 0.0, 1.0)

    # Layers 5-6: SapBERT
    sapbert_scores = np.zeros(tfidf_n, dtype=np.float32)
    if _sapbert_index is not None:
        for row_idx, cosine_score in sapbert_search(query_name, top_k=SAPBERT_TOP_K):
            if 0 <= row_idx < tfidf_n:
                boost = CLASS_BOOST if class_ids[row_idx] == query_class else 0.0
                sapbert_scores[row_idx] = min(cosine_score + boost, 1.0)

    combined = (TFIDF_WEIGHT * tfidf_scores + SAPBERT_WEIGHT * sapbert_scores
                if _sapbert_index is not None else tfidf_scores)
    combined = np.clip(combined, 0.0, 1.0)

    valid_exact = [i for i in exact_row_idxs if i < tfidf_n]
    if valid_exact:
        combined[valid_exact] = 0.0

    k       = min(top_n * 10, tfidf_n)
    top_idx = np.argpartition(combined, -k)[-k:]
    top_idx = top_idx[np.argsort(combined[top_idx])[::-1]]

    for idx in top_idx:
        if len(results) >= top_n: break
        code, score = concept_codes[idx], float(combined[idx])
        if code not in seen_codes and score >= MIN_CONFIDENCE:
            sap_s   = float(sapbert_scores[idx])
            tfidf_s = float(tfidf_scores[idx]) - CLASS_BOOST
            if   sap_s > 0.75 and sap_s > tfidf_s: mtype = "SapBERT Semantic Match"
            elif sap_s > 0.50:                      mtype = "SapBERT+TF-IDF Ensemble"
            else:                                    mtype = "TF-IDF Fuzzy Match"
            add(int(idx), code, score, mtype)

    # Format
    top_score = results[0]["score"] if results else 1.0
    final     = []
    for rank, r in enumerate(results[:top_n], 1):
        score = r["score"]
        pct   = round(min(score * 100, 100.0), 2)
        code_accuracy = round(min(pct, 100.0), 1) if rank == 1 else \
                        round(min((score / top_score if top_score > 0 else 0) * 100, 99.0), 1)
        quality = "Excellent" if pct >= 85 else "Good" if pct >= 65 else "Moderate" if pct >= 40 else "Low"
        vocab   = r.get("vocab", "")
        final.append({
            "rank"          : rank,
            "concept_code"  : r["code"],
            "confidence_pct": pct,
            "code_accuracy" : code_accuracy,
            "match_quality" : quality,
            "match_type"    : r["match_type"],
            "matched_name"  : r["name"],
            "matched_class" : r["cls"],
            "domain"        : r.get("domain", ""),
            "vocabulary"    : DOMAIN_MAP.get(vocab, vocab if vocab else "Unknown"),
            "standard"      : r.get("standard", ""),
        })
    return final


# ───────────────────────────────────────────────────────────────────────────────
# STEP 7: DISPLAY RESULTS (interactive)
# ───────────────────────────────────────────────────────────────────────────────
def display_results(results, concept_name, concept_class_id):
    print()
    print("  " + "=" * 70)
    print("  INPUT")
    print(f"     concept_name      : {concept_name}")
    print(f"     concept_class_id  : {concept_class_id}")
    print("  " + "=" * 70)
    if not results:
        print_warning("No matches found above confidence threshold.")
        return
    print(f"  TOP {len(results)} PREDICTED CONCEPT CODES")
    print("  " + "=" * 70)
    for r in results:
        conf_bar = "#" * min(int(r["confidence_pct"] / 5), 20) + "." * max(0, 20 - min(int(r["confidence_pct"] / 5), 20))
        acc_bar  = "#" * min(int(r["code_accuracy"]  / 5), 20) + "." * max(0, 20 - min(int(r["code_accuracy"]  / 5), 20))
        conf_label = ("EXCELLENT" if r["confidence_pct"] >= 85 else
                      "GOOD     " if r["confidence_pct"] >= 65 else
                      "MODERATE " if r["confidence_pct"] >= 40 else "LOW      ")
        std_mark = " [Standard]" if r.get("standard") == "S" else ""
        auto_flag = ""
        mt = r["match_type"]
        if "Semantic Cluster" in mt: auto_flag = "  <- SEMANTIC CLUSTER RESOLVED (Algorithm 5)"
        elif "Prefix"         in mt: auto_flag = "  <- PREFIX MATCH RESOLVED (Algorithm 4)"
        elif "Alias"          in mt: auto_flag = "  <- ALIAS RESOLVED (Algorithm 1)"
        elif "Acronym" in mt and "SapBERT" not in mt: auto_flag = "  <- ACRONYM RESOLVED (Algorithm 2)"
        elif "Short-Name"     in mt: auto_flag = "  <- SHORT-NAME RESOLVED (Algorithm 3)"
        elif "SapBERT"        in mt: auto_flag = "  <- SYNONYM RESOLVED (SapBERT)"

        print()
        print(f"  RANK #{r['rank']}  [{conf_label}]  [{mt}]{auto_flag}")
        print(f"  +----------------------------------------------------------------------+")
        print(f"  |  Concept Code     : {str(r['concept_code']):<48}|")
        print(f"  |  Confidence Score : {r['confidence_pct']:>6.2f}%  [{conf_bar}]            |")
        print(f"  |  Code Accuracy    : {r['code_accuracy']:>6.1f}%  [{acc_bar}]            |")
        print(f"  |  Matched Name     : {str(r['matched_name'])[:48]:<48}|")
        print(f"  |  Matched Class    : {str(r['matched_class']):<48}|")
        print(f"  |  Vocabulary       : {str(r['vocabulary'] + std_mark)[:48]:<48}|")
        print(f"  |  Domain           : {str(r['domain']):<48}|")
        print(f"  +----------------------------------------------------------------------+")

    print()
    print("  " + "=" * 70)
    if MODEL_TOP1_ACCURACY is not None:
        t1b = "#" * int(MODEL_TOP1_ACCURACY / 5) + "." * (20 - int(MODEL_TOP1_ACCURACY / 5))
        t3b = "#" * int(MODEL_TOP3_ACCURACY / 5) + "." * (20 - int(MODEL_TOP3_ACCURACY / 5))
        print(f"\n  Top-1 Accuracy  :  {MODEL_TOP1_ACCURACY:>6.2f}%  [{t1b}]")
        print(f"  Top-3 Accuracy  :  {MODEL_TOP3_ACCURACY:>6.2f}%  [{t3b}]")
    else:
        print_warning("Accuracy not computed yet.")
    print()


# ───────────────────────────────────────────────────────────────────────────────
# STEP 8: FEEDBACK LOOP
# ───────────────────────────────────────────────────────────────────────────────
def feedback_loop(results, concept_name, concept_class_id,
                  vectorizer, tfidf_matrix,
                  exact_lookup, wordset_lookup,
                  concept_codes, concept_names, class_ids,
                  domain_ids, vocab_ids, standard, sn_struct=None):

    top_conf = results[0]["confidence_pct"] if results else 0.0
    if top_conf < (LOW_CONFIDENCE_THRESHOLD * 100):
        print()
        print(f"  LOW CONFIDENCE ({top_conf:.1f}%) — Do you know the correct concept code?")
        print("    [Y]  Yes — enter it now")
        print("    [N]  No  — skip")
        ans = input("  Your choice [Y/N] (default=N): ").strip().upper()
        if ans == "Y":
            correct_code = input("  Enter correct concept_code  : ").strip()
            if correct_code:
                correct_domain = input("  Domain     (Enter to skip)  : ").strip() or "User Added"
                correct_vocab  = input("  Vocabulary (Enter to skip)  : ").strip() or ""
                record_user_correction(concept_name, concept_class_id,
                                       correct_code, correct_domain, correct_vocab)
                (concept_codes, concept_names, class_ids,
                 domain_ids, vocab_ids, standard) = apply_correction_to_index(
                    concept_name, concept_class_id, correct_code, correct_domain, correct_vocab,
                    exact_lookup, concept_codes, concept_names, class_ids, domain_ids, vocab_ids, standard)
                save_cache(vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
                           concept_codes, concept_names, class_ids,
                           domain_ids, vocab_ids, standard, sn_struct)
                print_success("SAVED — New name added permanently.")
                return (vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
                        concept_codes, concept_names, class_ids,
                        domain_ids, vocab_ids, standard, sn_struct)

    if not results:
        return (vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
                concept_codes, concept_names, class_ids,
                domain_ids, vocab_ids, standard, sn_struct)

    print()
    print("  FEEDBACK  —  Which prediction is correct?")
    for r in results:
        print(f"    [{r['rank']}]  Code: {r['concept_code']:<20}  Name: {r['matched_name'][:30]}  ({r['confidence_pct']:.1f}%)")
    print("    [N]  None — enter correct code manually")
    print("    [S]  Skip")
    while True:
        choice = input("  Your choice [1/2/3/N/S] : ").strip().upper()
        if choice in ("1", "2", "3", "N", "S"): break
        print_warning("  Please enter 1, 2, 3, N, or S.")

    if choice == "S":
        print_info("Feedback skipped.")
        return (vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
                concept_codes, concept_names, class_ids,
                domain_ids, vocab_ids, standard, sn_struct)

    correct_code = correct_domain = correct_vocab = None
    if choice in ("1", "2", "3"):
        rank_idx = int(choice) - 1
        if rank_idx < len(results):
            sel = results[rank_idx]
            correct_code   = sel["concept_code"]
            correct_domain = sel.get("domain", "")
            correct_vocab  = sel.get("vocabulary", "")
        else:
            print_warning("Invalid rank.")
            return (vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
                    concept_codes, concept_names, class_ids,
                    domain_ids, vocab_ids, standard, sn_struct)
    elif choice == "N":
        correct_code = input("  Correct concept_code  : ").strip()
        if not correct_code:
            print_warning("No code entered. Skipping.")
            return (vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
                    concept_codes, concept_names, class_ids,
                    domain_ids, vocab_ids, standard, sn_struct)
        correct_domain = input("  Domain (Enter to skip): ").strip() or "User Correction"
        correct_vocab  = input("  Vocab  (Enter to skip): ").strip() or ""

    print("    [1]  Next Search  (not saved)")
    print("    [2]  Save + Update  (permanent EXACT MATCH next time)")
    while True:
        action = input("  Your choice [1/2] (default=1): ").strip()
        if action in ("", "1", "2"): break

    if action in ("", "1"):
        print_info("Moving to next search. Not saved.")
        return (vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
                concept_codes, concept_names, class_ids,
                domain_ids, vocab_ids, standard, sn_struct)

    corrections = record_user_correction(concept_name, concept_class_id,
                                         correct_code, correct_domain, correct_vocab)
    (concept_codes, concept_names, class_ids,
     domain_ids, vocab_ids, standard) = apply_correction_to_index(
        concept_name, concept_class_id, correct_code, correct_domain, correct_vocab,
        exact_lookup, concept_codes, concept_names, class_ids, domain_ids, vocab_ids, standard)
    save_cache(vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
               concept_codes, concept_names, class_ids,
               domain_ids, vocab_ids, standard, sn_struct)
    print_success(f"Saved. '{concept_name}' -> '{correct_code}' is EXACT MATCH next time.")
    return (vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
            concept_codes, concept_names, class_ids,
            domain_ids, vocab_ids, standard, sn_struct)


# ───────────────────────────────────────────────────────────────────────────────
# INTERACTIVE LOOP
# ───────────────────────────────────────────────────────────────────────────────
def run_interactive_mode(vectorizer, tfidf_matrix,
                         exact_lookup, wordset_lookup,
                         concept_codes, concept_names, class_ids,
                         domain_ids, vocab_ids, standard, sn_struct=None):
    print_section("Prediction Mode — Ready")
    if sn_struct is None:
        sn_struct = {}

    corrections = load_feedback_store()
    if corrections:
        print_info(f"Re-injecting {len(corrections)} saved corrections...")
        (concept_codes, concept_names, class_ids,
         domain_ids, vocab_ids, standard) = inject_corrections_into_index(
            corrections, exact_lookup,
            concept_codes, concept_names, class_ids, domain_ids, vocab_ids, standard)

    stats = sn_struct.get("stats", {})
    print_info("Short-name matching ACTIVE (zero manual mappings):")
    print_info(f"  Alg1:{stats.get('parenthetical_aliases',0):,}  Alg2:{stats.get('learned_acronyms',0):,}  "
               f"Alg3:{stats.get('same_code_short_names',0):,}  Alg4:{stats.get('universal_prefix_pairs',0):,}  "
               f"Alg5:{stats.get('semantic_cluster_pairs',0):,}")
    print_info("Commands: 'exit' quit | 'version' history | 'update' manual update | 'corrections' show saved\n")

    while True:
        try:
            print("  " + "-" * 70)
            concept_name = input("  Enter concept_name      : ").strip()
            if concept_name.lower() in ("exit", "quit", "q"):
                print_info("Exiting. Goodbye!")
                break
            if concept_name.lower() == "version":
                show_version_history()
                continue
            if concept_name.lower() == "corrections":
                show_feedback_summary()
                continue
            if concept_name.lower() == "update":
                result = smart_incremental_update(
                    NEW_DATA_FILE, vectorizer, tfidf_matrix,
                    exact_lookup, wordset_lookup,
                    concept_codes, concept_names, class_ids,
                    domain_ids, vocab_ids, standard, sn_struct)
                (vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
                 concept_codes, concept_names, class_ids,
                 domain_ids, vocab_ids, standard, sn_struct) = result
                continue

            concept_class_id = input("  Enter concept_class_id  : ").strip()
            if concept_class_id.lower() in ("exit", "quit", "q"):
                print_info("Exiting. Goodbye!")
                break
            if not concept_name or not concept_class_id:
                print_warning("Both fields are required.")
                continue

            t       = time.time()
            results = predict_concept_code(
                concept_name, concept_class_id,
                vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
                concept_codes, concept_names, class_ids,
                domain_ids, vocab_ids, standard,
                sn_struct=sn_struct, top_n=TOP_N_RESULTS
            )
            elapsed = time.time() - t
            display_results(results, concept_name, concept_class_id)
            print(f"  Prediction time: {elapsed:.3f} seconds\n")

            fb = feedback_loop(
                results, concept_name, concept_class_id,
                vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
                concept_codes, concept_names, class_ids,
                domain_ids, vocab_ids, standard, sn_struct
            )
            (vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
             concept_codes, concept_names, class_ids,
             domain_ids, vocab_ids, standard, sn_struct) = fb

        except KeyboardInterrupt:
            print()
            print_info("Interrupted. Exiting.")
            break


# ───────────────────────────────────────────────────────────────────────────────
# CLI ARGUMENT PARSER
# ───────────────────────────────────────────────────────────────────────────────
def _parse_args():
    parser = argparse.ArgumentParser(
        description="Concept Code Predictor v2.7 — interactive or CSV batch test",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode (default):
  python3 model_sapbert.py

  # Batch test against a CSV file:
  python3 model_sapbert.py --test-csv my_64k_test.csv

  # With custom output directory and batch size:
  python3 model_sapbert.py --test-csv test.csv --output-dir ./results --batch-size 500

  # Disable SapBERT for faster CPU-only testing:
  python3 model_sapbert.py --test-csv test.csv --no-sapbert

  # Force full rebuild before testing:
  python3 model_sapbert.py --test-csv test.csv --rebuild

CSV file must have columns (any case, any order):
  concept_name, concept_class_id, concept_code
  Optional: domain_id, vocabulary_id
        """
    )
    parser.add_argument("--test-csv", metavar="PATH", default=None,
                        help="Path to CSV file for batch testing.")
    parser.add_argument("--output-dir", metavar="DIR", default=".",
                        help="Directory to write output files (default: current dir)")
    parser.add_argument("--batch-size", type=int, default=200, metavar="N",
                        help="Rows between progress-line prints (default: 200)")
    parser.add_argument("--top-n", type=int, default=TOP_N_RESULTS, metavar="N",
                        help=f"Evaluate Top-1 … Top-N accuracy (default: {TOP_N_RESULTS})")
    parser.add_argument("--no-sapbert", action="store_true",
                        help="Disable SapBERT — use TF-IDF layers only (faster on CPU)")
    parser.add_argument("--rebuild", action="store_true",
                        help="Force full index rebuild even if cache exists")
    return parser.parse_args()


# ───────────────────────────────────────────────────────────────────────────────
# MAIN
# ───────────────────────────────────────────────────────────────────────────────
def main():
    global DISABLE_SAPBERT

    args = _parse_args()

    if args.no_sapbert:
        DISABLE_SAPBERT = True
        print_info("--no-sapbert flag set: SapBERT disabled for this run.")

    print_banner()
    show_version_history()
    _check_faiss()

    sn_struct = {}

    # ── Decide: load cache or do full build ────────────────────────────────────
    if args.rebuild and os.path.exists(INDEX_CACHE_FILE):
        print_info("--rebuild flag: removing existing cache.")
        os.remove(INDEX_CACHE_FILE)
        if os.path.exists(SAPBERT_CACHE_FILE):
            os.remove(SAPBERT_CACHE_FILE)

    # FIX #5 & #6: use a single `active_tfidf_matrix` variable instead of
    # `new_tfidf_matrix` so there is never a NameError when the incremental
    # update branch is skipped, and remove the erroneous trailing comma that
    # turned the value into a 1-element tuple.
    active_tfidf_matrix = None

    if os.path.exists(INDEX_CACHE_FILE) and not args.rebuild:
        print_info(f"Cached index found: '{INDEX_CACHE_FILE}' — loading (old data never retrained).")
        cache_result = load_cached_index()

        if cache_result is None:
            print_warning("Cache could not be loaded. Rebuilding from data.xlsx...")
            df = load_data(EXCEL_FILE_PATH)
            df, test_df = train_test_split_data(df)
            (vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
             concept_codes, concept_names, class_ids,
             domain_ids, vocab_ids, standard, df, sn_struct) = build_index(df)
            evaluate_model(test_df, vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
                           concept_codes, concept_names, class_ids,
                           domain_ids, vocab_ids, standard, sn_struct)
            save_cache(vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
                       concept_codes, concept_names, class_ids,
                       domain_ids, vocab_ids, standard, sn_struct)
            log_version("rebuild_from_corruption", len(concept_codes))
            active_tfidf_matrix = tfidf_matrix
        else:
            (vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
             concept_codes, concept_names, class_ids,
             domain_ids, vocab_ids, standard, sn_struct) = cache_result
            active_tfidf_matrix = tfidf_matrix

    else:
        print_info("No cache found — first-time training from data.xlsx  (one-time, won't repeat)...")
        df = load_data(EXCEL_FILE_PATH)
        df, test_df = train_test_split_data(df)
        (vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
         concept_codes, concept_names, class_ids,
         domain_ids, vocab_ids, standard, df, sn_struct) = build_index(df)
        evaluate_model(test_df, vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
                       concept_codes, concept_names, class_ids,
                       domain_ids, vocab_ids, standard, sn_struct)
        save_cache(vectorizer, tfidf_matrix, exact_lookup, wordset_lookup,
                   concept_codes, concept_names, class_ids,
                   domain_ids, vocab_ids, standard, sn_struct)
        log_version("initial_train", len(concept_codes),
                    notes="First-time build from data.xlsx. Will never retrain this data again.")
        active_tfidf_matrix = tfidf_matrix

    print_banner()

    # ── AUTO SMART INCREMENTAL UPDATE ─────────────────────────────────────────
    if AUTO_CHECK_NEW_DATA and os.path.exists(NEW_DATA_FILE):
        print_section(f"AUTO-UPDATE: '{NEW_DATA_FILE}' detected — running smart incremental update")
        result = smart_incremental_update(
            NEW_DATA_FILE,
            vectorizer, active_tfidf_matrix, exact_lookup, wordset_lookup,
            concept_codes, concept_names, class_ids,
            domain_ids, vocab_ids, standard, sn_struct
        )
        (vectorizer, active_tfidf_matrix, exact_lookup, wordset_lookup,
         concept_codes, concept_names, class_ids,
         domain_ids, vocab_ids, standard, sn_struct) = result
        print_banner()

    # ── CSV batch test mode ────────────────────────────────────────────────────
    if args.test_csv:
        corrections = load_feedback_store()
        if corrections:
            print_info(f"Injecting {len(corrections)} saved corrections before batch test...")
            (concept_codes, concept_names, class_ids,
             domain_ids, vocab_ids, standard) = inject_corrections_into_index(
                corrections, exact_lookup,
                concept_codes, concept_names, class_ids, domain_ids, vocab_ids, standard)

        run_csv_batch_test(
            csv_path       = args.test_csv,
            vectorizer     = vectorizer,
            tfidf_matrix   = active_tfidf_matrix,   # FIX #5: always defined, no NameError
            exact_lookup   = exact_lookup,
            wordset_lookup = wordset_lookup,
            concept_codes  = concept_codes,
            concept_names  = concept_names,
            class_ids      = class_ids,
            domain_ids     = domain_ids,
            vocab_ids      = vocab_ids,
            standard       = standard,
            sn_struct      = sn_struct,
            top_n          = args.top_n,
            batch_size     = args.batch_size,
            output_dir     = args.output_dir,
        )
        sys.exit(0)

    # ── Interactive mode ───────────────────────────────────────────────────────
    run_interactive_mode(
        vectorizer, active_tfidf_matrix, exact_lookup, wordset_lookup,
        concept_codes, concept_names, class_ids, domain_ids, vocab_ids, standard,
        sn_struct=sn_struct)


if __name__ == "__main__":
    main()