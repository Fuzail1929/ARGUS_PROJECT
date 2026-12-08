"""Document-level train/val/test split of benchmark_qa.jsonl + fixed RAG eval set.

- Rows sharing any source document land in the same split (union-find), so no
  source document is seen in both training and test.
- Split is stratified by question_type (greedy fill per type).
- Eval set: N items per question_type from test, each with a fixed retrieved
  context = BM25 top chunks from gold doc(s) + one hard-negative distractor doc.

Usage: python src/benchmark/make_split.py --data data --per-type 15
"""
import argparse, gzip, json, random, re, collections
from rank_bm25 import BM25Okapi

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--per-type", type=int, default=15)
ap.add_argument("--ctx-words", type=int, default=1100)
ap.add_argument("--seed", type=int, default=13)
a = ap.parse_args()
rng = random.Random(a.seed)
tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())

rows = [json.loads(l) for l in open(f"{a.data}/benchmark/benchmark_qa.jsonl")]

# --- union-find over shared docs
parent = list(range(len(rows)))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i
first = {}
for i, r in enumerate(rows):
    for d in r["source_doc_ids"]:
        if d in first: parent[find(i)] = find(first[d])
        else: first[d] = i
groups = collections.defaultdict(list)
for i in range(len(rows)): groups[find(i)].append(i)
groups = list(groups.values()); rng.shuffle(groups)

# --- greedy stratified assignment (80/10/10)
target = {"train": .8, "val": .1, "test": .1}
tot = collections.Counter(r["question_type"] for r in rows)
have = {s: collections.Counter() for s in target}
assign = {}
for g in groups:
    types = collections.Counter(rows[i]["question_type"] for i in g)
    def deficit(s): return sum(target[s] * tot[t] - have[s][t] for t in types)
    s = max(target, key=deficit)
    for i in g: assign[i] = s
    have[s].update(types)

import os
os.makedirs(f"{a.data}/qa/splits", exist_ok=True)
for s in target:
    with open(f"{a.data}/benchmark/splits/{s}.jsonl", "w") as f:
        for i, r in enumerate(rows):
            if assign[i] == s: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(s, sum(have[s].values()), dict(have[s]))

# leakage check
docs_of = {s: {d for i, r in enumerate(rows) if assign[i] == s for d in r["source_doc_ids"]} for s in target}
print("doc overlap train/test:", len(docs_of["train"] & docs_of["test"]), " train/val:", len(docs_of["train"] & docs_of["val"]))

# --- eval set from test
test = [r for i, r in enumerate(rows) if assign[i] == "test"]
by_t = collections.defaultdict(list)
for r in test: by_t[r["question_type"]].append(r)
ev = []
for t, L in sorted(by_t.items()):
    rng.shuffle(L); ev += L[: a.per_type]

corpus = {}
with gzip.open(f"{a.data}/corpus_full.jsonl.gz", "rt") as f:
    for l in f:
        d = json.loads(l)
        if d.get("doc_type") == "market_notice": continue
        corpus[d["doc_id"]] = d
ids = list(corpus)
title_bm = BM25Okapi([tok(corpus[i]["title"]) for i in ids])

def chunks(doc_id, size=180, stride=150):
    w = corpus[doc_id]["text"].split()
    return [(doc_id, " ".join(w[k:k + size])) for k in range(0, max(1, len(w) - 30), stride)] or [(doc_id, " ".join(w))]

norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()
hit = 0; nq = 0
for r in ev:
    gold = r["source_doc_ids"]
    sc = title_bm.get_scores(tok(r["question"]))
    distract = next(ids[j] for j in sorted(range(len(ids)), key=lambda j: -sc[j]) if ids[j] not in gold)
    cand = [c for d in gold + [distract] for c in chunks(d)]
    bm = BM25Okapi([tok(c[1]) for c in cand])
    s = bm.get_scores(tok(r["question"]))
    order = sorted(range(len(cand)), key=lambda j: -s[j])
    picked, words = [], 0
    if r["question_type"] == "multi_hop":  # guarantee each gold doc is represented
        for d in gold:
            j = next(j for j in order if cand[j][0] == d); picked.append(j); words += len(cand[j][1].split())
    for j in order:
        if words >= a.ctx_words: break
        if j not in picked: picked.append(j); words += len(cand[j][1].split())
    picked.sort(key=lambda j: (cand[j][0], j))
    meta = lambda d: corpus[d]
    r["context"] = [{"doc_id": cand[j][0], "title": meta(cand[j][0])["title"], "ref_no": meta(cand[j][0]).get("ref_no"),
                     "date": meta(cand[j][0]).get("date"), "text": cand[j][1]} for j in picked]
    r["distractor_doc_id"] = distract
    ctx = norm(" ".join(c["text"] for c in r["context"]))
    for e in r["evidence"]:
        nq += 1; hit += norm(e["quote"]) in ctx
with open(f"{a.data}/benchmark/splits/eval_rag.jsonl", "w") as f:
    for r in ev: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"eval items {len(ev)}  types {collections.Counter(r['question_type'] for r in ev)}")
print(f"retrieval ceiling: {hit}/{nq} gold evidence quotes fully inside context")
