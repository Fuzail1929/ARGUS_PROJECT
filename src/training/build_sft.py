"""Build chat-format fine-tuning data from the train/val splits.

Each example gets a retrieved context built the same way as eval_rag.jsonl
(BM25 chunks of the gold doc(s) + one hard-negative distractor doc, ~1100 words),
except that every chunk holding a gold evidence quote is always included, so the
model never learns to answer without support. The prompt is the exact one used by
src/evaluation/run_eval.py; the target is in its ANSWER / EVIDENCE format.

Usage: python src/training/build_sft.py   -> data/sft/{train,val}.jsonl
"""
import gzip, json, os, random, re, sys, collections
from rank_bm25 import BM25Okapi

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "evaluation"))
from run_eval import SYSTEM, LONG  # same prompt as the evaluation

CTX_WORDS, SEED = 1100, 13
rng = random.Random(SEED)
tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())
norm = lambda s: re.sub(r"\s+", " ", s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')).strip().lower()

corpus = {}
with gzip.open("data/corpus_full.jsonl.gz", "rt") as f:
    for l in f:
        d = json.loads(l)
        if d.get("doc_type") != "market_notice":
            corpus[d["doc_id"]] = d
ids = list(corpus)
title_bm = BM25Okapi([tok(corpus[i]["title"]) for i in ids])


def chunks(doc_id, size=180, stride=150):
    w = corpus[doc_id]["text"].split()
    return [(doc_id, " ".join(w[k:k + size])) for k in range(0, max(1, len(w) - 30), stride)] or [(doc_id, " ".join(w))]


def quote_window(doc_id, quote, pad=60):
    """A chunk around a quote that straddles two regular chunks."""
    w = corpus[doc_id]["text"].split()
    joined = norm(" ".join(w)); q = norm(quote)
    pos = joined.find(q)
    if pos < 0:
        return None
    start = joined[:pos].count(" ")
    end = start + q.count(" ") + 1
    return (doc_id, " ".join(w[max(0, start - pad): end + pad]))


def build_context(r):
    gold = r["source_doc_ids"]
    sc = title_bm.get_scores(tok(r["question"]))
    distract = next(ids[j] for j in sorted(range(len(ids)), key=lambda j: -sc[j]) if ids[j] not in gold)
    cand = [c for d in gold + [distract] for c in chunks(d)]
    picked = []
    for e in r["evidence"]:  # force-include evidence chunks
        q = norm(e["quote"])
        j = next((j for j, c in enumerate(cand) if c[0] == e["doc_id"] and q in norm(c[1])), None)
        if j is None:
            win = quote_window(e["doc_id"], e["quote"])
            if win is None:
                return None, distract
            cand.append(win); j = len(cand) - 1
        if j not in picked:
            picked.append(j)
    bm = BM25Okapi([tok(c[1]) for c in cand])
    s = bm.get_scores(tok(r["question"]))
    order = sorted(range(len(cand)), key=lambda j: -s[j])
    if r["question_type"] == "multi_hop":
        for d in gold:
            if not any(cand[j][0] == d for j in picked):
                picked.append(next(j for j in order if cand[j][0] == d))
    words = sum(len(cand[j][1].split()) for j in picked)
    for j in order:
        if words >= CTX_WORDS:
            break
        if j not in picked:
            picked.append(j); words += len(cand[j][1].split())
    picked.sort(key=lambda j: (cand[j][0], j))
    m = lambda d: corpus[d]
    return [{"doc_id": cand[j][0], "title": m(cand[j][0])["title"], "ref_no": m(cand[j][0]).get("ref_no"),
             "date": m(cand[j][0]).get("date"), "text": cand[j][1]} for j in picked], distract


def target(r):
    if r["question_type"] == "unanswerable":
        why = (r.get("unanswerable_reason") or "").strip() or re.split(r"(?<=[.!?])\s", r["answer"], 1)[0]
        return f"ANSWER: INSUFFICIENT EVIDENCE: {why}\nEVIDENCE: none"
    # prefer quotes without inner double quotes (they confuse the "..." evidence format), but never alter one
    qs = [e["quote"] for e in r["evidence"] if '"' not in e["quote"]][:3] or [r["evidence"][0]["quote"]]
    return "ANSWER: " + r["answer"].strip() + "\nEVIDENCE:\n" + "\n".join(f'- "{q.strip()}"' for q in qs)


def to_example(r, ctx):
    c = "\n\n".join(f"[{k+1}] {x['title']} ({x.get('ref_no') or x['doc_id']}, {x.get('date') or 'n.d.'})\n{x['text']}"
                    for k, x in enumerate(ctx))
    q = r["question"] + ("\n" + LONG if r["question_type"] == "descriptive" else "")
    return {"id": r["id"], "question_type": r["question_type"], "messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"SOURCE PASSAGES:\n{c}\n\nQUESTION: {q}"},
        {"role": "assistant", "content": target(r)}]}


os.makedirs("data/sft", exist_ok=True)
for split in ["train", "val"]:
    rows = [json.loads(l) for l in open(f"data/benchmark/splits/{split}.jsonl")]
    out, skipped = [], 0
    for r in rows:
        ctx, _ = build_context(r)
        if ctx is None:
            skipped += 1; continue
        out.append(to_example(r, ctx))
    rng.shuffle(out)
    with open(f"data/sft/{split}.jsonl", "w") as f:
        for ex in out:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    words = [len(ex["messages"][1]["content"].split()) for ex in out]
    print(f"{split}: {len(out)} examples, skipped {skipped}, prompt words median {sorted(words)[len(words)//2]} max {max(words)}",
          dict(collections.Counter(ex["question_type"] for ex in out)))
