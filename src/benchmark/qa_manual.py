#!/usr/bin/env python3
"""
qa_manual.py - authoring workflow for the benchmark. Works through a plan of jobs
(document + question types), checks each entry with validation.py, stores accepted
entries in data/benchmark/_raw/<job_id>.json and rebuilds benchmark_qa.jsonl.

  python src/benchmark/qa_manual.py next  --n 25      # show the next pending jobs with passages
  python src/benchmark/qa_manual.py add   batch.json  # validate + store entries, rebuild dataset
  python src/benchmark/qa_manual.py status            # progress

batch.json: [{"job_id": "...", "question": "...", "answer": "...", "question_type": "...",
              "difficulty": "...", "topic": "...", "evidence": [{"doc_id": "...", "quote": "..."}],
              "unanswerable_reason": "", "absent_terms": []}]
For unanswerable items, absent_terms lists 1-3 key terms of the question that must NOT
occur anywhere in the source document (checked), proving the document doesn't answer it.
"""
from __future__ import annotations

import gzip
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import validation as q

OUT = Path("data/benchmark")
RAW = OUT / "_raw"
PLAN = OUT / "_plan.json"
_corpus = None

SHALL = re.compile(r"\b(shall|must|may not|shall not|required|permitted|prohibited|eligible)\b", re.I)
DATEISH = re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|"
                     r"November|December)\s+\d{1,2},?\s+\d{4}|\d{1,2}(st|nd|rd|th)?\s+(January|February|"
                     r"March|April|May|June|July|August|September|October|November|December),?\s+\d{4}", re.I)


def corpus():
    global _corpus
    if _corpus is None:
        _corpus = {}
        with gzip.open("data/corpus_full.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                _corpus[d["doc_id"]] = d
    return _corpus


FOOTNOTE = re.compile(r"\b(Substituted|Inserted|Omitted|omitted|substituted|inserted) (for|by|vide)\b|w\.e\.f\.")
TOC = re.compile(r"^\s*(\d+(\.\d+)*|[A-Z]|Chapter [IVX]+)\s*$", re.M)


def prose_ratio(w):
    """Share of the passage in prose lines (60+ chars): tables, TOCs and lists score low."""
    lines = [l for l in w.splitlines() if l.strip()]
    return sum(len(l) for l in lines if len(l) >= 60) / max(1, sum(len(l) for l in lines))


def best_window(text, size, scorer, rng, skip=0):
    """Pick the passage of ~size chars with the highest score (line-aligned), favouring
    running prose over tables, tables of contents and amendment footnotes."""
    if len(text) <= size + skip:
        return text[skip:] if len(text) > size else text
    step = max(400, size // 3)
    cands = []
    for s in range(skip, max(skip + 1, len(text) - size), step):
        w = text[s:s + size]
        pen = len(FOOTNOTE.findall(w)) + len(TOC.findall(w)) / 3
        cands.append(((scorer(w) + 1) * prose_ratio(w) ** 2 / (1 + pen), s))
    cands.sort(reverse=True)
    s = rng.choice(cands[:3])[1]
    nl = text.find("\n", s)
    s = nl + 1 if 0 <= nl < s + 300 else s
    e = text.rfind("\n", s, s + size)
    return text[s:e if e > s else s + size]


def passage(job, rng):
    C = corpus()
    t = job["types"][0]
    if job["kind"] == "pair":
        a, b = (C[i] for i in job["docs"])
        pos = job.get("pos") or 0
        s = max(0, pos - 900)
        pa = a["text"][s:s + 1900]
        pb = best_window(b["text"], 1700, lambda w: len(SHALL.findall(w)), rng, skip=min(600, len(b["text"]) // 4))
        return [(a, pa), (b, pb)]
    d = C[job["docs"][0]]
    text = d["text"]
    skip = 800 if len(text) > 6000 else 0
    if t == "numeric_threshold":
        w = best_window(text, 1800, lambda x: len(q.NUMERIC.findall(x)), rng, skip)
    elif t == "temporal":
        w = best_window(text, 1800, lambda x: 2 * len(q.TEMPORAL.findall(x)) + len(DATEISH.findall(x)), rng, skip)
    elif t == "descriptive":
        w = best_window(text, 3200, lambda x: len(SHALL.findall(x)), rng, skip)
    elif t == "unanswerable":
        w = best_window(text, 1600, lambda x: len(SHALL.findall(x)), rng, skip)
    else:
        w = best_window(text, 1700, lambda x: len(SHALL.findall(x)) + len(q.NUMERIC.findall(x)), rng, skip)
    return [(d, w)]


def load_plan():
    return json.loads(PLAN.read_text())


def pending(plan):
    done = {p.stem for p in RAW.glob("job*.json")}
    return [j for j in plan["jobs"] if j["job_id"] not in done]


def cmd_next(n):
    plan = load_plan()
    todo = pending(plan)[:n]
    for job in todo:
        rng = random.Random(job["job_id"])
        print(f"=== {job['job_id']} | {job['types'][0]}")
        for d, w in passage(job, rng):
            w = re.sub(r"\n{2,}", "\n", w).strip()
            print(f"[{d['doc_id']}] {d['regulator']} {d['doc_type']} | {d['date']} | ref {d.get('ref_no') or '-'}")
            print(f"TITLE: {d['title']}")
            print(w)
            print("---")
    print(f"({len(pending(plan))} jobs pending)")


def cmd_add(path):
    plan = load_plan()
    jobs = {j["job_id"]: j for j in plan["jobs"]}
    C = corpus()
    items = json.loads(Path(path).read_text())
    ok, bad = 0, []
    for it in items:
        job = jobs.get(it.get("job_id"))
        if not job:
            bad.append((it.get("job_id"), "unknown job"))
            continue
        it.setdefault("unanswerable_reason", "")
        it.setdefault("evidence", [])
        shown = {i: C[i]["text"] for i in job["docs"]}
        why = q.validate(it, job, C, shown)
        if not why and it["question_type"] == "unanswerable":
            terms = it.get("absent_terms") or []
            full = q.norm(" ".join(shown.values())).lower()
            if not terms:
                why = "unanswerable needs absent_terms"
            elif any(q.norm(tm).lower() in full for tm in terms):
                why = "absent_terms found in document: " + ", ".join(tm for tm in terms if q.norm(tm).lower() in full)
        if why:
            bad.append((it["job_id"], why))
            continue
        rec_item = {k: it[k] for k in ["question", "answer", "question_type", "difficulty", "topic",
                                         "evidence", "unanswerable_reason"]}
        (RAW / f"{job['job_id']}.json").write_text(json.dumps(
            {"job": job, "kept": [rec_item], "rejected": [], "usage": {}, "source": "manual"},
            ensure_ascii=False))
        ok += 1
    print(f"accepted {ok}/{len(items)}")
    for j, why in bad:
        print(f"  REJECTED {j}: {why}")
    report = q.assemble(RAW, C, OUT / "benchmark_qa.jsonl", plan["quota"])
    print(f"dataset now {report['entries']} entries -> {OUT / 'benchmark_qa.jsonl'}  {report['by_type']}")


def cmd_status():
    plan = load_plan()
    done = len(plan["jobs"]) - len(pending(plan))
    print(f"{done}/{len(plan['jobs'])} jobs done")


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "next":
        cmd_next(int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 25)
    elif cmd == "add":
        cmd_add(sys.argv[2])
    else:
        cmd_status()
