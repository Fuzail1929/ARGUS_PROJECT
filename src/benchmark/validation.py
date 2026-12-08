"""Checks every benchmark entry must pass, and the writer for benchmark_qa.jsonl.
Used by qa_manual.py."""
import json
import re
from collections import Counter

NUMERIC = re.compile(r"\d+(\.\d+)?\s*(%|per\s*cent|percent|crore|lakh|days|months|years)|(Rs\.?|₹|INR)\s*\d", re.I)
TEMPORAL = re.compile(r"with effect from|w\.e\.f\.|shall come into force|effective from|within \d+|"
                      r"not later than|on or before|timeline|deadline|extended (up ?to|till)", re.I)


def norm(s: str) -> str:
    """Normalise text for verbatim-quote checks: quote marks, dashes, whitespace."""
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-").replace(" ", " ")
    s = re.sub(r"-\s*\n\s*", "-", s)
    return re.sub(r"\s+", " ", s).strip()


def validate(item, job, corpus, shown):
    """Return the reason an entry is rejected, or None if it is valid."""
    qt = item["question_type"]
    if qt not in job["types"]:
        return f"wrong type {qt}"
    q, a = item["question"].strip(), item["answer"].strip()
    if len(q) < 25 or len(a) < 2:
        return "too short"
    if re.search(r"\b(this|the above|the said|the present) (circular|document|notification|direction|regulation)s?\b", q, re.I) \
            and not re.search(r"(RBI|SEBI|Reserve Bank|Securities and Exchange Board)", q):
        return "question not self-contained"
    ev = item["evidence"]
    if qt == "unanswerable":
        if ev:
            return "unanswerable with evidence"
        if not item["unanswerable_reason"].strip():
            return "unanswerable without reason"
        return None
    if not ev:
        return "no evidence"
    shown_norm = {did: norm(t) for did, t in shown.items()}
    for e in ev:
        if e["doc_id"] not in shown_norm:
            return f"evidence from unknown doc {e['doc_id']}"
        qn = norm(e["quote"])
        if len(qn) < 15:
            return "evidence too short"
        segs = [s.strip() for s in re.split(r"\.\.\.|…", qn) if len(s.strip()) >= 10]
        if not segs or not all(s in shown_norm[e["doc_id"]] for s in segs):
            return "evidence not verbatim"
    if qt == "yes_no_compliance" and not re.match(r"^(yes|no)\b", a, re.I):
        return "yes/no answer does not start with Yes/No"
    if qt == "descriptive" and len(a.split()) < 120:
        return "descriptive answer too short"
    if qt == "multi_hop" and len({e["doc_id"] for e in ev}) < 2:
        return "multi_hop evidence from one document"
    return None


def assemble(raw_dir, corpus, out_path, plan):
    """Merge accepted batches into benchmark_qa.jsonl (deduplicated, numbered per regulator)."""
    recs = [json.loads(p.read_text()) for p in sorted(raw_dir.glob("job*.json"))]
    seen, rows, rej = set(), [], Counter()
    for rec in recs:
        for r in rec["rejected"]:
            rej[r.get("reason") or r.get("error")] += 1
        for it in rec["kept"]:
            key = re.sub(r"\W+", " ", it["question"].lower()).strip()
            if key in seen:
                rej["duplicate question"] += 1
                continue
            seen.add(key)
            docs = [corpus[i] for i in rec["job"]["docs"]]
            if it["question_type"] != "multi_hop":
                docs = docs[:1]
            rows.append((docs, it))
    rows.sort(key=lambda x: (x[0][0]["regulator"], x[1]["question_type"], x[0][0]["date"]))
    n = Counter()
    with open(out_path, "w", encoding="utf-8") as f:
        for docs, it in rows:
            reg = docs[0]["regulator"]
            n[reg] += 1
            f.write(json.dumps({
                "id": f"{reg}-QA-{n[reg]:04d}",
                "question": it["question"].strip(),
                "answer": it["answer"].strip(),
                "question_type": it["question_type"],
                "regulator": reg if len({d["regulator"] for d in docs}) == 1 else "RBI+SEBI",
                "difficulty": it["difficulty"],
                "topic": it["topic"],
                "source_doc_ids": [d["doc_id"] for d in docs],
                "source_titles": [d["title"] for d in docs],
                "source_doc_types": [d["doc_type"] for d in docs],
                "source_refs": [d.get("ref_no") for d in docs],
                "source_dates": [d["date"] for d in docs],
                "source_urls": [d["url"] for d in docs],
                "evidence": it["evidence"],
                "unanswerable_reason": it["unanswerable_reason"] or None,
            }, ensure_ascii=False) + "\n")
    return {
        "entries": len(rows),
        "by_type": dict(Counter(it["question_type"] for _, it in rows)),
        "target_by_type": plan,
        "by_regulator": dict(Counter(docs[0]["regulator"] for docs, _ in rows)),
        "by_difficulty": dict(Counter(it["difficulty"] for _, it in rows)),
        "by_source_type": dict(Counter(docs[0]["doc_type"] for docs, _ in rows)),
        "batches": len(recs),
        "rejections": dict(rej),
    }
