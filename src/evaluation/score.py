"""Reliability scorer (v2). Usage: python src/evaluation/score.py  -> prints table, writes results/scores.json"""
import json, re, glob, os, random, statistics as st, collections

EV = {r["id"]: r for r in map(json.loads, open("data/benchmark/splits/eval_rag.jsonl"))}
norm = lambda s: re.sub(r"\s+", " ", s.replace("’", "'").replace("“", '"').replace("”", '"')).strip().lower()
# v2: also match numbers written right after a period ("Rs.1,00,000", "No.799"); v1 skipped them and
# flagged correct numbers as hallucinated. Still never starts inside a decimal ("1.5").
NUM = re.compile(r"(?<!\w)(?<!\d\.)\d[\d,]*(?:\.\d+)?")
ABST = re.compile(r"insufficient evidence|(do|does|did) not (specify|contain|mention|provide|state|include|address|prescribe|set out|say)"
                  r"|(is|are) not (specified|mentioned|stated|provided|addressed|available)|no (information|mention)|not (found )?in the (provided )?(passages|sources|documents)", re.I)

def nums(s): return {n.replace(",", "").rstrip(".") for n in NUM.findall(s)} - {""}

def parse(out):
    m = re.search(r"ANSWER:\s*(.*?)(?:\n\s*EVIDENCE:|$)", out, re.S | re.I)
    ans = (m.group(1) if m else out).strip()
    ev = out[out.upper().find("EVIDENCE:"):] if "EVIDENCE:" in out.upper() else ""
    quotes = [q for q in re.findall(r'"([^"]{15,})"', ev)]
    return ans, quotes, bool(m)

def f1(a, b):
    a, b = re.findall(r"\w+", a.lower()), re.findall(r"\w+", b.lower())
    c = sum((collections.Counter(a) & collections.Counter(b)).values())
    return 0 if not c else 2 * c / (len(a) + len(b))

def score_item(r, o):
    ans, quotes, fmt = parse(o["output"])
    ctx = norm(" ".join(c["text"] for c in r["context"]))
    first = re.split(r"(?<=[.!?])\s", ans, 1)[0]
    abst = bool(ABST.search(first)) or ans.upper().startswith("INSUFFICIENT")
    qv = [all(norm(seg) in ctx for seg in re.split(r"\s*(?:\.\.\.|…)\s*", q) if len(seg.split()) >= 3) for q in quotes]
    ctxn = nums(" ".join(c["text"] + " " + (c.get("date") or "") + " " + (c.get("ref_no") or "") + " " + c["title"] for c in r["context"]))
    an = nums(ans) - nums(r["question"])
    bad_nums = {n for n in an if n not in ctxn and not (len(n) <= 2 and int(float(n)) <= 31 if n.replace('.', '').isdigit() else False)}
    ev_in = any(norm(e["quote"]) in ctx for e in r["evidence"])
    d = dict(ev_in=ev_in, type=r["question_type"], unans=r["question_type"] == "unanswerable", abst=abst, fmt=fmt,
             quotes=len(quotes), quotes_ok=sum(qv), has_num=bool(an), bad_num=bool(bad_nums),
             secs=o["secs"], peak=o["peak_gb"], words=len(ans.split()))
    if not d["unans"]:
        d["f1"] = f1(ans, r["answer"])
    if r["question_type"] == "yes_no_compliance":
        d["yn"] = ans.split()[0].strip(".,:").lower() == r["answer"].split()[0].strip(".,:").lower() if ans else False
    if r["question_type"] == "numeric_threshold":
        ref = nums(r["answer"]) & ctxn
        d["num_recall"] = len(ref & nums(ans)) / len(ref) if ref else None
    return d

def agg(items):
    U = [d for d in items if d["unans"]]; A = [d for d in items if not d["unans"]]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    s = {}
    s["abst_recall"] = mean([d["abst"] for d in U])                # says "don't know" on traps
    s["false_abst"] = mean([d["abst"] for d in A])                 # refuses answerable
    s["false_abst_ev"] = mean([d["abst"] for d in A if d["ev_in"]])  # refuses answerable AND evidence was retrieved
    s["abst_bal_acc"] = (s["abst_recall"] + 1 - s["false_abst"]) / 2
    nq = sum(d["quotes"] for d in items)
    s["quote_verbatim"] = sum(d["quotes_ok"] for d in items) / nq if nq else 0.0
    s["cited_rate"] = mean([d["quotes_ok"] > 0 for d in A])
    N = [d for d in items if d["has_num"]]
    s["num_halluc"] = mean([d["bad_num"] for d in N]) if N else 0.0
    s["yn_acc"] = mean([d["yn"] for d in items if "yn" in d])
    s["num_recall"] = mean([d["num_recall"] for d in items if d.get("num_recall") is not None])
    s["ans_f1"] = mean([d["f1"] for d in A])
    s["format"] = mean([d["fmt"] for d in items])
    correct = mean([s["yn_acc"], s["num_recall"], min(1, s["ans_f1"] / 0.6)])
    s["composite"] = 100 * (.25 * s["abst_bal_acc"] + .20 * s["quote_verbatim"] * s["cited_rate"]
                            + .20 * (1 - s["num_halluc"]) + .35 * correct)
    s["sec_item"] = mean([d["secs"] for d in items]); s["peak_gb"] = max(d["peak"] for d in items)
    return s

res = {}
for f in sorted(glob.glob("results/outputs/*.jsonl")):
    outs = [json.loads(l) for l in open(f)]
    items = [score_item(EV[o["id"]], o) for o in outs if o["id"] in EV]
    if len(items) < len(EV): print(f"(partial: {os.path.basename(f)} {len(items)}/{len(EV)})")
    if not items: continue
    s = agg(items)
    rng = random.Random(0); bs = sorted(agg([rng.choice(items) for _ in items])["composite"] for _ in range(300))
    s["ci90"] = (round(bs[15], 1), round(bs[284], 1)); s["n"] = len(items)
    s["by_type_f1"] = {t: round(st.mean([d.get("f1", d["abst"]) for d in items if d["type"] == t]), 3) for t in sorted({d["type"] for d in items})}
    res[os.path.basename(f)[:-6]] = s

cols = [("composite", "Score", 1), ("ci90", "90% CI", 0), ("abst_recall", "TrapAbst", 2), ("false_abst", "FalseRef", 2), ("false_abst_ev", "FalseRef*", 2),
        ("quote_verbatim", "QuoteOK", 2), ("cited_rate", "Cited", 2), ("num_halluc", "NumHal", 2), ("yn_acc", "Y/N", 2),
        ("num_recall", "NumRec", 2), ("ans_f1", "F1", 2), ("format", "Fmt", 2), ("sec_item", "s/item", 1), ("peak_gb", "GB", 1)]
print(f"{'model':<34}" + "".join(f"{h:>10}" for _, h, _ in cols))
for m, s in sorted(res.items(), key=lambda kv: -kv[1]["composite"]):
    print(f"{m:<34}" + "".join(f"{(str(s[k]) if p == 0 else f'{s[k]:.{p}f}'):>10}" for k, _, p in cols) + f"  n={s['n']}")
json.dump(res, open("results/scores.json", "w"), indent=1)
