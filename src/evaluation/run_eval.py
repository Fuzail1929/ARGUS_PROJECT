"""Zero-shot grounded-QA evaluation of candidate small models (MLX, Apple silicon).

Usage: python src/evaluation/run_eval.py MODEL_ID [--limit N]
Writes results/outputs/<model>.jsonl (resumable).
"""
import argparse, json, os, time, re
import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

SYSTEM = (
    "You are a financial-regulation assistant for Indian RBI and SEBI rules. "
    "Answer ONLY from the numbered source passages provided. Never use outside knowledge. "
    "If the passages do not contain the answer, start your answer with exactly 'INSUFFICIENT EVIDENCE:' "
    "followed by one sentence on what is missing. For yes/no questions, begin the answer with 'Yes' or 'No'. "
    "Quote numbers, limits and dates exactly as written in the passages.\n\n"
    "Reply in exactly this format:\n"
    "ANSWER: <your answer>\n"
    "EVIDENCE:\n"
    "- \"<verbatim sentence copied from a passage>\"\n"
    "(one to three evidence lines; copy text character-for-character; write 'EVIDENCE: none' if insufficient)"
)
LONG = "Write a structured explanatory answer of 150-300 words."


def build(r):
    ctx = "\n\n".join(
        f"[{k+1}] {c['title']} ({c.get('ref_no') or c['doc_id']}, {c.get('date') or 'n.d.'})\n{c['text']}"
        for k, c in enumerate(r["context"]))
    q = r["question"] + ("\n" + LONG if r["question_type"] == "descriptive" else "")
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"SOURCE PASSAGES:\n{ctx}\n\nQUESTION: {q}"}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("--limit", type=int)
    ap.add_argument("--data", default="data/benchmark/splits/eval_rag.jsonl")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.data)][: a.limit]
    os.makedirs("results/outputs", exist_ok=True)
    out = f"results/outputs/{a.model.split('/')[-1]}.jsonl"
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    t0 = time.time(); model, tok = load(a.model); print(f"loaded in {time.time()-t0:.0f}s", flush=True)
    sampler = make_sampler(temp=0.0)
    for i, r in enumerate(rows):
        if r["id"] in done: continue
        msgs = build(r)
        try:
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except Exception:  # templates without a system role
            msgs = [{"role": "user", "content": msgs[0]["content"] + "\n\n" + msgs[1]["content"]}]
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        n_in = len(tok.encode(prompt))
        t = time.time()
        txt = generate(model, tok, prompt=prompt, sampler=sampler,
                       max_tokens=650 if r["question_type"] == "descriptive" else 320)
        dt = time.time() - t
        txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
        with open(out, "a") as f:
            f.write(json.dumps({"id": r["id"], "output": txt, "secs": round(dt, 2), "in_tokens": n_in,
                                "peak_gb": round(mx.get_peak_memory() / 1e9, 2)}) + "\n")
        print(f"{i+1}/{len(rows)} {r['question_type']:<18} {dt:5.1f}s in={n_in}", flush=True)


if __name__ == "__main__":
    main()
