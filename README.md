# ARGUS: Fine-Tuning Small Language Models for Reliable RBI/SEBI Regulatory Question Answering

Mohd Fuzail (CH22B080) · Dual Degree Project
· Guide: Prof. Nandan Sudarsanam , Wadhwani School of Data Science and AI, IIT Madras

**Midterm (December 2026):** [report](docs/midterm/ARGUS_Midterm_Report.pdf) · [slides](docs/midterm/ARGUS_Midterm_Slides.pdf)

## About

Answers about RBI and SEBI rules must come from the actual circular, with exact numbers and dates. If the circular is silent, the right answer is "it doesn't say".

General-purpose language models often fail at this. They make up answers, quote the wrong circular and get thresholds wrong.

**My question:** can a small open model be fine-tuned to answer only from the given passages, quote its evidence, and decline when the evidence isn't there?

## What I've done

1. **Built a benchmark.** 2,000 question–answer pairs from about 9,300 RBI and SEBI documents (2006–2026).
   - 7 question types, including 292 trap questions with no answer in the document
   - every evidence quote checked against the source
   - split by document, so no circular is in both training and testing
2. **Fine-tuned Qwen3.5-4B with LoRA** on a free Kaggle T4 GPU (21.2 M trainable parameters).
   - each question comes with retrieved passages plus one related but wrong document
   - output: an answer with quotes, or `INSUFFICIENT EVIDENCE`
3. **Measured reliability**, not just accuracy: declining traps, real quotes, correct numbers, answer quality.

## Results

105 held-out questions, same prompt and passages for both models:

| | Base Qwen3.5-4B | Fine-tuned |
|---|---:|---:|
| Composite reliability score (90% CI) | 80.5 (76.7–84.6) | **94.8** (92.3–97.2) |
| Declines trap questions | 8 of 15 | **15 of 15** |
| Quotes found word for word | 90% | **96%** |
| Key numbers recalled | 52% | **87%** |
| Answer F1 | 0.34 | **0.57** |

The gain of 14.3 points is significant (paired bootstrap 90% CI 10.2–18.6).

**What the errors showed:**

- The base model fails traps by answering a bare "No".
- Most fine-tuned refusals (4 of 5) happened because retrieval missed the evidence.
- A regex bug in my first scorer flagged numbers like "Rs.1,00,000" as invented. Fixed; both versions are kept.
- Validation loss is flat after epoch 1, so one epoch is enough.

## Next (Jan–May 2027)

- Compare with other small models, larger open models and commercial APIs
- Fine-tune 2–3 more small models
- Ablations (rank, epochs, LoRA/DoRA/QLoRA, distractor, data size), 3 seeds each
- Robustness tests and an LLM judge checked against human ratings

## Repository structure

```
data/benchmark/     benchmark and splits
src/scraping/       document scraper
src/benchmark/      authoring, validation, splits
src/training/       fine-tuning data builder
src/evaluation/     evaluation and scorer
notebooks/          Kaggle fine-tuning notebook
results/            model outputs, training log, scores
docs/midterm/       report, slides, figures
```

Rescore the saved outputs:

```bash
pip install -r requirements.txt rank_bm25
python src/evaluation/score.py
```

The corpus (~54 MB) and the LoRA adapter (~100 MB) are too large for the repo; available on request.

## Limitations

- Benchmark entries passed automatic checks but are not yet human-reviewed.
- One training run, one base model, 105 test questions so far.
- Answers reflect each document as published, not current law.
