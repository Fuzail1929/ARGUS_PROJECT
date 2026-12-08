# ARGUS: Fine-Tuning Small Language Models for Reliable RBI/SEBI Regulatory Question Answering

Mohd Fuzail (CH22B080) · Dual Degree Project, Wadhwani School of Data Science and AI, IIT Madras
Guide: Prof. Nandan Sudarsanam

**Midterm (December 2026):** [report](docs/midterm/ARGUS_Midterm_Report.pdf) · [slides](docs/midterm/ARGUS_Midterm_Slides.pdf)

## What this project is about

When a compliance officer asks a question about an RBI or SEBI rule, the answer has to come from the actual circular, with the exact wording, numbers and dates. If the circular doesn't say, the right answer is "it doesn't say". General-purpose language models are bad at this. Even with the right document in front of them, they make up answers, quote the wrong (often older) circular, and get thresholds wrong.

My question is whether a small open model, one that could run inside a bank, can be fine-tuned to behave properly: answer only from the given passages, quote its evidence word for word, and decline when the evidence isn't there.

## What I've done so far

**1. Built a benchmark.** I scraped about 9,300 RBI and SEBI documents (2006–2026) and built 2,000 question–answer pairs from them, covering seven question types. 292 of them are trap questions whose answer is not in the document. Every evidence quote is checked against the source text. I split the data by document, so no circular appears in both training and testing.

**2. Fine-tuned Qwen3.5-4B with LoRA.** Each training question comes with retrieved passages from its source plus one related but wrong document, to teach the model to pick the right source. The model learns a fixed format: an answer followed by quotes, or `INSUFFICIENT EVIDENCE`. Training ran on a free Kaggle T4 GPU and updates only 21.2 M parameters (about 0.5% of the model).

**3. Measured reliability, not just accuracy.** My scorer checks whether the model declines the trap questions, whether its quotes really appear in the passages, whether it gets the key numbers right or invents any, and how close its answers are to the reference.

## Results

On 105 held-out questions, with the same prompt and passages for both models:

| | Base Qwen3.5-4B | Fine-tuned |
|---|---:|---:|
| Composite reliability score (90% CI) | 80.5 (76.7–84.6) | **94.8** (92.3–97.2) |
| Declines trap questions | 8 of 15 | **15 of 15** |
| Quotes found word for word in the passages | 90% | **96%** |
| Key numbers recalled | 52% | **87%** |
| Answer F1 | 0.34 | **0.57** |

The gain of 14.3 points is well outside the noise (paired bootstrap 90% CI 10.2–18.6).

Things I learned from looking at the errors:

- The base model mostly fails on trap questions by answering a bare "No" to questions that aren't yes/no questions.
- When the fine-tuned model refused a question that did have an answer, it was usually because the retrieval step never gave it the evidence (4 of 5 cases). So the next bottleneck is retrieval, not the model.
- My first scorer counted numbers like "Rs.1,00,000" as invented, because of a regex bug. I fixed it; both versions are in the repo and the report.
- Validation loss was flat after the first epoch, so one epoch is enough.

## What's next (Jan–May 2027)

- Compare against other small models, larger open models and commercial APIs on the same questions.
- Fine-tune two or three more small models to check that the gain comes from the data.
- Ablations: LoRA rank, epochs, LoRA vs DoRA vs QLoRA, training with and without the distractor, and training-set size, each with three seeds.
- Test robustness (rephrased questions, harder retrieval) and add an LLM judge checked against human ratings.

## Repository structure

```
data/benchmark/        the benchmark: benchmark_qa.jsonl, splits/ (train, val, test, eval_rag), README
src/scraping/          regscrape.py: collects the RBI and SEBI documents
src/benchmark/         qa_manual.py + validation.py: authoring and checking entries; make_split.py: splits
src/training/          build_sft.py: builds the fine-tuning data (retrieved passages + distractor)
src/evaluation/        run_eval.py: zero-shot evaluation; score.py: reliability scorer (score_v1.py: old version)
notebooks/             finetune_kaggle.ipynb: LoRA fine-tuning and evaluation on Kaggle
results/               outputs/: model answers and training log; scores.json, scores_v1.json
docs/midterm/          report (PDF + LaTeX source), slides, figures
```

To rescore the saved outputs:

```bash
pip install -r requirements.txt rank_bm25
python src/evaluation/score.py
```

The document corpus (about 54 MB) and the trained LoRA adapter (about 100 MB) are too large for the repo; I can share them on request. Scripts that need the corpus expect it at `data/corpus_full.jsonl.gz`.

## Limitations

- The benchmark entries passed automatic checks but have not been reviewed by a person yet; I plan a manual spot-check in Phase 2.
- The results so far come from one training run, one base model and 105 test questions.
- Answers reflect each document as published, not the current law.
