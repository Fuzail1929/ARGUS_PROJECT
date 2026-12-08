# ARGUS: Fine-Tuning Small Language Models for Reliable RBI/SEBI Regulatory Question Answering

**Dual Degree Project** · Wadhwani School of Data Science and AI, IIT Madras
**Student:** Mohd Fuzail (CH22B080) · **Guide:** Prof. Nandan Sudarsanam · **Status:** midterm (December 2026)

📄 [Midterm report (PDF)](docs/midterm/ARGUS_Midterm_Report.pdf) · 📊 [Midterm slides (PDF)](docs/midterm/ARGUS_Midterm_Slides.pdf) · 📚 [Benchmark](rbi_sebi_qa_benchmark/)

## Summary

A 4-billion-parameter open model (Qwen3.5-4B), fine-tuned with LoRA on a new benchmark of Indian financial regulation, answers questions about RBI and SEBI rules more reliably than the same model without fine-tuning. It answers only from the supplied passages, quotes its evidence word for word, and says `INSUFFICIENT EVIDENCE` when the source does not contain the answer.

| Metric (105 held-out questions) | Base Qwen3.5-4B | Fine-tuned |
|---|---:|---:|
| Composite reliability score (90% CI) | 80.5 (76.7–84.6) | **94.8** (92.3–97.2) |
| Declines unanswerable questions | 53% | **100%** |
| Evidence quotes verbatim | 90% | **96%** |
| Numeric recall | 52% | **87%** |
| Answer F1 | 0.34 | **0.57** |

The gain is significant: paired bootstrap +14.3 points (90% CI 10.2–18.6); McNemar exact test on unanswerable questions p = 0.016.

## Problem

Compliance teams in banks and market intermediaries need answers that are traceable to the exact regulation; a fluent but unsupported answer is worse than none. General-purpose language models, even when given the right documents, still:

- invent an answer when the document is silent;
- misquote or misattribute the source, often to an older version of the same circular;
- get thresholds, amounts and deadlines wrong.

The project asks whether a **small, locally deployable** model can be fine-tuned to avoid these failures, and whether it can match or beat larger general-purpose models on them.

**Task.** Given a question *q* and retrieved passages *P* (including one related but wrong *distractor* document), return an answer with 1–3 evidence quotes copied verbatim from *P*, or `INSUFFICIENT EVIDENCE` with a reason when *P* does not contain the answer.

## Approach

1. **Corpus.** About 9,300 RBI and SEBI circulars, master directions and regulations (2006–2026), scraped from the regulators' websites.
2. **Benchmark.** 2,000 question–answer pairs across seven types: factual, numeric threshold, temporal, yes/no compliance, descriptive, multi-hop, and 292 *unanswerable* trap questions. Every evidence quote is verified word for word against its source. Train/validation/test splits (1,600/200/200) share **no source document**, so the model is never tested on a document it has seen.
3. **Grounded training data.** Each question is paired with BM25-retrieved chunks of its source document (evidence chunks always included) plus chunks of one distractor document. Unanswerable questions train the model to decline rather than guess.
4. **Fine-tuning.** LoRA (rank 16, 21.2 M trainable parameters, about 0.5% of the model) on Qwen3.5-4B, with the loss computed on answer tokens only, on a free Kaggle T4 GPU.
5. **Evaluation.** A reliability scorer measures abstention, wrong refusals, whether quotes are really in the passages, numeric recall and invented numbers, yes/no accuracy and answer F1, combined into a composite score with bootstrap confidence intervals. The base model receives the identical prompt and passages.

## Key findings so far

- **Abstention is where fine-tuning helps most.** The base model answered 7 of 15 unanswerable questions, typically with a bare "No"; the fine-tuned model declined all 15.
- **Numbers and answers improve together.** Numeric recall rose from 52% to 87% and answer F1 from 0.34 to 0.57, with gains on six of seven question types (descriptive answers are unchanged under token F1).
- **Most remaining refusals are retrieval misses.** In 4 of the fine-tuned model's 5 refusals of answerable questions, the gold evidence was not among the retrieved passages, so declining was the faithful response.
- **One epoch is enough.** Validation loss was 0.386 after epoch 1 and 0.383 after epoch 2.
- **Error analysis found a scoring bug** that flagged correct numbers such as "Rs.1,00,000" as invented; it is fixed in scorer v2, and both versions are reported.

## Next steps (Phase 2, Jan–May 2027)

- Compare against zero-shot baselines: other small open models, larger 8–30B open models and commercial APIs, all on the same prompt and passages.
- Fine-tune 2–3 more small models to show the gain comes from the data rather than one model.
- Ablations: LoRA rank, epochs, LoRA vs DoRA vs QLoRA, with vs without distractor, training-set size; three seeds each.
- Robustness (paraphrased questions, harder retrieval) and an LLM judge validated against human ratings.

See Chapter 6 of the [report](docs/midterm/ARGUS_Midterm_Report.pdf) for the bi-weekly plan and risks.

## Repository layout

| Path | Contents |
|---|---|
| [`rbi_sebi_qa_benchmark/`](rbi_sebi_qa_benchmark/) | The benchmark: 2,000 Q&A pairs, document-level train/val/test splits, and the 105-question evaluation set with retrieved passages and a distractor document. See its README. |
| [`scraper/regscrape.py`](scraper/regscrape.py) | Scraper that built the RBI/SEBI corpus. |
| [`benchmark_tools/qa_manual.py`](benchmark_tools/qa_manual.py) | Benchmark authoring workflow that validates every entry: verbatim evidence, Y/N lead, length, multi-hop sources, absent terms for unanswerable questions. |
| [`eval/make_split.py`](eval/make_split.py) | Document-level splits and the evaluation set. |
| [`eval/build_sft.py`](eval/build_sft.py) | Builds the fine-tuning data: BM25 context with forced evidence chunks and one distractor document. |
| [`eval/finetune_kaggle.ipynb`](eval/finetune_kaggle.ipynb) | Kaggle T4 notebook: LoRA fine-tuning (Unsloth), answer-only loss, base and fine-tuned evaluation. |
| [`eval/run_eval.py`](eval/run_eval.py), [`eval/run_all.sh`](eval/run_all.sh) | Local zero-shot evaluation (MLX, Apple silicon). |
| [`eval/score.py`](eval/score.py) | Reliability scorer (v2). [`score_v1.py`](eval/score_v1.py) is the earlier version, kept for comparison (report, Section 5.4). |
| [`eval/results/`](eval/results/) | Model outputs on the evaluation set and the training log; scores in [`eval/scores.json`](eval/scores.json). |
| [`docs/midterm/`](docs/midterm/) | Midterm report (PDF and LaTeX source), slides (PDF) and figures. |

## Reproducing the scores

```bash
pip install -r requirements.txt rank_bm25
python eval/score.py          # rescore saved outputs -> eval/scores.json
```

The scripts expect the benchmark under `data/qa/` (copy `rbi_sebi_qa_benchmark/` there) and the corpus at `data/corpus_full.jsonl.gz`. The corpus (about 54 MB) and the trained LoRA adapter (about 100 MB) are not stored in this repository; they are available on request.

## Notes and limitations

- Benchmark entries were accepted only after automatic checks and have not yet been human-reviewed; a human spot-check is planned for Phase 2.
- Results so far come from one training run, one base model and 105 test questions.
- Answers are correct as of each source document's date, not current law.
