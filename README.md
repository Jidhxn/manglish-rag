# Manglish-Proof RAG

**Search Malayalam documents with questions typed in English letters ("Manglish").**
Plain BGE-M3 finds the right passage in its top 10 for 83% of questions typed in Malayalam script, but only 14% of questions typed as real Manglish. A query fix before retrieval brings real Manglish back to between 0.79 and 0.90 for the best fixes. This repo has the measurements, a retrieval API, and a demo.

**Try it:** [Live demo](https://huggingface.co/spaces/Jidhxn/manglish-rag-demo) · [Service assets (dataset)](https://huggingface.co/datasets/Jidhxn/manglish-rag-assets) · [Real Manglish queries (dataset)](https://huggingface.co/datasets/Jidhxn/manglish-real-queries)

![Recall@10 by query type](docs/fig_recall10.png)

*Test Recall@10 with 95% bootstrap intervals (questions resampled). Questions in Malayalam script, in generated Manglish, and in real Manglish typed by 22 people.*

## The problem

Many people in Kerala type Malayalam in English letters, for example `keralathinte thalasthanam ethanu?`. Retrieval models are trained mostly on Malayalam script, so they miss these questions. This project measures that gap with queries typed by real people, tests five query fixes and fine-tuning, and reports what each fix costs in time and API calls.

**How to read the numbers.** *Recall@10* is the share of questions whose correct ("gold") passage appears in the top 10 results. The brackets are 95% bootstrap intervals, made by resampling questions 10,000 times. Real Manglish was typed by 2 to 4 people per question, and their scores are averaged per question before any statistics. *Holm-corrected* p-values allow for testing several comparisons at once. *Kappa* measures agreement beyond chance, from 0 to 1.

## What we found

All numbers are Recall@10 on the test split: 188 questions, of which the 165 answerable ones are scored (the other 23 are unanswerable and are used to check hallucination).

- **The gap is large and real.** BGE-M3 scores 0.830 on Malayalam script and 0.141 on real Manglish, a drop of 0.689 (interval 0.621 to 0.755, Holm-corrected p = 0.0002).
- **A query fix recovers most of it.** Adding a Gemini rewrite lifts BGE-M3 on real Manglish from 0.141 to 0.824 (+0.683, interval 0.614 to 0.752, Holm-corrected p = 0.0002).
- **Gemini can match Malayalam script.** With hybrid search and a reranker, the Gemini rewrite reaches 0.895 on real Manglish. The same system on Malayalam script scores 0.891, and the difference (+0.005, interval -0.012 to 0.026) is indistinguishable from zero.
- **The best free fix is 11 points behind Gemini.** Hybrid search, a reranker and a local transliteration model reach 0.785 with no API call (Gemini minus free fix: 0.111, interval 0.068 to 0.156).
- **A small open rewriter does not beat the transliteration model.** With the reranker, Gemma 4 E2B rewriting scores 0.026 below `duk` on real Manglish (interval -0.073 to 0.021, within noise) and takes 2.7 s per query instead of 0.4 s.
- **Generated Manglish is not a safe stand-in for real Manglish.** With the lexicon and transliteration fixes, generated queries score 5 to 11 points higher than real ones. For `duk` with the reranker the gap is +0.052 (interval 0.015 to 0.091). With Gemini rewriting the two are close (0.794 and 0.824).
- **Fine-tuning helps less than a query fix.** Fine-tuning BGE-M3 on mixed-script queries (`bge_mix`) lifts real Manglish from 0.141 to 0.465 (+0.324, interval 0.258 to 0.391) and does not hurt Malayalam script (difference -0.006, interval -0.042 to 0.036). That equals the lexicon fix (0.465) and is far below the `duk`, `expand` and rewrite fixes (0.65 to 0.82) on the same model, so the shipped model is plain BGE-M3. Merging a Malayalam-only and a Manglish-only adapter was worse than training on both together (-0.065, interval -0.108 to -0.026, Holm-corrected p = 0.0054).

The comparisons in the first, second and last bullets were fixed before looking at the test results and use Holm-corrected p-values. The comparisons in the third to sixth bullets are exploratory (uncorrected p-values), so read them as indications.

## Results

Test Recall@10 [95% interval]. Cost is a sum of parts, each timed on a T4 GPU (30 real-Manglish dev queries; the reranker on 10 and a live Gemini call on 5), not a timed deployed service. The API column counts live calls per query (the experiments batched 10 queries per Gemini call).

| Configuration | Malayalam script | Generated Manglish | Real Manglish | ms / query | API calls / query |
|---|---|---|---|---|---|
| BGE-M3, no fix | 0.830 [0.770, 0.885] | 0.097 [0.055, 0.145] | 0.141 [0.094, 0.189] | 41.3 | 0 |
| + lexicon (`lex`) | 0.830 [0.770, 0.885] | 0.576 [0.497, 0.655] | 0.465 [0.398, 0.530] | 41.4 | 0 |
| + transliteration model (`duk`) | 0.830 [0.770, 0.885] | 0.739 [0.673, 0.806] | 0.662 [0.597, 0.726] | 98.5 | 0 |
| + lexicon and model (`expand`) | 0.830 [0.770, 0.885] | 0.758 [0.691, 0.824] | 0.667 [0.603, 0.730] | 181.2 | 0 |
| + Gemma 4 E2B rewrite (`rw_small`) | 0.830 [0.770, 0.885] | 0.618 [0.545, 0.691] | 0.653 [0.591, 0.715] | 2456.5 | 0 |
| + Gemini rewrite (`rw_gemini`) | 0.830 [0.770, 0.885] | 0.794 [0.733, 0.855] | 0.824 [0.764, 0.879] | 3344.6 | 1 |
| Hybrid + reranker, no fix | 0.891 [0.842, 0.933] | 0.097 [0.055, 0.145] | 0.132 [0.085, 0.180] | 317.6 | 0 |
| Hybrid + reranker + `lex` | 0.891 [0.842, 0.933] | 0.648 [0.576, 0.721] | 0.567 [0.500, 0.632] | 317.6 | 0 |
| Hybrid + reranker + `duk` | 0.891 [0.842, 0.933] | 0.836 [0.776, 0.891] | 0.785 [0.726, 0.842] | 374.7 | 0 |
| Hybrid + reranker + `expand` | 0.891 [0.842, 0.939] | 0.848 [0.788, 0.903] | 0.783 [0.724, 0.838] | 459.2 | 0 |
| Hybrid + reranker + `rw_small` | 0.891 [0.842, 0.933] | 0.733 [0.667, 0.800] | 0.759 [0.703, 0.814] | 2732.7 | 0 |
| Hybrid + reranker + `rw_gemini` | 0.891 [0.842, 0.933] | 0.873 [0.818, 0.921] | 0.895 [0.848, 0.938] | 3620.8 | 1 |
| BGE-M3 fine-tuned on mixed script (`bge_mix`) | 0.824 [0.764, 0.879] | 0.394 [0.321, 0.467] | 0.465 [0.394, 0.538] | 41.3 | 0 |

The fixes act only on queries typed in Latin letters, so the Malayalam script column is the same for every fix of one retriever. The study tested 25 configurations. This table leaves out the word-level and character BM25 baselines, e5, hybrid search without a reranker, and the other three fine-tuned models. The `rw_small` cost of 2.4 s assumes a GPU; the Gemini rows include the network round trip.

What the fixes are:

- `lex`: a word table that maps each Manglish spelling to its most common Malayalam word. It is built from the Dakshina Malayalam word lists.
- `duk`: a small transliteration model (`vrclc/transliteration`) that runs on CPU.
- `expand`: the lexicon and the model together. They give up to three spellings of the query, and the rankings of the three are fused.
- `rw_small` and `rw_gemini`: a language model rewrites the question into Malayalam script (Gemma 4 E2B on a GPU, or the Gemini API).
- Hybrid: BGE-M3 and character BM25 (4-grams) combined by reciprocal rank fusion. The reranker (`BAAI/bge-reranker-v2-m3`) then reorders the top 20 passages.

### Answers (RAG)

RAG means search first, then write an answer from the passages found. A local Gemma 4 E4B model (4-bit) wrote an answer from the top 3 passages, and a Gemini judge scored it. These experiments did not use Gemini to write answers. e5 was the best baseline on real Manglish in the dev split, and hybrid + reranker + Gemini rewrite was the best fix there, so these two were chosen on dev. The real-Manglish rows use the first typist's version of each of the 165 answerable test questions. Hallucination is measured on the 23 unanswerable questions, so one wrong answer is 4%.

| Retriever | Correct | Wrongly refused to answer | Hallucinated on unanswerable (n = 23) |
|---|---|---|---|
| e5, Malayalam script | 58% | 18% | 4% |
| e5, real Manglish, no fix | 4% | 84% | 4% |
| Hybrid + reranker + Gemini rewrite, real Manglish | 58% | 12% | 0% |

I rated 100 answers by hand to check the judge. It agrees with me on 94% for correctness (kappa 0.87). It is weaker on whether an answer is supported by the passages (94% agreement, kappa 0.54): I found 9 unsupported answers and the judge caught 4. Treat its "supported" scores as an upper bound.

### Where it still fails

I tagged by cause the 77 real-Manglish test queries that the best free fix (hybrid + reranker + `duk`) missed. 38 of them also fail when the question is in Malayalam script, so they are not Manglish problems. Of the other 39, 30 (77%) are names spelled differently from the Malayalam form (17) or English words kept in English (13). The Gemini rewrite finds the passage for 40 of the 77 misses, including 17 of the 20 name misses and 13 of the 25 English-word misses. Translated MS MARCO questions fail more than twice as often as IndicQA ones (30% against 14%). The cause was not tested.

## The service

A FastAPI service with three endpoints: `GET /health`, `POST /search` and `POST /answer`.

```json
{"query": "keralathinte thalasthanam ethanu?", "k": 3}
```

returns the detected script, the query in Malayalam script, which fix was used, the top passages, and timings per stage.

The shipped service is BGE-M3 dense search plus character BM25, with the `lex` fix and no reranker. It is not one of the configurations in the table, so it is reported separately, on the **dev** split (55 answerable questions, the same check CI runs): Recall@10 of 0.873 for Malayalam script, 0.818 for generated Manglish and 0.773 for real Manglish. Do not compare these with the test table. In one measured request on a CPU, retrieval took about 0.24 s (dense search 236 ms, BM25 4 ms). Latency on a shared CPU varies, and slower requests of several seconds were seen.

With `MRAG_TRANSFORM=gemini` and a Gemini key, the service uses the Gemini rewrite instead, and falls back to the free fix if the call fails.

## Run it

You need Python 3.12 or newer (tested on 3.12 and 3.14) and about 5 GB of free disk space for the model.

```bash
git clone https://github.com/Jidhxn/manglish-rag
cd manglish-rag
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
export MRAG_ASSETS_REPO=Jidhxn/manglish-rag-assets
python scripts/fetch_assets.py
uvicorn service.api:app --port 8000
```

Open `http://localhost:8000/docs` and try `POST /search`, or:

```bash
curl -X POST localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"query": "keralathinte thalasthanam ethanu?", "k": 3}'
```

With Docker:

```bash
docker build -t manglish-rag .
docker run -p 8000:8000 -e MRAG_ASSETS_REPO=Jidhxn/manglish-rag-assets -v mrag:/data manglish-rag
```

Optional settings: `MRAG_TRANSFORM=gemini` with `GEMINI_API_KEY` for the Gemini fix and `/answer`, and `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` to trace every search in Langfuse (input, query in Malayalam script, fix used, results and per-stage timings).

The demo needs `pip install gradio`, then `python demo/app.py`.

Tests and the quality check:

```bash
pytest -q
python evals/run_eval.py
```

CI runs both on every push (the demo test is skipped there). `evals/thresholds.json` sets a floor for Recall@10 on `real` and `native` queries, 0.02 below the measured dev scores, and the `eval` job fails if the service drops below it. In a fork, set the repository variable `MRAG_ASSETS_REPO` so CI can download the assets.

## Data and licenses

- **Corpus:** 30,001 Malayalam passages built from Malayalam Wikipedia, IndicQA and IndicMSMARCO. The passages of the 30 unanswerable questions were removed.
- **Questions:** 250 in total: 120 answerable IndicQA, 30 unanswerable IndicQA, and 100 IndicMSMARCO. They are split into 62 dev and 188 test questions.
- **Three versions of each question:** Malayalam script, generated Manglish (each word gets a spelling sampled from how Dakshina annotators typed it, or a rule-based spelling if the word is unknown, plus typing noise), and real Manglish.
- **Real Manglish:** 550 queries typed by 22 adult speakers from 9 districts of Kerala (20 aged 18 to 24, 2 aged 25 to 34), who agreed to a consent text on the form. Each speaker typed one block of 25 questions. The form collected age and district but no names, email addresses or contact details.

Sources and terms:

| Source | License or terms |
|---|---|
| IndicQA (AI4Bharat) | CC BY 4.0 |
| IndicMSMARCO (AI4Bharat), machine-translated and human-verified | MIT |
| MSMARCO-XI (AI4Bharat), used only to train the experimental fine-tuned models, not shipped | Original MS MARCO terms |
| Malayalam Wikipedia (Wikimedia dump 20231101) | CC BY-SA |
| Dakshina Malayalam lexicons (Google), source of the `lex` word table | CC BY-SA 4.0. The shipped `lexicon_top1.json` is derived from it |
| `vrclc/transliteration` model (Digital University Kerala) | MIT |

The service-assets dataset contains passages and a word table derived from these sources, so it carries their terms (CC BY-SA applies to the derived parts).

## Limitations

- 22 typists from 9 districts, recruited through personal contacts. 20 of the 22 are aged 18 to 24 and 20 type Manglish every day, and 12 live in North Kerala. The results describe this group, not all Malayalam speakers, and say little about older users.
- 165 scored test questions is small. The intervals are wide, and many differences between configurations are within them.
- Each question has one gold passage, so a correct passage that is not marked gold counts as a miss.
- Gemini is both the rewriter and the answer judge, and the judge overstates how well answers are supported. The answers themselves come from a small local model, so the RAG numbers say more about retrieval than about answer quality.
- MS MARCO questions are machine-translated, and some gold passages are weak.
- Cost numbers are sums of parts measured on a T4, not a timed end-to-end service.
- The Gemini rewrite still left non-Malayalam letters in 38 of 794 query strings (5%), and the Gemma rewrite in 222 of 794 (28%).
- The rewrite prompt was changed to four examples after checking 10 generated dev outputs. Nothing else was tuned, and the settings were frozen (`freeze.json`) before the test split was scored.
- While a Gemini key is set on the live demo, your question is sent to the Gemini API. Do not type private information.

## Reproducibility

The settings were frozen on 2026-12-16, before the test split was scored. Everything ran on a free Colab T4 with `gemini-3.5-flash-lite`. Versions were recorded on 2026-12-22. Library versions: transformers 5.27.1, sentence-transformers 6.3.0, peft 0.22.0, google-genai 3.12.0, scikit-learn 1.6.1, numpy 2.4.6, pandas 2.2.3, torch 2.14.1. The 550 real queries are public in the [real-queries dataset](https://huggingface.co/datasets/Jidhxn/manglish-real-queries). The notebook that produced every number is [`notebooks/manglish_rag.ipynb`](notebooks/manglish_rag.ipynb). It needs a T4 GPU, a Hugging Face token and a Gemini key in Colab Secrets, and the private form file for Step 3.4.

## License

Code: MIT (see `LICENSE`). The data and models above keep their own terms.

## Acknowledgements

Built on BGE-M3, IndicQA, IndicMSMARCO and MSMARCO-XI by AI4Bharat, the Dakshina dataset (Roark et al., 2020, Google), the `vrclc/transliteration` model, and Malayalam Wikipedia. Fine-tuning used 20,000 pairs from MSMARCO-XI that exclude every study question and passage.

JIDHUN P P · [GitHub](https://github.com/Jidhxn)