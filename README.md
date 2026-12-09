# Finding legal clauses in contracts

Given a commercial contract and a clause type, return the exact passage(s) a lawyer should review, or say there
are none. This project compares a word-count baseline, two fine-tuned transformer encoders and a prompted large
language model on 12 clause types from [CUAD v1](https://github.com/TheAtticusProject/cuad), a dataset of
contracts labelled by legal experts.

Course project for Statistical Software, Rutgers, Fall 2026. Group 5: Swayam Mestry and Aryan Guddeti.

## Results

Scores on 102 held-out test contracts (1,224 contract and category questions):

| System | Precision | Recall | F1 (95% interval) | AUPR |
|---|---|---|---|---|
| Gemini, 3-shot | 0.73 | **0.75** | **0.74** (0.70–0.78) | n/a |
| ModernBERT-base, fine-tuned | **0.76** | 0.66 | 0.71 (0.67–0.74) | **0.67** |
| Gemini, 0-shot | 0.68 | 0.71 | 0.70 (0.66–0.73) | n/a |
| TF-IDF + logistic regression | 0.61 | 0.47 | 0.53 (0.50–0.56) | 0.51 |
| RoBERTa-base, fine-tuned | 0.48 | 0.56 | 0.51 (0.48–0.55) | 0.43 |

- **Gemini 3-shot is first, narrowly.** It leads ModernBERT by 0.032 F1 (paired 95% interval 0.001 to 0.062).
- **ModernBERT and Gemini 0-shot cannot be separated** (difference 0.014, interval -0.017 to 0.046).
- **ModernBERT is the best model we trained,** with the highest precision and no per-contract API fee.
- **Our RoBERTa run underperformed.** The CUAD authors' RoBERTa-base checkpoint reaches 0.57 AUPR on the same
  test questions, ours only 0.43, and we have not found the cause. The gap between ModernBERT and our RoBERTa
  therefore overstates what a well-trained RoBERTa would give.

### F1 by clause type

| Clause type | TF-IDF | RoBERTa | ModernBERT | Gemini 0-shot | Gemini 3-shot |
|---|---|---|---|---|---|
| Effective Date | 0.10 | 0.50 | 0.58 | 0.62 | **0.66** |
| Agreement Date | 0.02 | 0.78 | 0.85 | 0.92 | **0.94** |
| Governing Law | 0.92 | 0.63 | **0.94** | 0.91 | 0.93 |
| Expiration Date | 0.72 | 0.65 | **0.91** | 0.57 | 0.83 |
| Anti-Assignment | 0.70 | 0.52 | 0.72 | **0.75** | 0.74 |
| Insurance | 0.60 | 0.38 | 0.60 | 0.73 | **0.77** |
| License Grant | 0.69 | 0.52 | 0.74 | 0.74 | **0.77** |
| Cap On Liability | **0.71** | 0.54 | 0.68 | 0.61 | 0.64 |
| Audit Rights | 0.54 | 0.42 | 0.66 | 0.62 | **0.69** |
| Exclusivity | 0.38 | 0.39 | 0.64 | 0.57 | **0.65** |
| Change Of Control | 0.10 | 0.29 | 0.39 | 0.59 | **0.60** |
| Non-Compete | 0.32 | 0.47 | **0.67** | 0.54 | 0.59 |

No system wins everywhere. TF-IDF does well on boilerplate such as Governing Law but fails on dates, because it
returns a whole sentence where the answer is a short date.

### Cost of the prompted model

| | Gemini 0-shot | Gemini 3-shot |
|---|---|---|
| API cost, 102 contracts | $2.29 | $2.66 |
| Seconds per contract | 30 | 29 |

## Method

| System | How it works | Reads at once |
|---|---|---|
| TF-IDF | Unigram and bigram weights with one logistic regression per clause type | One sentence |
| RoBERTa-base | Fine-tuned to mark the start and end of a span | 512-token windows |
| ModernBERT-base | Same span output, with a long-context encoder | 4,096-token windows |
| Gemini (`gemini-3.8-flash`) | Prompted with CUAD's category definitions to quote passages word for word; 3-shot adds three solved training contracts | The whole contract |

- **Split by contract:** 367 train, 41 validation, 102 test, stored in `splits/cuad_splits.json`.
- **Correct answer:** word overlap (Jaccard) of at least 0.5 with an expert span, CUAD's own rule.
- **Thresholds:** each model with confidence scores uses the best-F1 threshold on validation, fixed for test.
  Gemini returns no scores, so it has a single operating point and no AUPR.
- **Uncertainty:** 95% intervals come from resampling whole test contracts 1,000 times.

## Limitations

- Each encoder was trained once, so variation between random seeds is not measured.
- CUAD is public, so Gemini may have seen these contracts in training.
- The three examples in the 3-shot prompt contain no Insurance or Change Of Control clause.

## Running it

Needs Python 3.11 or later. Training the encoders needs a GPU.

```bash
pip install -r requirements.txt
python -m src.data          # download CUAD, make the contract split, count clauses per category
python -m pytest -q
```

TF-IDF baseline (CPU, about a minute):

```bash
python -m src.baseline
python -m src.metrics report tfidf
```

Fine-tuned encoders (GPU):

```bash
python -m src.roberta train --model roberta-base --run roberta-base
python -m src.roberta predict --run roberta-base --split val
python -m src.roberta predict --run roberta-base --split test
python -m src.metrics report roberta-base

python -m src.roberta train --model answerdotai/ModernBERT-base --run modernbert-base \
    --max-length 4096 --stride 256 --batch-size 4
python -m src.roberta predict --run modernbert-base --split val --max-length 4096 --stride 256
python -m src.roberta predict --run modernbert-base --split test --max-length 4096 --stride 256
python -m src.metrics report modernbert-base
```

Prompted Gemini (set `GEMINI_API_KEY`; calls are billed):

```bash
python -m src.llm --split test --shots 0
python -m src.llm --split test --shots 3
```

AUPR comparison, including the CUAD authors' checkpoint:

```bash
python -m src.roberta download-cuad
python -m src.roberta predict --run cuad-roberta-base --split test
python -m src.metrics test tfidf cuad-roberta-base roberta-base modernbert-base
```

## Repository layout

| Path | Contents |
|---|---|
| `src/config.py` | Paths and the 12 clause types |
| `src/data.py` | Download, load and split the data |
| `src/baseline.py` | TF-IDF sentence classifier |
| `src/roberta.py` | Windowing, fine-tuning and prediction for both encoders |
| `src/llm.py` | Gemini prompting and quote matching |
| `src/metrics.py` | AUPR, precision, recall, F1 and bootstrap intervals |
| `src/audit.py`, `audit/` | Review sheets for a planned audit of the expert labels; the review was not carried out |
| `results/metrics/` | Saved result tables |
| `tests/` | Pipeline tests |

## Data

Hendrycks, Burns, Chen and Ball, [CUAD: An Expert-Annotated NLP Dataset for Legal Contract
Review](https://arxiv.org/abs/2103.06268), NeurIPS 2021. The dataset is released under CC BY 4.0 and is
downloaded by `src.data`, not stored in this repository.
