"""Label audit (proposal Section 6): find test clauses that the best encoder and the prompted LLM both flag but the
experts did not label, mix in blind controls, and write review sheets for two independent reviewers.

python -m src.audit extract      # writes the files below to audit/ (on Colab: the Drive audit folder)

  review_A.csv, review_B.csv   identical blinded sheets, one per reviewer (fill in: verdict, reason, notes)
  case_key.csv                 which group each case is in; do NOT open until both reviews are done
  pilot_sheet.csv, pilot_key.csv   about 10 validation cases to pilot the rubric before any test case is reviewed
  rubric.md                    rubric draft built from CUAD's category definitions

Definitions:
- the encoder runs at a fixed operating point chosen on validation (default: highest threshold reaching 70% recall;
  the proposal's 80% is not reachable, see src.metrics.operating_report);
- spans that overlap any expert span of the same category are dropped first: a partial overlap is a boundary
  disagreement, not a missed clause;
- the remaining spans of one question are grouped where they overlap. A group with spans from both systems is a
  disputed case; a group from one system only is a single-system case, used for the blind controls.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

from src import config
from src.data import load_split
from src.llm import descriptions
from src.metrics import choose_threshold, distinct_spans

VERDICTS = ["experts_missed", "models_wrong", "ambiguous"]
REASONS = ["unusual_placement", "nonstandard_wording", "repeated_mention", "other"]
REVIEW_COLUMNS = ["case_id", "contract", "category", "definition", "before", "flagged_text", "after",
                  "verdict", "reason", "notes"]


def load_preds(run, split):
    return json.loads((config.PREDICTIONS / run / f"{split}.json").read_text())


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def flagged_groups(gold, encoder, llm):
    """Group overlapping non-gold spans of one question.

    gold: [(start, end)]; encoder: [(start, end, probability)]; llm: [(start, end)].
    Returns [{"start", "end", "encoder", "llm", "confidence"}], one per group of overlapping spans.
    """
    spans = [(a, b, "encoder", p) for a, b, p in encoder if not any(overlaps((a, b), g) for g in gold)]
    spans += [(a, b, "llm", np.nan) for a, b in llm if not any(overlaps((a, b), g) for g in gold)]
    groups = []
    for a, b, source, p in sorted(spans):
        if groups and a < groups[-1]["end"]:           # overlaps the current group: extend it
            g = groups[-1]
            g["end"] = max(g["end"], b)
        else:
            g = {"start": a, "end": b, "encoder": 0, "llm": 0, "confidence": np.nan}
            groups.append(g)
        g[source] += 1
        if source == "encoder":
            g["confidence"] = np.nanmax([g["confidence"], p])
    return groups


def find_cases(questions, enc_preds, llm_preds, threshold):
    """Every flagged group on a split, labelled disputed / encoder_only / llm_only."""
    rows, unplaced = [], 0
    for r in questions.itertuples():
        gold = [(s, s + len(t)) for s, t in zip(r.answer_starts, r.answer_texts)]
        enc = [(p["start"], p["end"], p["probability"]) for p in distinct_spans(enc_preds[r.id])
               if p["probability"] > threshold and p["start"] >= 0]
        llm_quotes = [p for p in llm_preds.get(r.id, []) if p["text"]]
        unplaced += sum(p["start"] < 0 for p in llm_quotes)
        llm = [(p["start"], p["end"]) for p in llm_quotes if p["start"] >= 0]
        for g in flagged_groups(gold, enc, llm):
            group = "disputed" if g["encoder"] and g["llm"] else "encoder_only" if g["encoder"] else "llm_only"
            rows.append({"qid": r.id, "context_id": r.context_id, "title": r.title, "category": r.category,
                         "group": group, "start": g["start"], "end": g["end"], "encoder_confidence": g["confidence"],
                         "n_encoder_spans": g["encoder"], "n_llm_spans": g["llm"], "gold_answers": len(gold)})
    return pd.DataFrame(rows), unplaced


def review_rows(cases, contexts, definitions, context_chars):
    """Blinded rows for the reviewers: the flagged passage with surrounding text, and empty answer columns."""
    rows = []
    for c in cases.itertuples():
        text = contexts[c.context_id]
        clean = lambda s: " ".join(s.split())
        rows.append({"case_id": c.case_id, "contract": c.title, "category": c.category,
                     "definition": definitions[c.category],
                     "before": clean(text[max(0, c.start - context_chars):c.start]),
                     "flagged_text": clean(text[c.start:c.end]),
                     "after": clean(text[c.end:c.end + context_chars]),
                     "verdict": "", "reason": "", "notes": ""})
    return pd.DataFrame(rows, columns=REVIEW_COLUMNS)


def rubric(definitions):
    """Rubric draft: verdict definitions plus CUAD's definition and answer format for each category."""
    csv = pd.read_csv(config.DATA_RAW / "category_descriptions.csv")
    after = lambda cell, prefix: str(cell).split(prefix, 1)[-1].strip()   # some rows lack the prefix
    fmt = {after(row.iloc[0], "Category:").lower(): after(row.iloc[2], "Answer Format:") for _, row in csv.iterrows()}
    lines = ["# Audit rubric (draft)", "",
             "Fix the decision rules below after the pilot (about 10 validation cases), before reviewing any test case.",
             "", "## Verdicts", "",
             "- **experts_missed**: the flagged text is a clause of this category under CUAD's definition, "
             "and the experts did not label it.",
             "- **models_wrong**: the flagged text is not a clause of this category.",
             "- **ambiguous**: reasonable readers could disagree, or deciding needs legal expertise we lack.",
             "", "Judge only the flagged text against the category definition; use the context only to understand it.",
             "Do not try to guess which system flagged a case.", "",
             f"Reasons, for experts_missed only: {', '.join(f'`{r}`' for r in REASONS)}.", "",
             "## Categories", ""]
    for cat, definition in definitions.items():
        lines += [f"### {cat}", "", f"- CUAD definition: {definition}",
                  f"- Answer format: {fmt.get(cat.lower(), 'n/a')}", "- Decision rules: (fill in after the pilot)", ""]
    return "\n".join(lines)


def extract(args):
    out = config.AUDIT_DIR
    out.mkdir(parents=True, exist_ok=True)
    if (out / "review_A.csv").exists() and not args.force:
        sys.exit(f"{out / 'review_A.csv'} already exists: reviews may be under way. Use --force to overwrite.")
    rng = np.random.default_rng(config.SEED)

    val_q, val_ctx = load_split("val")
    test_q, test_ctx = load_split("test")
    threshold, row = choose_threshold(val_q, load_preds(args.encoder, "val"), args.target_recall)
    print(f"{args.encoder} threshold {threshold} (validation precision {row['precision']:.3f}, "
          f"recall {row['recall']:.3f})")

    cases, unplaced = find_cases(test_q, load_preds(args.encoder, "test"), load_preds(args.llm, "test"), threshold)
    counts = cases["group"].value_counts()
    print(f"test groups: {counts.to_dict()}; {unplaced} {args.llm} quotes not located in the contract were skipped")

    disputed = cases[cases["group"] == "disputed"]
    if len(disputed) > args.max_cases:
        disputed = disputed.iloc[np.sort(rng.choice(len(disputed), args.max_cases, replace=False))]
        print(f"sampled {args.max_cases} of {counts['disputed']} disputed cases")
    half = args.controls // 2
    controls = [cases[cases["group"] == g] for g in ["encoder_only", "llm_only"]]
    controls = [c.iloc[rng.choice(len(c), min(n, len(c)), replace=False)]
                for c, n in zip(controls, [half, args.controls - half])]
    chosen = pd.concat([disputed, *controls]).sample(frac=1, random_state=config.SEED).reset_index(drop=True)
    chosen.insert(0, "case_id", [f"C{i:03d}" for i in range(1, len(chosen) + 1)])

    definitions = descriptions(test_q)
    sheet = review_rows(chosen, test_ctx, definitions, args.context)
    sheet.to_csv(out / "review_A.csv", index=False)
    sheet.to_csv(out / "review_B.csv", index=False)
    chosen.drop(columns=["context_id"]).assign(threshold=threshold, encoder=args.encoder, llm=args.llm) \
        .to_csv(out / "case_key.csv", index=False)

    # Pilot on validation: the LLM ran on only 5 validation contracts, so pilot cases are encoder flags
    pilot, _ = find_cases(val_q, load_preds(args.encoder, "val"), {}, threshold)
    pilot = pilot.iloc[np.sort(rng.choice(len(pilot), min(args.pilot, len(pilot)), replace=False))].reset_index(drop=True)
    pilot.insert(0, "case_id", [f"P{i:02d}" for i in range(1, len(pilot) + 1)])
    review_rows(pilot, val_ctx, definitions, args.context).to_csv(out / "pilot_sheet.csv", index=False)
    pilot.drop(columns=["context_id"]).to_csv(out / "pilot_key.csv", index=False)
    if not (out / "rubric.md").exists() or args.force:
        (out / "rubric.md").write_text(rubric(definitions) + "\n")

    print(f"{len(chosen)} cases ({len(disputed)} disputed + {len(chosen) - len(disputed)} controls) -> "
          f"{out / 'review_A.csv'}, {out / 'review_B.csv'}; key in {out / 'case_key.csv'}")
    print(f"{len(pilot)} pilot cases -> {out / 'pilot_sheet.csv'}; rubric draft -> {out / 'rubric.md'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["extract"])
    p.add_argument("--encoder", default="modernbert-base")
    p.add_argument("--llm", default="gemini-3shot")
    p.add_argument("--target-recall", type=float, default=0.7)
    p.add_argument("--max-cases", type=int, default=120, help="sample this many disputed cases if there are more")
    p.add_argument("--controls", type=int, default=30, help="blind controls: half encoder-only, half LLM-only")
    p.add_argument("--pilot", type=int, default=10, help="validation cases for the rubric pilot")
    p.add_argument("--context", type=int, default=400, help="characters of context shown on each side")
    p.add_argument("--force", action="store_true", help="overwrite existing review sheets")
    args = p.parse_args()
    {"extract": extract}[args.mode](args)
