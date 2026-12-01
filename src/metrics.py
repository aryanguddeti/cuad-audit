import importlib.util
import json
import os
import re
import string
import sys
import warnings
from collections import Counter

import numpy as np
import pandas as pd

from src import config
from src.data import load_split

THRESHOLDS = np.array(list(np.arange(0.99, 0, -0.01)) + [0.001, 0])
# Operating points only: CUAD's grid plus finer steps near 0, where encoder probabilities sit (high to low)
OP_THRESHOLDS = np.array(sorted(set(np.round(THRESHOLDS, 4)) | {0.005, 0.002, 0.0005, 0.0002, 0.0001}, reverse=True))
_cuad = None


def cuad():
    global _cuad
    if _cuad is None:
        spec = importlib.util.spec_from_file_location("cuad_evaluate", config.DATA_RAW / "evaluate.py")
        _cuad = importlib.util.module_from_spec(spec)
        cwd = os.getcwd()
        os.chdir(config.DATA_RAW)
        try:
            spec.loader.exec_module(_cuad)
        finally:
            os.chdir(cwd)
    return _cuad


def counts(answers, nbest, thresholds=THRESHOLDS):
    """(tp, fp, fn) at each threshold: predictions with probability above it are kept (CUAD matching)."""
    ev = cuad()
    preds = {p["text"]: p["probability"] for p in nbest if p["text"]}
    probs = np.array(list(preds.values()), dtype=float)
    match = np.array([[ev.get_jaccard(a, t) >= ev.IOU_THRESH for a in answers] for t in preds],
                     dtype=bool).reshape(len(preds), len(answers))
    kept = probs[None, :] > thresholds[:, None]
    if not answers:
        zero = np.zeros(len(thresholds), dtype=int)
        return np.stack([zero, kept.sum(1), zero])
    tp = (kept[:, :, None] & match[None]).any(1).sum(1)
    fp = (kept & ~match.any(1)).sum(1)
    return np.stack([tp, fp, len(answers) - tp])


def summarize(c):
    ev = cuad()
    tp, fp, fn = c.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = [1] + np.where(tp + fp > 0, tp / (tp + fp), np.nan).tolist()
        rec = [0] + np.where(tp + fn > 0, tp / (tp + fn), np.nan).tolist()
    confs = THRESHOLDS.tolist()
    return {"aupr": ev.get_aupr(list(prec), rec),
            "p@80r": ev.get_prec_at_recall(list(prec), rec, confs, 0.8)[0],
            "p@90r": ev.get_prec_at_recall(list(prec), rec, confs, 0.9)[0]}


def evaluate(questions, preds, n_boot=0):
    q = questions.assign(c=[counts(a, preds[i]) for i, a in zip(questions["id"], questions["answer_texts"])])
    groups = [("ALL", q)] + [(cat, q[q["category"] == cat]) for cat in config.CATEGORIES]
    rows = {}
    for name, g in groups:
        if g.empty:
            continue
        rows[name] = summarize(np.sum(g["c"].tolist(), axis=0))
        if n_boot:
            per_contract = np.stack([np.sum(x.tolist(), axis=0) for _, x in g.groupby("title")["c"]])
            rng = np.random.default_rng(config.SEED)
            n = len(per_contract)
            boots = [summarize(per_contract[rng.integers(0, n, n)].sum(0))["aupr"] for _ in range(n_boot)]
            rows[name]["aupr_lo"], rows[name]["aupr_hi"] = np.percentile(boots, [2.5, 97.5])
    return pd.DataFrame(rows).T.astype(float)


def compare(split, runs, n_boot=1000):
    questions, _ = load_split(split)
    tables = {}
    for run in runs:
        preds = json.loads((config.PREDICTIONS / run / f"{split}.json").read_text())
        tables[run] = evaluate(questions[questions["id"].isin(preds)], preds, n_boot)
    table = pd.concat(tables, names=["run", "category"])
    table.to_csv(config.METRICS / f"compare_{split}.csv")
    print(table["aupr"].unstack(0)[runs].loc[["ALL"] + config.CATEGORIES].round(3))
    print(table.xs("ALL", level="category").round(3))


# ---------------------------------------------------------------------------------------------------------------
# Operating-point metrics (project proposal, Section 5): one fixed confidence threshold per model, chosen on
# validation, then precision / recall / F1 (CUAD matching), SQuAD-style exact match and token F1, and no-answer
# precision / recall, each with 95% bootstrap intervals over contracts. Works for any run's predictions, including
# the prompted LLM (every quote has probability 1, so any threshold below 1 keeps all of them).
# ---------------------------------------------------------------------------------------------------------------

def prf(c):
    """Precision, recall, F1 from [..., 3] arrays of (tp, fp, fn); works on one row or a stack of rows."""
    tp, fp, fn = np.moveaxis(np.asarray(c, dtype=float), -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        p, r = tp / (tp + fp), tp / (tp + fn)
        f = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return p, r, np.where(np.isnan(p) | np.isnan(r), np.nan, f)


def distinct_spans(nbest):
    """Non-empty candidates, highest probability first, dropping any that overlap a higher-ranked span.

    An encoder's n-best list holds many overlapping versions of the same clause; at an operating point the model
    should give each clause once. Greedy by probability, so the result at any threshold is this list cut at the
    threshold. Spans without a position (start < 0) are always kept.
    """
    kept = []
    for p in sorted((p for p in nbest if p["text"]), key=lambda p: -p["probability"]):
        a, b = p.get("start", -1), p.get("end", -1)
        if a >= 0 and any(k.get("start", -1) >= 0 and a < k["end"] and k["start"] < b for k in kept):
            continue
        kept.append(p)
    return kept


def squad_normalize(text):
    """SQuAD normalisation: lower case, no punctuation, no articles, single spaces."""
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def exact_and_token_f1(predicted, gold):
    """SQuAD-style scores for one question whose answer is a set of spans (possibly empty = no answer).

    Exact match: the normalised predicted spans equal the normalised gold spans as sets.
    Token F1: token overlap between all predicted spans and all gold spans (bags of words).
    Both empty counts as 1 for each; exactly one empty counts as 0.
    """
    pred = {squad_normalize(t) for t in predicted} - {""}
    gold = {squad_normalize(t) for t in gold} - {""}
    if not pred or not gold:
        return float(pred == gold), float(pred == gold)
    p_tokens = Counter(" ".join(sorted(pred)).split())
    g_tokens = Counter(" ".join(sorted(gold)).split())
    common = sum((p_tokens & g_tokens).values())
    if common == 0:
        return float(pred == gold), 0.0
    precision, recall = common / sum(p_tokens.values()), common / sum(g_tokens.values())
    return float(pred == gold), 2 * precision * recall / (precision + recall)


def threshold_curve(questions, preds):
    """Precision and recall of the distinct spans at every threshold in OP_THRESHOLDS (CUAD matching)."""
    c = np.sum([counts(a, distinct_spans(preds[i]), OP_THRESHOLDS)
                for i, a in zip(questions["id"], questions["answer_texts"])], axis=0)
    p, r, f = prf(c.T)
    return pd.DataFrame({"threshold": OP_THRESHOLDS, "precision": p, "recall": r, "f1": f})


def choose_threshold(questions, preds, target_recall=None):
    """Highest threshold whose recall reaches target_recall (the audit uses 0.7 on validation; see operating_report);
    if no threshold reaches it, the one with the highest recall. With target_recall=None: the best-F1 threshold."""
    curve = threshold_curve(questions, preds)
    if target_recall is None:
        row = curve.loc[curve["f1"].idxmax()]
    else:
        reached = curve[curve["recall"] >= target_recall]
        if reached.empty:
            print(f"no threshold reaches {target_recall:.0%} recall (max {curve['recall'].max():.1%}); "
                  "using the highest-recall threshold")
            row = curve.loc[curve["recall"].idxmax()]
        else:
            row = reached.iloc[0]   # thresholds run from high to low, so this is the highest such threshold
    return round(float(row["threshold"]), 4), row


def _op_metrics(s):
    """Metrics from summed columns [tp, fp, fn, em, tok_f1, n, tok_f1_has, n_has, both_none, pred_none, gold_none]."""
    s = np.asarray(s, dtype=float)
    p, r, f = prf(s[..., :3])
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"precision": p, "recall": r, "f1": f,
                "exact_match": s[..., 3] / s[..., 5], "token_f1": s[..., 4] / s[..., 5],
                "token_f1_has_answer": s[..., 6] / s[..., 7],
                "noans_precision": s[..., 8] / s[..., 9], "noans_recall": s[..., 8] / s[..., 10]}


def operating_point(questions, preds, threshold, n_boot=1000):
    """All operating-point metrics at one threshold, per category and overall, with 95% bootstrap intervals."""
    rows = []
    for i, gold in zip(questions["id"], questions["answer_texts"]):
        kept = [p["text"] for p in distinct_spans(preds[i]) if p["probability"] > threshold]
        tp, fp, fn = counts(gold, [{"text": t, "probability": 1.0} for t in kept])[:, 0]
        em, f1 = exact_and_token_f1(kept, gold)
        has = bool(gold)
        rows.append([tp, fp, fn, em, f1, 1, f1 if has else 0, has, not has and not kept, not kept, not has])
    q = questions.assign(s=list(np.array(rows, dtype=float)))
    rng = np.random.default_rng(config.SEED)
    table = {}
    for name, g in [("ALL", q)] + [(c, q[q["category"] == c]) for c in config.CATEGORIES]:
        if g.empty:
            continue
        row = {k: float(v) for k, v in _op_metrics(np.sum(g["s"].tolist(), axis=0)).items()}
        if n_boot:
            per_contract = np.stack([np.sum(x.tolist(), axis=0) for _, x in g.groupby("title")["s"]])
            n = len(per_contract)
            boot = _op_metrics(per_contract[rng.integers(0, n, (n_boot, n))].sum(1))
            for k, values in boot.items():
                with warnings.catch_warnings():   # all-NaN when a category never says "no answer": interval is NaN
                    warnings.simplefilter("ignore", RuntimeWarning)
                    row[f"{k}_lo"], row[f"{k}_hi"] = np.nanpercentile(values, [2.5, 97.5])
        table[name] = row
    return pd.DataFrame(table).T


def operating_report(run, target_recall=0.7, n_boot=1000, val_split="val", test_split="test"):
    """Choose thresholds on validation (target recall for the audit, best-F1 for comparison), score test at both,
    and save results/metrics/<run>_operating_points.csv and <run>_test_at_<point>.csv.

    The proposal's target was 80% recall, but no encoder reaches it on validation (ModernBERT tops out at 73%,
    RoBERTa at 66%), so the audit uses 70%: the highest threshold that still keeps most of ModernBERT's recall.
    """
    load = lambda split: json.loads((config.PREDICTIONS / run / f"{split}.json").read_text())
    val_preds, test_preds = load(val_split), load(test_split)
    val_q, _ = load_split(val_split)
    test_q, _ = load_split(test_split)
    val_q, test_q = val_q[val_q["id"].isin(val_preds)], test_q[test_q["id"].isin(test_preds)]

    points, tables = {}, {}
    for name, target in [(f"recall{round(target_recall * 100)}", target_recall), ("best_f1", None)]:
        threshold, val_row = choose_threshold(val_q, val_preds, target)
        table = operating_point(test_q, test_preds, threshold, n_boot)
        table.round(4).to_csv(config.METRICS / f"{run}_{test_split}_at_{name}.csv")
        points[name] = {"threshold": threshold, "val_precision": val_row["precision"],
                        "val_recall": val_row["recall"], "val_f1": val_row["f1"],
                        **{f"test_{k}": table.loc["ALL", k] for k in
                           ["precision", "recall", "f1", "exact_match", "token_f1", "noans_precision", "noans_recall"]}}
        tables[name] = table
    points = pd.DataFrame(points).T
    points.round(4).to_csv(config.METRICS / f"{run}_operating_points.csv")
    return points, tables


if __name__ == "__main__":
    if sys.argv[1] == "report":       # python -m src.metrics report <run>
        points, _ = operating_report(sys.argv[2])
        print(points.round(3))
    else:                             # python -m src.metrics <split> <run> <run> ...
        compare(sys.argv[1], sys.argv[2:])
