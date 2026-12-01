"""Prompted Gemini: one call per contract returns verbatim quotes for all 12 categories.

python -m src.llm --split test --shots 0          # zero-shot  -> results/predictions/gemini-0shot/test.json
python -m src.llm --split test --shots 3          # 3-shot     -> results/predictions/gemini-3shot/test.json
python -m src.llm --split val --shots 0 --dry-run # build prompts only, no API calls

Needs GEMINI_API_KEY in the environment. Each contract's raw answer is saved as it arrives,
so rerunning the same command skips finished contracts (safe after a Colab disconnect).
Once every contract is done, rerunning only rescores the saved answers: no API calls, no key needed.
"""
import argparse
import difflib
import functools
import json
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from src import config
from src.data import load_split
from src.metrics import counts, prf

DEFAULT_MODEL = "gemini-3.8-flash"  # stable; pinned so results are reproducible
# USD per 1M tokens (input, output incl. thinking), paid tier, as listed through 2026-12-31
PRICES = {"gemini-3.8-flash": (0.75, 3.75)}

SCHEMA = {
    "type": "object",
    "properties": {c: {"type": "array", "items": {"type": "string"}} for c in config.CATEGORIES},
    "required": config.CATEGORIES,
}

INSTRUCTIONS = """You are an experienced lawyer reviewing a commercial contract. For each clause category below, \
copy every passage of the contract that a lawyer should review for that category.

Rules:
- Copy each passage word for word, exactly as it appears in the contract. Do not paraphrase, summarise, \
fix typos or change capitalisation or punctuation.
- Each separate passage is a separate list item. Do not join passages from different places.
- For "Agreement Date" and "Effective Date", quote only the date or the short phrase that states it \
(for example "June 1, 2019"), unless the date is defined by a full sentence.
- For every other category, quote the whole sentence or clause that contains the provision.
- If the contract has no passage for a category, return an empty list for it.
- Return one JSON object with every category as a key.

Categories:
{categories}"""


def descriptions(questions):
    """Category -> CUAD's own description, taken from the question text ('... Details: <description>')."""
    first = questions.drop_duplicates("category").set_index("category")["question"]
    return {c: first[c].split("Details:", 1)[1].strip() for c in config.CATEGORIES}


def few_shot_contracts(n):
    """Pick n short training contracts that together cover as many categories as possible (deterministic)."""
    if n == 0:
        return []
    q, ctx = load_split("train")
    labelled = q[q["answer_texts"].str.len() > 0].groupby("context_id")["category"].agg(set)
    short = sorted((cid for cid in labelled.index if len(ctx[cid]) <= 15_000), key=lambda c: len(ctx[c]))
    chosen, covered = [], set()
    for _ in range(n):
        best = max(short, key=lambda c: (len(labelled[c] - covered), -len(ctx[c])))
        chosen.append(best)
        covered |= labelled[best]
        short.remove(best)
    examples = []
    for cid in chosen:
        g = q[q["context_id"] == cid].set_index("category")
        answer = {c: list(g.loc[c, "answer_texts"]) if c in g.index else [] for c in config.CATEGORIES}
        examples.append((ctx[cid], answer))
    return examples


def build_contents(contract, examples):
    """Few-shot examples as earlier user/model turns, then the contract to answer."""
    contents = []
    for text, answer in examples:
        contents.append({"role": "user", "parts": [{"text": f"Contract:\n{text}"}]})
        contents.append({"role": "model", "parts": [{"text": json.dumps(answer)}]})
    contents.append({"role": "user", "parts": [{"text": f"Contract:\n{contract}"}]})
    return contents


def locate(quote, context):
    """Character span of quote in context: exact match first, then ignoring whitespace differences."""
    quote = quote.strip()
    if not quote:
        return None
    i = context.find(quote)
    if i >= 0:
        return i, i + len(quote)
    m = re.search(r"\s+".join(map(re.escape, quote.split())), context)
    return (m.start(), m.end()) if m else None


@functools.lru_cache(maxsize=4)
def _collapsed(context):
    """Context with whitespace runs collapsed to one space, and each kept character's index in the original."""
    chars, index, space = [], [], True
    for i, ch in enumerate(context):
        if ch.isspace():
            if not space:
                chars.append(" ")
                index.append(i)
            space = True
        else:
            chars.append(ch)
            index.append(i)
            space = False
    return "".join(chars), index


def fuzzy_locate(quote, context, min_coverage=0.9):
    """Span of a near-verbatim quote, e.g. one where the model silently dropped a page number or footer.

    Anchors on the longest shared stretch, aligns the quote around it, and accepts the match when at least
    min_coverage of the quote's characters line up with contract text in order.
    """
    norm, index = _collapsed(context)
    q = " ".join(quote.split())
    if not q:
        return None
    anchor = difflib.SequenceMatcher(None, norm, q, autojunk=False).find_longest_match(0, len(norm), 0, len(q))
    lo = max(0, anchor.a - anchor.b - 200)
    window = norm[lo:anchor.a - anchor.b + len(q) + 200]
    blocks = [b for b in difflib.SequenceMatcher(None, window, q, autojunk=False).get_matching_blocks() if b.size]
    while blocks and blocks[0].size < 8 and len(blocks) > 1:   # drop stray edge matches like " the"
        blocks.pop(0)
    while blocks and blocks[-1].size < 8 and len(blocks) > 1:
        blocks.pop()
    if not blocks or sum(b.size for b in blocks) < min_coverage * len(q):
        return None
    a, b = blocks[0].a, blocks[-1].a + blocks[-1].size
    if b - a > 1.3 * len(q):
        return None
    return index[lo + a], index[lo + b - 1] + 1


def find_quote(quote, context):
    """(span, how): how is 'exact' (verbatim up to whitespace), 'near' (near-verbatim) or 'none' (not in the contract)."""
    span = locate(quote, context)
    if span:
        return span, "exact"
    span = fuzzy_locate(quote, context)
    return (span, "near") if span else (None, "none")


def call_gemini(client, args, system, contents):
    from google.genai import errors, types

    cfg = types.GenerateContentConfig(
        system_instruction=system,
        response_mime_type="application/json",
        response_json_schema=SCHEMA,
        thinking_config=types.ThinkingConfig(thinking_level=args.thinking),
        max_output_tokens=65_536,
    )
    for attempt in range(args.retries):
        try:
            start = time.time()
            r = client.models.generate_content(model=args.model, contents=contents, config=cfg)
            answer = json.loads(r.text)
            u = r.usage_metadata
            return {"answer": {c: answer.get(c, []) for c in config.CATEGORIES},
                    "seconds": time.time() - start,
                    "prompt_tokens": u.prompt_token_count or 0,
                    "output_tokens": (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)}
        except (errors.APIError, json.JSONDecodeError, TypeError) as e:
            if attempt == args.retries - 1 or (isinstance(e, errors.ClientError) and e.code != 429):
                raise
            time.sleep(min(120, 5 * 2 ** attempt))


def to_predictions(questions, contexts, raw):
    """CUAD-style predictions, one entry per question id; every quote gets probability 1 (single operating point)."""
    preds = {}
    for r in questions.itertuples():
        context, quotes = contexts[r.context_id], raw[r.context_id]["answer"][r.category]
        out = []
        for quote in dict.fromkeys(quotes):
            span, how = find_quote(quote, context)
            a, b = span if span else (-1, -1)
            # scored text: the contract's own text for verbatim quotes, the model's quote otherwise
            text = " ".join((context[a:b] if how == "exact" else quote).split())
            out.append({"text": text, "probability": 1.0, "start": a, "end": b, "match": how})
        out.append({"text": "", "probability": 0.0 if out else 1.0, "start": -1, "end": -1})
        preds[r.id] = out
    return preds


def score(questions, preds, raw, n_boot=1000):
    """Precision / recall / F1 at the LLM's single operating point with 95% bootstrap intervals over contracts,
    plus no-answer precision/recall and how often quotes were not verbatim or not in the contract at all."""
    matches = lambda i, how: sum(1 for p in preds[i] if p["text"] and p["match"] == how)
    q = questions.assign(
        c=[counts(a, preds[i])[:, 0] for i, a in zip(questions["id"], questions["answer_texts"])],
        gold_none=questions["answer_texts"].str.len() == 0,
        pred_none=[all(not p["text"] for p in preds[i]) for i in questions["id"]],
        quotes=[sum(1 for p in preds[i] if p["text"]) for i in questions["id"]],
        near=[matches(i, "near") for i in questions["id"]],
        none=[matches(i, "none") for i in questions["id"]],
    )
    rng = np.random.default_rng(config.SEED)
    rows = {}
    for name, g in [("ALL", q)] + [(c, q[q["category"] == c]) for c in config.CATEGORIES]:
        p, r, f = prf(np.sum(g["c"].tolist(), axis=0))
        row = {"precision": p, "recall": r, "f1": f}
        per_contract = np.stack([np.sum(x.tolist(), axis=0) for _, x in g.groupby("title")["c"]])
        n = len(per_contract)
        boot = prf(per_contract[rng.integers(0, n, (n_boot, n))].sum(1))
        for key, values in zip(["precision", "recall", "f1"], boot):
            with warnings.catch_warnings():   # all-NaN when a category has no correct answer: interval is NaN
                warnings.simplefilter("ignore", RuntimeWarning)
                row[f"{key}_lo"], row[f"{key}_hi"] = np.nanpercentile(values, [2.5, 97.5])
        both = (g["gold_none"] & g["pred_none"]).sum()
        quotes = g["quotes"].sum()
        row |= {"noans_precision": both / g["pred_none"].sum() if g["pred_none"].any() else np.nan,
                "noans_recall": both / g["gold_none"].sum() if g["gold_none"].any() else np.nan,
                "not_verbatim": (g["near"].sum() + g["none"].sum()) / quotes if quotes else np.nan,
                "hallucination": g["none"].sum() / quotes if quotes else np.nan}
        rows[name] = row
    table = pd.DataFrame(rows).T.astype(float)

    usage = pd.DataFrame(raw.values())
    price_in, price_out = PRICES.get(usage["model"].iloc[0], (np.nan, np.nan))
    usd = (usage["prompt_tokens"] * price_in + usage["output_tokens"] * price_out) / 1e6
    cost = {"contracts": len(usage), "mean_seconds": usage["seconds"].mean(),
            "mean_prompt_tokens": usage["prompt_tokens"].mean(), "mean_output_tokens": usage["output_tokens"].mean(),
            "mean_usd": usd.mean(), "total_usd": usd.sum()}
    return table, cost


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--shots", type=int, default=0, choices=[0, 3])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--thinking", default="medium", choices=["low", "medium", "high"])
    p.add_argument("--run", default=None, help="default: gemini-<shots>shot")
    p.add_argument("--limit", type=int, default=None, help="only the first N contracts (quick test)")
    p.add_argument("--workers", type=int, default=4, help="parallel API calls")
    p.add_argument("--retries", type=int, default=6)
    p.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for the 95%% intervals")
    p.add_argument("--dry-run", action="store_true", help="build prompts and report their size, no API calls")
    args = p.parse_args()
    run = args.run or f"gemini-{args.shots}shot"
    config.ensure_dirs()

    questions, contexts = load_split(args.split, args.limit)
    system = INSTRUCTIONS.format(categories="\n".join(f'- "{c}": {d}' for c, d in descriptions(questions).items()))
    examples = few_shot_contracts(args.shots)
    cids = list(questions["context_id"].unique())
    raw_dir = config.PREDICTIONS / run / f"raw_{args.split}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = lambda cid: raw_dir / f"{cid.replace(':', '_')}.json"

    if args.dry_run:
        chars = [len(system) + sum(len(t) + len(json.dumps(a)) for t, a in examples) + len(contexts[c]) for c in cids]
        print(f"{len(cids)} contracts, {args.shots} examples; prompt ~{np.mean(chars) / 4:,.0f} tokens on average, "
              f"~{max(chars) / 4:,.0f} max, ~{sum(chars) / 4:,.0f} in total (4 characters per token)")
        print(system)
        return

    todo = [c for c in cids if not path(c).exists()]
    print(f"{run}: {args.model}, {len(cids) - len(todo)} of {len(cids)} contracts already done")
    if todo:  # no API key needed when only rescoring saved answers
        from google import genai
        client = genai.Client()  # reads GEMINI_API_KEY

        def work(cid):  # each answer is saved as soon as it arrives, even if another contract fails
            result = call_gemini(client, args, system, build_contents(contexts[cid], examples))
            path(cid).write_text(json.dumps({**result, "model": args.model, "thinking": args.thinking}))

        failed = []
        with ThreadPoolExecutor(args.workers) as pool:
            jobs = {pool.submit(work, c): c for c in todo}
            for job in tqdm(as_completed(jobs), total=len(jobs), desc="contracts"):
                if job.exception():
                    failed.append(jobs[job])
                    print(f"{jobs[job]} failed: {job.exception()}")
        if failed:
            raise SystemExit(f"{len(failed)} contracts failed; rerun the same command to retry only those")

    raw = {c: json.loads(path(c).read_text()) for c in cids}
    preds = to_predictions(questions, contexts, raw)
    (config.PREDICTIONS / run / f"{args.split}.json").write_text(json.dumps(preds))
    table, cost = score(questions, preds, raw, args.n_boot)
    table.round(3).to_csv(config.METRICS / f"{run}_{args.split}.csv")
    (config.METRICS / f"{run}_{args.split}_cost.json").write_text(json.dumps({k: float(v) for k, v in cost.items()}))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table[["precision", "recall", "f1", "f1_lo", "f1_hi", "noans_precision", "noans_recall",
                     "not_verbatim", "hallucination"]].round(3))
    print({k: round(float(v), 2) for k, v in cost.items()})

if __name__ == "__main__":
    main()
