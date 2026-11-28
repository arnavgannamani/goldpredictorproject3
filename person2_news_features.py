"""
Project 3, Person 2: News features.

Reads Person 1's hand-off files (outputs/):
  headlines_clean.csv  date, trading_date, is_weekend, headline, url
  model_base.csv       date, close, price features, fwd_ret_*/up_*/target_date_*, split
  prices_clean.csv     full trading calendar (used so rolling windows cover the whole price history)

Writes (outputs/):
  headlines_scored.csv     every headline + polarity, subjectivity, time_orientation
  label_sample.csv         sample to HAND-LABEL (fill the hand_label column)
  classifier_accuracy.csv  accuracy on the hand-labelled sample
  window_selection.csv     evidence for the 1/3/7-day window choice (TRAIN rows only)
  features_full.csv        HAND-OFF to Person 3: model_base + news features, same rows, same split

Run in order:
  python person2_news_features.py score
  (hand-label outputs/label_sample.csv, then)
  python person2_news_features.py evaluate
  python person2_news_features.py merge            # add --window 3 to override the automatic pick

Needs: pandas numpy textblob
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs")
TARGET = "fwd_ret_5d"  # Person 1's primary target; used ONLY on train rows to choose the window
WINDOWS = (1, 3, 7)    # in TRADING days, looking backwards, inclusive of day t

# ------------------------------------------------------------------ orientation
# Rule-based, so nothing is "fit" and there is no train/test leakage.
# Forward = talks about what WILL/MAY happen; backward = reports what already happened.
FORWARD = [r"\bwill\b", r"\bwould\b", r"\bexpect(s|ed|ing|ations?)?\b", r"\bforecast(s|ed)?\b",
           r"\boutlook\b", r"\bpredict(s|ed|ion|ions)?\b", r"\bcould\b", r"\bmay\b", r"\bmight\b",
           r"\blikely\b", r"\bset to\b", r"\bpoised\b", r"\bahead of\b", r"\bbrac(e|es|ing)\b",
           r"\beyes?\b", r"\bto (rise|fall|hit|reach|test|break|climb|drop)\b", r"\bupcoming\b",
           r"\bnext (week|month|year|session)\b", r"\btargets?\b", r"\bproject(s|ed)?\b",
           r"\bwatch\b", r"\bwait(s|ing)? for\b", r"\bheads? (for|to)\b", r"\bseen\b",
           r"\bbet(s|ting)?\b", r"\bon track\b", r"\bpoised\b", r"\bsee(s)? (higher|lower)\b"]
BACKWARD = [r"\b(rose|rises?|fell|falls?|dropped|drops?|gained|gains?|slipped|slips?|jumped|"
            r"surged|tumbled|climbed|slid|eased|dipped|rallied|ends?|ended|closed|settled|"
            r"finished|hit|reached|touched|posted|extended|declined?|declines?|advanced)\b",
            r"\bon (monday|tuesday|wednesday|thursday|friday)\b", r"\byesterday\b",
            r"\blast (week|month|session|year)\b", r"\bafter\b", r"\bfollowing\b",
            r"\bsaid\b", r"\breported\b", r"\bwas\b", r"\bwere\b", r"\bsince\b",
            r"\bup \$|\bdown \$|\bup \d|\bdown \d"]
_F = [re.compile(p, re.I) for p in FORWARD]
_B = [re.compile(p, re.I) for p in BACKWARD]


def orientation(text: str) -> str:
    """'forward', 'backward' or 'neutral'. Ties go to forward: forward cues are rarer and more
    specific ('gold slips, may extend losses' is a forward-looking headline)."""
    f = sum(bool(p.search(text)) for p in _F)
    b = sum(bool(p.search(text)) for p in _B)
    if f == 0 and b == 0:
        return "neutral"
    return "forward" if (f > 0 and f >= b) else "backward"


# ------------------------------------------------------------------ step 1: score
def cmd_score(a):
    from textblob import TextBlob  # imported here so the other steps run without it

    h = pd.read_csv(OUT / "headlines_clean.csv", parse_dates=["date", "trading_date"])
    h["headline"] = h["headline"].astype(str)
    blobs = h["headline"].map(TextBlob)
    h["polarity"] = blobs.map(lambda b: b.sentiment.polarity)          # -1 .. +1
    h["subjectivity"] = blobs.map(lambda b: b.sentiment.subjectivity)  # 0 (factual) .. 1 (opinion)
    h["time_orientation"] = h["headline"].map(orientation)
    h.to_csv(OUT / "headlines_scored.csv", index=False)
    print(f"Scored {len(h):,} headlines (all of them, incl. pre-2011 with no trading_date)")
    print(h["time_orientation"].value_counts(normalize=True).round(3).to_string())

    # Hand-label sample: equal numbers per PREDICTED class so rare classes get enough rows.
    per = a.sample_size // 3
    parts = [g.sample(min(per, len(g)), random_state=42) for _, g in h.groupby("time_orientation")]
    s = (pd.concat(parts)[["date", "headline", "time_orientation"]]
         .rename(columns={"time_orientation": "predicted"})
         .sample(frac=1, random_state=1))
    s["hand_label"] = ""  # type: forward / backward / neutral  (don't look at 'predicted' first!)
    s.to_csv(OUT / "label_sample.csv", index=False)
    print(f"\nWrote {len(s)} rows to outputs/label_sample.csv -> fill 'hand_label' with "
          f"forward / backward / neutral, then run: evaluate")


# ------------------------------------------------------------------ step 2: evaluate
def cmd_evaluate(_):
    s = pd.read_csv(OUT / "label_sample.csv")
    s["hand_label"] = s["hand_label"].astype(str).str.strip().str.lower().replace("nan", "")
    s = s[s["hand_label"] != ""]
    assert len(s), "label_sample.csv has no hand labels yet"
    bad = set(s.hand_label) - {"forward", "backward", "neutral"}
    assert not bad, f"unexpected labels: {bad}"
    n = len(s)
    acc = (s.hand_label == s.predicted).mean()
    print(f"hand-labelled n = {n}   raw accuracy = {acc:.1%}\n")
    print(pd.crosstab(s.hand_label, s.predicted, margins=True), "\n")
    hit = (s.hand_label == s.predicted)
    prec = hit.groupby(s.predicted).mean()
    rec = hit.groupby(s.hand_label).mean()
    print("precision by predicted class:\n", prec.round(3).to_string())
    print("recall by true class:\n", rec.round(3).to_string())
    # The sample is balanced on PREDICTED class, so raw accuracy is not population accuracy.
    # Reweight each predicted class by its share of ALL headlines to estimate the real figure.
    h = pd.read_csv(OUT / "headlines_scored.csv", usecols=["time_orientation"])
    w = h.time_orientation.value_counts(normalize=True)
    pop_acc = float((prec * w.reindex(prec.index)).sum())
    print(f"\nestimated accuracy on ALL headlines (reweighted by class share): {pop_acc:.1%}")
    # 95% CI on raw accuracy
    se = (acc * (1 - acc) / n) ** 0.5
    print(f"raw accuracy 95% CI: {acc - 1.96 * se:.1%} to {acc + 1.96 * se:.1%}")
    pd.DataFrame({"n": [n], "raw_accuracy": [acc], "population_accuracy_est": [pop_acc]}
                 ).to_csv(OUT / "classifier_accuracy.csv", index=False)


# ------------------------------------------------------------------ step 3: merge
def per_trading_day(h: pd.DataFrame) -> pd.DataFrame:
    """One row per trading_date. Weekend/holiday headlines were already rolled forward by Person 1."""
    h = h.dropna(subset=["trading_date"])
    g = h.groupby("trading_date")
    d = pd.DataFrame({
        "n": g.size(),
        "pol_sum": g["polarity"].sum(),
        "subj_sum": g["subjectivity"].sum(),
        "fwd_n": g["time_orientation"].apply(lambda x: (x == "forward").sum()),
        "bwd_n": g["time_orientation"].apply(lambda x: (x == "backward").sum()),
    })
    for lab, short in (("forward", "fwd"), ("backward", "bwd")):
        sub = h[h.time_orientation == lab].groupby("trading_date")["polarity"]
        d[f"{short}_pol_sum"] = sub.sum()
    return d.fillna(0.0)


def rolled(d: pd.DataFrame, calendar: pd.DatetimeIndex, w: int) -> pd.DataFrame:
    """Backward-looking window of w TRADING days ending on day t (inclusive). A headline's
    trading_date is t, so it is allowed to inform the prediction made at t's close (Person 1 rule).
    Pooled (sum/sum) means so busy days count more; NaN -> 0 on no-news windows plus a flag."""
    x = d.reindex(calendar).fillna(0.0)
    r = x.rolling(w, min_periods=1).sum()
    n = r["n"].replace(0, np.nan)
    o = pd.DataFrame(index=calendar)
    o[f"polarity_{w}d"] = r["pol_sum"] / n
    o[f"subjectivity_{w}d"] = r["subj_sum"] / n
    o[f"share_forward_{w}d"] = r["fwd_n"] / n
    o[f"share_backward_{w}d"] = r["bwd_n"] / n
    o[f"polarity_forward_{w}d"] = r["fwd_pol_sum"] / r["fwd_n"].replace(0, np.nan)
    o[f"polarity_backward_{w}d"] = r["bwd_pol_sum"] / r["bwd_n"].replace(0, np.nan)
    o[f"avg_headlines_{w}d"] = r["n"] / w  # diagnostics only; NOT passed to Person 3 (train/test shift)
    return o


def cmd_merge(a):
    h = pd.read_csv(OUT / "headlines_scored.csv", parse_dates=["date", "trading_date"])
    base = pd.read_csv(OUT / "model_base.csv", parse_dates=["date"])
    cal = pd.DatetimeIndex(pd.read_csv(OUT / "prices_clean.csv", parse_dates=["date"])["date"]
                           .sort_values().unique())
    d = per_trading_day(h)
    R = {w: rolled(d, cal, w) for w in WINDOWS}

    # ---- choose the window using TRAIN rows only (never test, never embargo)
    tr = base[base.split == "train"][["date", TARGET]]
    rows = []
    for w, f in R.items():
        m = tr.merge(f, left_on="date", right_index=True)
        for col in (f"polarity_{w}d", f"polarity_forward_{w}d", f"polarity_backward_{w}d"):
            x = m[[col, TARGET]].dropna()
            rows.append({"window": w, "feature": col.replace(f"_{w}d", ""), "n": len(x),
                         "coverage": m[col].notna().mean(),
                         "corr_vs_fwd_ret_5d": x[col].corr(x[TARGET]),
                         "spearman": x[col].corr(x[TARGET], method="spearman"),
                         "avg_headlines_per_day": m[f"avg_headlines_{w}d"].mean()})
    sel = pd.DataFrame(rows)
    sel.to_csv(OUT / "window_selection.csv", index=False)
    print(sel.round(4).to_string(index=False))
    score = sel.assign(a=sel.corr_vs_fwd_ret_5d.abs() * sel.coverage).groupby("window").a.mean()
    chosen = a.window or int(score.idxmax())
    print(f"\n|corr| x coverage by window:\n{score.round(4).to_string()}")
    print(f"\nChosen window: {chosen} trading day(s)" + ("  (manual override)" if a.window else "  (automatic)"))
    print("Caution: correlations this small can be noise (n~1300, 95% noise band ~ +/-0.055). If the "
          "windows are indistinguishable, justify on coverage/stability instead and say so in the report.")

    # ---- assemble hand-off table: same rows & split as model_base, news features for chosen window
    f = R[chosen].drop(columns=f"avg_headlines_{chosen}d")
    news_cols = list(f.columns)
    full = base.merge(f, left_on="date", right_index=True, how="left")
    full[f"has_news_{chosen}d"] = (R[chosen][f"avg_headlines_{chosen}d"].reindex(full.date).values > 0).astype(int)
    full[news_cols] = full[news_cols].fillna(0.0)  # no news in window => neutral 0, flagged by has_news
    assert len(full) == len(base) and full.date.is_unique
    assert full[news_cols].notna().all().all()
    full.to_csv(OUT / "features_full.csv", index=False)
    print(f"\nWrote outputs/features_full.csv  shape={full.shape}  window={chosen}d")
    print("news columns:", news_cols + [f"has_news_{chosen}d"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score"); s.add_argument("--sample-size", type=int, default=150)
    sub.add_parser("evaluate")
    m = sub.add_parser("merge"); m.add_argument("--window", type=int, choices=WINDOWS)
    a = p.parse_args()
    {"score": cmd_score, "evaluate": cmd_evaluate, "merge": cmd_merge}[a.cmd](a)
