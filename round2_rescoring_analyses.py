"""
Round-2 re-scoring analyses for "Detecting AI-Generated and AI-Obfuscated Text in Kazakh".

Runs on CPU in ~2 minutes from the root of the public repository
(https://github.com/hardkazakh/kazakh-ai-text-detection). No retraining of transformers.

    python round2_rescoring_analyses.py --repo . --out results_r3

Analyses (reviewer comment in brackets):
  A. Source-controlled (within-task) evaluation                 [R2#1, R6#9]
  B. Task-identity-only classifier (upper bound of task cue)    [R2#1, R6#9]
  C. Cross-split content-linkage audit (word 3-gram containment) [R2#5]
  D. Bin-width sensitivity of the length-matched evaluation      [R6#11]
  E. TF-IDF baseline sensitivity grid (C, min_df, feature caps)  [R6#6]
  F. Unicode-normalisation and deduplication audit              [R6#5]
  G. Power of the McNemar and Wilcoxon comparisons              [R6#8]
  H. Exact vs chi-square McNemar for the paired experiment      [R2#2, R8#2]

Assumes: results/predictions/preds_*.csv are row-aligned with data/cleaned/test_cleaned.json
(the script asserts this), and data/raw/{train,dev,test}_set.json are the pre-cleaning files.
"""
import argparse
import json
import re
import unicodedata as ud
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

MODELS = {  # display name -> prediction-file stem
    "mDeBERTa-v3": "mDeBERTa-v3_base",
    "XLM-R": "XLM-R_base",
    "mBERT": "mBERT_cased",
    "DistilmBERT": "DistilmBERT",
    "TF-IDF": "TF-IDF_+_LogReg",
}
SEED = 42


def load_split(repo, name):
    df = pd.DataFrame(json.load(open(repo / f"data/cleaned/{name}_cleaned.json", encoding="utf-8")))
    df["label"] = df["label"].astype(int)
    df["n_words"] = df["text"].str.split().str.len()
    return df


def macro(y, p):
    return f1_score(y, p, average="macro")


def word_ngrams(text, k):
    w = re.findall(r"\w+", text.lower())
    return set(" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", default="results_r3")
    args = ap.parse_args()
    repo, out = Path(args.repo), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tr, dv, te = (load_split(repo, s) for s in ("train", "dev", "test"))
    preds = {}
    for name, stem in MODELS.items():
        p = pd.read_csv(repo / f"results/predictions/preds_{stem}.csv")
        assert (p.y_true.values == te.label.values).all(), f"{name}: predictions not row-aligned"
        preds[name] = p.y_pred.values

    # ---------- A. within-task (source-controlled) binary evaluation ----------
    # Only Conversion, Summary and Reading contain BOTH human and AI-generated documents,
    # so restricting to one task holds the source task fixed and leaves authorship as the
    # only label difference. Three-way predictions are mapped to human (0) vs machine (1,2).
    rows = []
    for task in ["Conversion", "Summary", "Reading", "ALL three tasks"]:
        m = te.source.isin(["Conversion", "Summary", "Reading"]).values if task.startswith("ALL") \
            else (te.source == task).values
        yt = (te.label.values[m] > 0).astype(int)
        for name in MODELS:
            yp = (preds[name][m] > 0).astype(int)
            rows.append({"task": task, "n": int(m.sum()), "model": name,
                         "binary_macro_f1": round(macro(yt, yp), 4),
                         "recall_machine": round((yp[yt == 1] == 1).mean(), 4),
                         "recall_human": round((yp[yt == 0] == 0).mean(), 4)})
    A = pd.DataFrame(rows)
    A.to_csv(out / "A_within_task.csv", index=False)
    print("\nA. Within-task binary macro-F1\n", A.pivot(index="model", columns="task", values="binary_macro_f1"))

    # ---------- B. task-identity-only classifier ----------
    majority = tr.groupby("source").label.agg(lambda s: s.value_counts().idxmax()).to_dict()
    yo = te.source.map(majority).values
    print(f"\nB. Task-identity-only classifier: macro-F1 {macro(te.label, yo):.4f}, "
          f"accuracy {accuracy_score(te.label, yo):.4f}  (mapping {majority})")

    # ---------- C. cross-split content linkage (containment, not Jaccard) ----------
    # Jaccard under-counts a short summary that reuses part of a long passage; containment
    # (share of the TEST document's 3-grams found in one train/dev document) does not.
    ref = pd.concat([tr, dv], ignore_index=True)
    ref_sh = [word_ngrams(t, 3) for t in ref.text]
    inv = defaultdict(set)
    for i, s in enumerate(ref_sh):
        for g in s:
            inv[g].add(i)
    best_c, best_j = [], []
    for t in te.text:
        s = word_ngrams(t, 3)
        cnt = defaultdict(int)
        for g in s:
            for j in inv[g]:
                cnt[j] += 1
        if cnt:
            j, c = max(cnt.items(), key=lambda x: x[1])
            best_c.append(c / len(s)); best_j.append(j)
        else:
            best_c.append(0.0); best_j.append(-1)
    te["max_containment"] = best_c
    te["linked_label"] = [ref.label[j] if j >= 0 else -1 for j in best_j]
    rowsC = []
    for th in (0.2, 0.3, 0.5):
        linked = te.max_containment >= th
        r = {"threshold": th, "n_linked": int(linked.sum()),
             "n_linked_cross_label": int((linked & (te.linked_label != te.label)).sum())}
        for name in MODELS:
            r[f"{name}_F1_without_linked"] = round(macro(te.label[~linked], preds[name][~linked]), 4)
        rowsC.append(r)
    C = pd.DataFrame(rowsC)
    C.to_csv(out / "C_content_linkage.csv", index=False)
    print("\nC. Content linkage (test vs train+dev)\n", C.T)
    print(te.groupby(["source", "label"]).max_containment.describe()[["50%", "max"]].round(3))

    # ---------- D. bin-width sensitivity of the length-matched subset ----------
    lo = LogisticRegression(class_weight="balanced", max_iter=1000).fit(tr[["n_words"]], tr.label)
    P = dict(preds, WordCountOnly=lo.predict(te[["n_words"]]))

    def matched(width, rng):
        keep = []
        for _, g in te.groupby((te.n_words // width).astype(int)):
            c = g.label.value_counts()
            if len(c) < 3:
                continue
            k = int(c.min())
            for cl in range(3):
                keep += rng.choice(g.index[g.label == cl].to_numpy(), size=k, replace=False).tolist()
        return np.array(sorted(keep))

    rowsD = []
    for width in (2, 3, 5, 10, 15):
        scores = {k: [] for k in P}
        for d in range(20):  # 20 random draws per width; draw 0 uses seed 42 as in the paper
            idx = matched(width, np.random.default_rng(SEED + d))
            for k in P:
                scores[k].append(macro(te.label[idx], P[k][idx]))
        r = {"bin_width": width, "n": len(idx)}
        r.update({k: f"{np.mean(v):.3f} ± {np.std(v):.3f}" for k, v in scores.items()})
        rowsD.append(r)
    D = pd.DataFrame(rowsD)
    D.to_csv(out / "D_bin_width_sensitivity.csv", index=False)
    print("\nD. Length-matched macro-F1 (mean ± SD over 20 draws)\n", D.to_string(index=False))

    # ---------- E. TF-IDF sensitivity grid ----------
    rowsE = []
    for min_df, wcap, ccap, Cs in [(1, 10000, 20000, [0.25, 0.5, 1, 2, 5]),
                                   (3, 10000, 20000, [0.25, 0.5, 1, 2, 5]),
                                   (5, 10000, 20000, [0.25, 0.5, 1, 2, 5]),
                                   (3, 5000, 10000, [2, 5]),
                                   (3, 20000, 40000, [2, 5])]:
        w = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, sublinear_tf=True, max_features=wcap)
        c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=min_df, sublinear_tf=True,
                            max_features=ccap)
        Xtr = hstack([w.fit_transform(tr.text), c.fit_transform(tr.text)]).tocsr()
        Xdv = hstack([w.transform(dv.text), c.transform(dv.text)]).tocsr()
        Xte = hstack([w.transform(te.text), c.transform(te.text)]).tocsr()
        for Cval in Cs:
            m = LogisticRegression(C=Cval, class_weight="balanced", max_iter=2000).fit(Xtr, tr.label)
            rowsE.append({"min_df": min_df, "word_cap": wcap, "char_cap": ccap, "C": Cval,
                          "dev_macro_f1": round(macro(dv.label, m.predict(Xdv)), 4),
                          "test_macro_f1": round(macro(te.label, m.predict(Xte)), 4)})
    E = pd.DataFrame(rowsE)
    E.to_csv(out / "E_tfidf_grid.csv", index=False)
    print("\nE. TF-IDF grid\n", E.to_string(index=False))

    # ---------- F. normalisation / deduplication audit ----------
    raw = pd.concat([pd.DataFrame(json.load(open(repo / f"data/raw/{s}_set.json", encoding="utf-8")))
                     for s in ("train", "dev", "test")], ignore_index=True)
    clean = pd.concat([tr, dv, te], ignore_index=True)
    kz = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
    key = lambda t: "".join(ch for ch in ud.normalize("NFC", str(t)).lower() if ch.isalnum())
    raw["key"] = raw.text.map(key)
    groups = {k: g.text.tolist() for k, g in raw.groupby("key")}
    changed = sum(
        Counter(ch for ch in max(groups[key(t)], key=len) if ch in kz) != Counter(ch for ch in t if ch in kz)
        for t in clean.text)
    print(f"\nF. raw rows {len(raw)}, NFC-changed raw texts "
          f"{sum(ud.normalize('NFC', str(t)) != str(t) for t in raw.text)}, "
          f"cleaned docs whose Kazakh-letter counts changed {changed}, "
          f"dedup keys merging non-identical raw strings {sum(len(set(v)) > 1 for v in groups.values())}")
    mixed = re.compile(r"(?=\w*[Ѐ-ӿ])(?=\w*[əihӊҥ])\w+")  # Latin look-alikes inside Cyrillic words
    clean["n_mixed"] = clean.text.map(lambda t: len(mixed.findall(t)))
    print("   docs with Latin look-alike letters inside Cyrillic words, by class:",
          clean.groupby("label").n_mixed.agg(lambda s: int((s > 0).sum())).to_dict())

    # ---------- G. power ----------
    print("\nG. McNemar: smallest discordant split reaching significance (exact binomial)")
    for n_disc in (77, 82, 91):
        for alpha in (0.05, 0.005):
            k = next(k for k in range(n_disc // 2, n_disc + 1) if 2 * stats.binom.sf(k - 1, n_disc, 0.5) < alpha)
            print(f"   discordant={n_disc} alpha={alpha}: {k}/{n_disc - k} -> accuracy gap "
                  f"{(2 * k - n_disc) / len(te) * 100:.2f} pp")
    seeds = pd.read_csv(repo / "results/revision_1/results_r2_seeds/per_seed_scores_extended.csv")
    wide = seeds.pivot(index="seed", columns="model", values="macro_f1")
    diff = (wide["mDeBERTa-v3 (base)"] - wide["XLM-R (base)"]).dropna()
    diff = diff[wide.loc[diff.index, "XLM-R (base)"] > 0.3]  # drop the degenerate run
    sd = diff.std(ddof=1)
    rng = np.random.default_rng(SEED)
    print(f"   Wilcoxon, paired-difference SD (9 non-degenerate seeds) = {sd:.4f}")
    for eff in (0.01, 0.02, 0.03, 0.04, 0.05):
        pw = np.mean([stats.wilcoxon(rng.normal(eff, sd, 10)).pvalue < 0.05 for _ in range(4000)])
        print(f"   n=10 seeds, true mean difference {eff:.2f}: power {pw:.2f}")

    # ---------- H. McNemar for the paired paraphrase arms ----------
    print("\nH. Paired-paraphrase McNemar")
    for arm, b, c in (("human", 0, 167), ("AI-generated", 27, 35)):
        n = b + c
        exact = min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5))
        cc = stats.chi2.sf((abs(b - c) - 1) ** 2 / n, 1)
        print(f"   {arm}: n01={b}, n10={c}: exact p = {exact:.3g}; continuity-corrected chi2 p = {cc:.3g}")
    print("   evasion among initially flagged AI-arm texts: 27/196 =", round(27 / 196, 4))


if __name__ == "__main__":
    main()
