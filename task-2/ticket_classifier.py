# -*- coding: utf-8 -*-
"""
ticket_classifier.py  --  NLP pipeline for support ticket classification & prioritization.
Run:  python ticket_classifier.py
"""

import os, re, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)
from sklearn.preprocessing import LabelEncoder
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

warnings.filterwarnings("ignore")

# ── NLTK data ──────────────────────────────────────────────────────────────────
for pkg in ["stopwords", "punkt"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}" if pkg == "punkt" else f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "support_tickets.csv")
CHART_DIR = os.path.join(BASE_DIR, "charts")
os.makedirs(CHART_DIR, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────────
PALETTE  = ["#6C63FF", "#FF6584", "#43B89C", "#FFB347", "#5BC0EB"]
BG_DARK  = "#0F0F1A"
BG_CARD  = "#1A1A2E"
FG_TEXT  = "#E8E8F0"
GRID_CLR = "#2A2A40"

plt.rcParams.update({
    "figure.facecolor": BG_DARK, "axes.facecolor": BG_CARD,
    "axes.edgecolor": GRID_CLR, "axes.labelcolor": FG_TEXT,
    "text.color": FG_TEXT, "xtick.color": FG_TEXT, "ytick.color": FG_TEXT,
    "grid.color": GRID_CLR, "font.family": "DejaVu Sans", "font.size": 10,
})

def save(fig, name):
    fig.savefig(os.path.join(CHART_DIR, name), dpi=150,
                bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    print(f"   Saved  {name}")

print("\n" + "="*60)
print("  TICKET CLASSIFICATION SYSTEM  --  FutureInterns Task-2")
print("="*60)

# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD & CLEAN
# ══════════════════════════════════════════════════════════════════════════════
df = pd.read_csv(DATA_PATH)
print(f"\n[DATA] Loaded {len(df):,} tickets")
df.drop_duplicates(subset=["ticket_text"], inplace=True)
df.dropna(subset=["ticket_text", "category", "priority"], inplace=True)
print(f"[DATA] After cleaning: {len(df):,} tickets remain")

# ══════════════════════════════════════════════════════════════════════════════
# 2. TEXT PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════
STOP_WORDS = set(stopwords.words("english"))
stemmer    = PorterStemmer()

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [stemmer.stem(w) for w in text.split() if w not in STOP_WORDS and len(w) > 2]
    return " ".join(tokens)

df["clean_text"] = df["ticket_text"].apply(preprocess)
print(f"[NLP]  Text preprocessing done")

# ══════════════════════════════════════════════════════════════════════════════
# 3. ENCODE LABELS
# ══════════════════════════════════════════════════════════════════════════════
le_cat  = LabelEncoder()
le_pri  = LabelEncoder()
df["cat_label"] = le_cat.fit_transform(df["category"])
df["pri_label"] = le_pri.fit_transform(df["priority"])

CAT_NAMES = le_cat.classes_.tolist()
PRI_NAMES = le_pri.classes_.tolist()
print(f"[ENC]  Categories : {CAT_NAMES}")
print(f"[ENC]  Priorities : {PRI_NAMES}")

# ══════════════════════════════════════════════════════════════════════════════
# 4. TRAIN / TEST SPLIT
# ══════════════════════════════════════════════════════════════════════════════
X = df["clean_text"]
y_cat = df["cat_label"]
y_pri = df["pri_label"]

X_tr, X_te, yc_tr, yc_te, yp_tr, yp_te = train_test_split(
    X, y_cat, y_pri, test_size=0.2, random_state=42, stratify=y_cat
)
print(f"\n[SPLIT] Train: {len(X_tr):,}  |  Test: {len(X_te):,}")

# ══════════════════════════════════════════════════════════════════════════════
# 5. MODEL TRAINING -- CATEGORY CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════
print("\n[TRAIN] Category classifiers ...")

cat_models = {
    "Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1,2))),
        ("clf",   LogisticRegression(max_iter=500, C=1.0, random_state=42)),
    ]),
    "Naive Bayes": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1,2))),
        ("clf",   MultinomialNB(alpha=0.1)),
    ]),
    "Random Forest": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1,2))),
        ("clf",   RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
    ]),
}

cat_results = {}
for name, pipe in cat_models.items():
    pipe.fit(X_tr, yc_tr)
    preds = pipe.predict(X_te)
    acc   = accuracy_score(yc_te, preds)
    f1    = f1_score(yc_te, preds, average="weighted")
    cat_results[name] = {"pipe": pipe, "preds": preds, "acc": acc, "f1": f1}
    print(f"   {name:<22}  Acc={acc:.3f}   F1={f1:.3f}")

best_cat_name = max(cat_results, key=lambda k: cat_results[k]["f1"])
best_cat_pipe = cat_results[best_cat_name]["pipe"]
best_cat_pred = cat_results[best_cat_name]["preds"]
print(f"\n[BEST] Category model: {best_cat_name}  (F1={cat_results[best_cat_name]['f1']:.3f})")

# ══════════════════════════════════════════════════════════════════════════════
# 6. MODEL TRAINING -- PRIORITY CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════
print("\n[TRAIN] Priority classifiers ...")

pri_models = {
    "Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1,2))),
        ("clf",   LogisticRegression(max_iter=500, C=1.0, random_state=42)),
    ]),
    "Naive Bayes": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1,2))),
        ("clf",   MultinomialNB(alpha=0.1)),
    ]),
    "Random Forest": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1,2))),
        ("clf",   RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
    ]),
}

pri_results = {}
for name, pipe in pri_models.items():
    pipe.fit(X_tr, yp_tr)
    preds = pipe.predict(X_te)
    acc   = accuracy_score(yp_te, preds)
    f1    = f1_score(yp_te, preds, average="weighted")
    pri_results[name] = {"pipe": pipe, "preds": preds, "acc": acc, "f1": f1}
    print(f"   {name:<22}  Acc={acc:.3f}   F1={f1:.3f}")

best_pri_name = max(pri_results, key=lambda k: pri_results[k]["f1"])
best_pri_pipe = pri_results[best_pri_name]["pipe"]
best_pri_pred = pri_results[best_pri_name]["preds"]
print(f"\n[BEST] Priority model: {best_pri_name}  (F1={pri_results[best_pri_name]['f1']:.3f})")

# ══════════════════════════════════════════════════════════════════════════════
# 7. DEMO PREDICTIONS
# ══════════════════════════════════════════════════════════════════════════════
demo_tickets = [
    "I was charged twice this month and need an immediate refund.",
    "The app keeps crashing when I try to upload a PDF file.",
    "Can you add dark mode to the mobile app?",
    "I forgot my password and reset email is not arriving.",
    "What are your support hours and response time SLAs?",
]

print("\n" + "-"*60)
print("  DEMO PREDICTIONS")
print("-"*60)
for t in demo_tickets:
    clean  = preprocess(t)
    cat_id = best_cat_pipe.predict([clean])[0]
    pri_id = best_pri_pipe.predict([clean])[0]
    print(f"  Ticket  : {t[:60]}...")
    print(f"  -> Category: {le_cat.inverse_transform([cat_id])[0]:<18}  Priority: {le_pri.inverse_transform([pri_id])[0]}")
    print()

# ══════════════════════════════════════════════════════════════════════════════
# 8. VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════════

# -- Chart 1: Ticket distribution by category --
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
cat_counts = df["category"].value_counts()
axes[0].barh(cat_counts.index, cat_counts.values,
             color=[PALETTE[i % len(PALETTE)] for i in range(len(cat_counts))])
axes[0].set_title("Tickets by Category", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Count")
axes[0].grid(axis="x", linestyle="--", alpha=0.4)
for i, v in enumerate(cat_counts.values):
    axes[0].text(v + 5, i, str(v), va="center", fontsize=9)

pri_counts = df["priority"].value_counts().reindex(["High", "Medium", "Low"])
colors_pri = ["#FF6584", "#FFB347", "#43B89C"]
axes[1].bar(pri_counts.index, pri_counts.values, color=colors_pri, alpha=0.85)
axes[1].set_title("Tickets by Priority", fontsize=13, fontweight="bold")
axes[1].set_ylabel("Count")
axes[1].grid(axis="y", linestyle="--", alpha=0.4)
for i, v in enumerate(pri_counts.values):
    axes[1].text(i, v + 5, str(v), ha="center", fontsize=10, fontweight="bold")

fig.suptitle("Support Ticket Overview", fontsize=15, fontweight="bold")
fig.tight_layout()
save(fig, "01_ticket_distribution.png")

# -- Chart 2: Category model comparison --
model_names = list(cat_results.keys())
accs = [cat_results[m]["acc"] for m in model_names]
f1s  = [cat_results[m]["f1"]  for m in model_names]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, vals, label, color in zip(axes, [accs, f1s], ["Accuracy", "F1 Score (Weighted)"], PALETTE):
    bars = ax.barh(model_names, vals, color=color, alpha=0.85)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel(label)
    ax.set_title(f"Category Model -- {label}", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=9)
fig.suptitle("Category Classification -- Model Comparison", fontsize=14, fontweight="bold")
fig.tight_layout()
save(fig, "02_category_model_comparison.png")

# -- Chart 3: Priority model comparison --
pmodel_names = list(pri_results.keys())
paccs = [pri_results[m]["acc"] for m in pmodel_names]
pf1s  = [pri_results[m]["f1"]  for m in pmodel_names]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, vals, label, color in zip(axes, [paccs, pf1s], ["Accuracy", "F1 Score (Weighted)"], PALETTE[1:]):
    bars = ax.barh(pmodel_names, vals, color=color, alpha=0.85)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel(label)
    ax.set_title(f"Priority Model -- {label}", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=9)
fig.suptitle("Priority Classification -- Model Comparison", fontsize=14, fontweight="bold")
fig.tight_layout()
save(fig, "03_priority_model_comparison.png")

# -- Chart 4: Confusion matrix -- Category --
cm_cat = confusion_matrix(yc_te, best_cat_pred)
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(cm_cat, cmap="plasma", aspect="auto")
ax.set_xticks(range(len(CAT_NAMES))); ax.set_xticklabels(CAT_NAMES, rotation=30, ha="right")
ax.set_yticks(range(len(CAT_NAMES))); ax.set_yticklabels(CAT_NAMES)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix -- Category ({best_cat_name})", fontsize=13, fontweight="bold")
for r in range(len(CAT_NAMES)):
    for c in range(len(CAT_NAMES)):
        ax.text(c, r, cm_cat[r, c], ha="center", va="center",
                color="white", fontsize=11, fontweight="bold")
plt.colorbar(im, ax=ax)
fig.tight_layout()
save(fig, "04_confusion_matrix_category.png")

# -- Chart 5: Confusion matrix -- Priority --
cm_pri = confusion_matrix(yp_te, best_pri_pred)
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cm_pri, cmap="plasma", aspect="auto")
ax.set_xticks(range(len(PRI_NAMES))); ax.set_xticklabels(PRI_NAMES)
ax.set_yticks(range(len(PRI_NAMES))); ax.set_yticklabels(PRI_NAMES)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix -- Priority ({best_pri_name})", fontsize=13, fontweight="bold")
for r in range(len(PRI_NAMES)):
    for c in range(len(PRI_NAMES)):
        ax.text(c, r, cm_pri[r, c], ha="center", va="center",
                color="white", fontsize=12, fontweight="bold")
plt.colorbar(im, ax=ax)
fig.tight_layout()
save(fig, "05_confusion_matrix_priority.png")

# -- Chart 6: Per-class F1 scores (category) --
report = classification_report(yc_te, best_cat_pred, target_names=CAT_NAMES, output_dict=True)
f1_per_class = {c: report[c]["f1-score"] for c in CAT_NAMES}

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(f1_per_class.keys(), f1_per_class.values(),
              color=[PALETTE[i % len(PALETTE)] for i in range(len(f1_per_class))], alpha=0.85)
ax.set_ylim(0, 1.1)
ax.set_ylabel("F1 Score")
ax.set_title("Per-Class F1 Score -- Category Classification", fontsize=13, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.4)
for bar, val in zip(bars, f1_per_class.values()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f"{val:.2f}", ha="center", fontsize=10, fontweight="bold")
fig.tight_layout()
save(fig, "06_perclass_f1_category.png")

# -- Chart 7: Per-class F1 scores (priority) --
rep_pri = classification_report(yp_te, best_pri_pred, target_names=PRI_NAMES, output_dict=True)
f1_pri  = {c: rep_pri[c]["f1-score"] for c in PRI_NAMES}

fig, ax = plt.subplots(figsize=(8, 5))
colors_p = {"High": "#FF6584", "Low": "#43B89C", "Medium": "#FFB347"}
bars = ax.bar(f1_pri.keys(), f1_pri.values(),
              color=[colors_p.get(k, PALETTE[0]) for k in f1_pri], alpha=0.85)
ax.set_ylim(0, 1.1)
ax.set_ylabel("F1 Score")
ax.set_title("Per-Class F1 Score -- Priority Classification", fontsize=13, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.4)
for bar, val in zip(bars, f1_pri.values()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f"{val:.2f}", ha="center", fontsize=11, fontweight="bold")
fig.tight_layout()
save(fig, "07_perclass_f1_priority.png")

# -- Chart 8: TF-IDF top terms per category --
best_tfidf = best_cat_pipe.named_steps["tfidf"]
best_clf   = best_cat_pipe.named_steps["clf"]
feature_names = best_tfidf.get_feature_names_out()

if hasattr(best_clf, "coef_"):
    fig, axes = plt.subplots(1, len(CAT_NAMES), figsize=(18, 5))
    for idx, (cat, ax) in enumerate(zip(CAT_NAMES, axes)):
        coefs = best_clf.coef_[idx]
        top_n = 8
        top_idx = coefs.argsort()[-top_n:]
        top_terms = feature_names[top_idx]
        top_vals  = coefs[top_idx]
        ax.barh(top_terms, top_vals, color=PALETTE[idx % len(PALETTE)], alpha=0.85)
        ax.set_title(cat, fontsize=10, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        ax.tick_params(labelsize=8)
    fig.suptitle("Top TF-IDF Terms per Category (Logistic Regression Coefficients)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, "08_top_tfidf_terms.png")

# -- Chart 9: Dashboard summary --
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

cat_acc_best = cat_results[best_cat_name]["acc"]
pri_acc_best = pri_results[best_pri_name]["acc"]
cat_f1_best  = cat_results[best_cat_name]["f1"]
pri_f1_best  = pri_results[best_pri_name]["f1"]

fig = plt.figure(figsize=(16, 8), facecolor=BG_DARK)
outer = GridSpec(1, 2, figure=fig, width_ratios=[1.6, 1], wspace=0.3)

# Left: stacked bar of category x priority
left_gs = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], hspace=0.5)

ax_cb = fig.add_subplot(left_gs[0, 0]); ax_cb.set_facecolor(BG_CARD)
cat_pri = df.groupby(["category", "priority"]).size().unstack(fill_value=0)
for pri_col, color in zip(["High","Medium","Low"], ["#FF6584","#FFB347","#43B89C"]):
    if pri_col in cat_pri.columns:
        ax_cb.bar(cat_pri.index, cat_pri[pri_col], label=pri_col,
                  color=color, alpha=0.85, bottom=cat_pri.get("High", 0) if pri_col == "Medium" else
                  (cat_pri.get("High",0)+cat_pri.get("Medium",0) if pri_col=="Low" else 0))
ax_cb.set_title("Tickets by Category & Priority", fontsize=11, fontweight="bold")
ax_cb.set_ylabel("Count"); ax_cb.legend(frameon=False, fontsize=8)
ax_cb.tick_params(axis="x", rotation=20, labelsize=8)
ax_cb.grid(axis="y", linestyle="--", alpha=0.3)

ax_ch = fig.add_subplot(left_gs[1, 0]); ax_ch.set_facecolor(BG_CARD)
monthly = df.copy()
monthly["month"] = pd.to_datetime(monthly["created_at"]).dt.to_period("M")
monthly_counts = monthly.groupby("month").size()
ax_ch.fill_between(range(len(monthly_counts)), monthly_counts.values, alpha=0.2, color=PALETTE[0])
ax_ch.plot(range(len(monthly_counts)), monthly_counts.values, color=PALETTE[0], linewidth=2)
ax_ch.set_title("Monthly Ticket Volume", fontsize=11, fontweight="bold")
ax_ch.set_ylabel("Tickets"); ax_ch.grid(linestyle="--", alpha=0.3)
ax_ch.set_xticks(range(0, len(monthly_counts), 3))
ax_ch.set_xticklabels([str(m) for m in monthly_counts.index[::3]], rotation=30, fontsize=7)

# Right: KPI cards
kpi_gs = GridSpecFromSubplotSpec(3, 2, subplot_spec=outer[0, 1], hspace=0.6, wspace=0.4)
kpis = [
    ("Total Tickets",    f"{len(df):,}",         PALETTE[0]),
    ("Categories",       str(len(CAT_NAMES)),     PALETTE[1]),
    ("Category Acc.",    f"{cat_acc_best:.1%}",   PALETTE[2]),
    ("Priority Acc.",    f"{pri_acc_best:.1%}",   PALETTE[3]),
    ("Category F1",      f"{cat_f1_best:.3f}",    PALETTE[4]),
    ("Priority F1",      f"{pri_f1_best:.3f}",    PALETTE[0]),
]
for idx, (label, value, color) in enumerate(kpis):
    r, c = divmod(idx, 2)
    ax_k = fig.add_subplot(kpi_gs[r, c]); ax_k.set_facecolor(BG_CARD)
    ax_k.set_xticks([]); ax_k.set_yticks([])
    for spine in ax_k.spines.values():
        spine.set_edgecolor(color); spine.set_linewidth(2)
    ax_k.text(0.5, 0.60, value, transform=ax_k.transAxes,
              ha="center", va="center", fontsize=14, fontweight="bold", color=color)
    ax_k.text(0.5, 0.22, label, transform=ax_k.transAxes,
              ha="center", va="center", fontsize=8, color=FG_TEXT, alpha=0.8)

fig.suptitle("Support Ticket Classification Dashboard  |  FutureInterns Task-2",
             fontsize=14, fontweight="bold")
save(fig, "09_dashboard.png")

# ══════════════════════════════════════════════════════════════════════════════
# 9. FINAL REPORT
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  RESULTS SUMMARY")
print("="*60)
print(f"  Total tickets        : {len(df):,}")
print(f"  Categories           : {', '.join(CAT_NAMES)}")
print(f"  Priority levels      : {', '.join(PRI_NAMES)}")
print(f"\n  Best Category Model  : {best_cat_name}")
print(f"    Accuracy = {cat_acc_best:.3f}   F1 = {cat_f1_best:.3f}")
print(f"\n  Best Priority Model  : {best_pri_name}")
print(f"    Accuracy = {pri_acc_best:.3f}   F1 = {pri_f1_best:.3f}")
print(f"\n  Charts saved to      : {CHART_DIR}")
print("="*60 + "\n")
