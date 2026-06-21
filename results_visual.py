"""
results_visual.py
=================
Generates:
  1.  model_comparison_tables.tex   — three LaTeX tables (overall, delta, per-category)
  2.  fig_overall_scores.png        — grouped bar: overall / rel-score / cat-acc by model+KR
  3.  fig_comet_delta.png           — diverging bar: COMET − Baseline per model
  4.  fig_category_heatmap.png      — heatmap of avg overall score per model × category
  5.  fig_category_bars.png         — per-category grouped bars across models
  6.  fig_mappings_per_image.png    — avg mappings/image by model+KR

All output goes to the directory containing this script.
"""

import os, math
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ─── paths ────────────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

FILES = [
    ("claude_qwen2_baseline_kr_results.csv",    "Qwen2",    "Baseline"),
    ("claude_qwen2_comet_kr_results.csv",        "Qwen2",    "COMET"),
    ("claude_qwen3_baseline_kr_results.csv",    "Qwen3",    "Baseline"),
    ("claude_qwen3_comet_kr_results.csv",        "Qwen3",    "COMET"),
    ("claude_pixtral_baseline_kr_results.csv",  "Pixtral",  "Baseline"),
    ("claude_pixtral_comet_kr_results.csv",      "Pixtral",  "COMET"),
    ("claude_maverick_baseline_kr_results.csv", "Maverick", "Baseline"),
    ("claude_maverick_comet_kr_results.csv",     "Maverick", "COMET"),
]

CATS = ['Always_Has_Been','Distracted_Boyfriend','Epic_Handshake','Grus_Plan',
        'Is_This_A_Pigeon','Left_Exit_12','Running_Away_Balloon','Woman_Yelling_At_Cat']
CAT_LABELS = ['Always\nHas Been','Distracted\nBF','Epic\nHandshake',"Gru's\nPlan",
              'Is This\na Pigeon','Left\nExit 12','Running Away\nBalloon','Woman\nYelling at Cat']
MODELS = ['Qwen2', 'Qwen3', 'Pixtral', 'Maverick']
COND_COLORS = {'Baseline': '#2E75B6', 'COMET': '#ED7D31'}
MODEL_COLORS = ['#2E75B6', '#70AD47', '#ED7D31', '#7030A0']

# ─── load & aggregate ─────────────────────────────────────────────────────────
def load_all():
    summary_rows, cat_rows = [], []
    for fname, model, cond in FILES:
        df = pd.read_csv(os.path.join(HERE, fname))
        per_img = df.groupby('image_path').agg(
            overall=('overall_mapping_score', 'first'),
            rel=('relationship_score', 'mean'),
            cat_acc=('is_classification_correct', 'mean'),
            n_map=('text_label', 'count'),
            category=('category', 'first'),
        )
        summary_rows.append({
            'Model': model, 'Condition': cond,
            'Overall':   round(per_img['overall'].mean(), 3),
            'Rel Score': round(per_img['rel'].mean(), 3),
            'Cat Acc':   round(per_img['cat_acc'].mean() * 100, 2),
            'Maps/Img':  round(per_img['n_map'].mean(), 3),
        })
        row = {'Model': model, 'Condition': cond}
        for cat in CATS:
            sub = per_img[per_img['category'] == cat]
            row[cat] = round(sub['overall'].mean(), 3) if len(sub) else None
        cat_rows.append(row)
    return pd.DataFrame(summary_rows), pd.DataFrame(cat_rows)


# ─── LaTeX tables ─────────────────────────────────────────────────────────────
def make_latex(summary_df, cat_df):
    def b(val, col):
        best = summary_df[col].max()
        s = f"{val:.2f}"
        return f"\\textbf{{{s}}}" if val == best else s

    # Table 1: overall summary
    t1 = [r"""\begin{table}[ht]
\centering
\caption{Rule-based evaluation scores across all models and KR conditions (262 images each).
  \textit{Overall} = avg overall mapping score (1--5);
  \textit{Rel.\ Score} = avg relationship phrase quality (1--5);
  \textit{Cat.\ Acc.} = category classification accuracy (\%);
  \textit{Maps/Img} = avg number of mappings per image.
  Bold indicates the best score in each column.}
\label{tab:model_comparison}
\small
\begin{tabular}{llcccc}
\toprule
\textbf{Model} & \textbf{KR} & \textbf{Overall} & \textbf{Rel.\ Score} & \textbf{Cat.\ Acc.\ (\%)} & \textbf{Maps/Img} \\
\midrule"""]
    prev = None
    for _, r in summary_df.iterrows():
        if prev and r['Model'] != prev:
            t1.append(r'\addlinespace[3pt]')
        prev = r['Model']
        t1.append(
            f"{r['Model']} & {r['Condition']} & "
            f"{b(r['Overall'],'Overall')} & "
            f"{b(r['Rel Score'],'Rel Score')} & "
            f"{b(r['Cat Acc'],'Cat Acc')} & "
            f"{b(r['Maps/Img'],'Maps/Img')} \\\\"
        )
    t1.append("\\bottomrule\n\\end{tabular}\n\\end{table}")

    # Table 2: COMET delta
    t2 = [r"""\begin{table}[ht]
\centering
\caption{COMET vs.\ Baseline delta ($\Delta = \text{COMET} - \text{Baseline}$).
  \textcolor{ForestGreen}{Green} = improvement; \textcolor{BrickRed}{red} = regression.}
\label{tab:comet_delta}
\small
\begin{tabular}{lccc}
\toprule
\textbf{Model} & \textbf{$\Delta$ Overall} & \textbf{$\Delta$ Rel.\ Score} & \textbf{$\Delta$ Cat.\ Acc.\ (\%)} \\
\midrule"""]
    idx = summary_df.set_index(['Model', 'Condition'])
    for model in MODELS:
        brow, crow = idx.loc[(model, 'Baseline')], idx.loc[(model, 'COMET')]
        def sgn(v, d=2):
            fs = f"{v:+.{d}f}"
            if v > 0: return f"\\textcolor{{ForestGreen}}{{{fs}}}"
            if v < 0: return f"\\textcolor{{BrickRed}}{{{fs}}}"
            return fs
        t2.append(
            f"{model} & "
            f"{sgn(round(crow['Overall']   - brow['Overall'],   2))} & "
            f"{sgn(round(crow['Rel Score'] - brow['Rel Score'], 2))} & "
            f"{sgn(round(crow['Cat Acc']   - brow['Cat Acc'],   1), 1)} \\\\"
        )
    t2.append("\\bottomrule\n\\end{tabular}\n\\end{table}")

    # Table 3: per-category
    best_per_cat = {
        cat: max(r[cat] for _, r in cat_df.iterrows() if r[cat] is not None)
        for cat in CATS
    }
    cat_latex_labels = [
        'Always Has Been', 'Distracted BF', 'Epic Handshake', "Gru's Plan",
        'Is This a Pigeon', 'Left Exit 12', 'Running Away Balloon', 'Woman Yelling at Cat',
    ]
    t3 = [
        r"\begin{table}[ht]" + "\n"
        r"\centering" + "\n"
        r"\caption{Avg overall mapping score (1--5) per meme category and model. "
        r"Bold = best score per column.}" + "\n"
        r"\label{tab:category_comparison}" + "\n"
        r"\small" + "\n"
        r"\setlength{\tabcolsep}{4pt}" + "\n"
        r"\begin{tabular}{ll" + "c" * len(CATS) + "}\n"
        r"\toprule" + "\n"
        r"\textbf{Model} & \textbf{KR} & "
        + " & ".join(f"\\rotatebox{{60}}{{\\textbf{{{s}}}}}" for s in cat_latex_labels)
        + r" \\" + "\n"
        r"\midrule"
    ]
    prev = None
    for _, r in cat_df.iterrows():
        if prev and r['Model'] != prev:
            t3.append(r'\addlinespace[3pt]')
        prev = r['Model']
        cells = []
        for cat in CATS:
            v = r[cat]
            if v is None:
                cells.append('---')
            elif v == best_per_cat[cat]:
                cells.append(f"\\textbf{{{v:.2f}}}")
            else:
                cells.append(f"{v:.2f}")
        t3.append(r['Model'] + " & " + r['Condition'] + " & " + " & ".join(cells) + r" \\")
    t3.append("\\bottomrule\n\\end{tabular}\n\\end{table}")

    tex = (
        "\\documentclass[a4paper,11pt]{article}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{array}\n"
        "\\usepackage{rotating}\n"
        "\\usepackage[table]{xcolor}\n"
        "\\usepackage[margin=2.5cm]{geometry}\n"
        "\\usepackage{caption}\n"
        "\\definecolor{ForestGreen}{RGB}{34,139,34}\n"
        "\\definecolor{BrickRed}{RGB}{178,34,34}\n"
        "\\begin{document}\n\n"
        + "\n".join(t1) + "\n\n\\bigskip\n\n"
        + "\n".join(t2) + "\n\n\\newpage\n\n"
        + "\n".join(t3)
        + "\n\n\\end{document}\n"
    )
    out = os.path.join(HERE, "model_comparison_tables.tex")
    with open(out, 'w') as fh:
        fh.write(tex)
    print(f"Saved: {out}")


# ─── Figure 1: overall / rel-score / cat-acc grouped bars ─────────────────────
def fig_overall_scores(summary_df):
    metrics = ['Overall', 'Rel Score', 'Cat Acc']
    titles  = ['Avg Overall Mapping Score (1–5)',
               'Avg Relationship Score (1–5)',
               'Category Classification Accuracy (%)']
    ylims   = [(1, 5), (1, 5), (50, 100)]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    x = np.arange(len(MODELS))
    w = 0.35

    for ax, metric, title, ylim in zip(axes, metrics, titles, ylims):
        for i, (cond, color) in enumerate(COND_COLORS.items()):
            vals = [summary_df[(summary_df['Model']==m) & (summary_df['Condition']==cond)][metric].values[0]
                    for m in MODELS]
            bars = ax.bar(x + i*w - w/2, vals, w, label=cond, color=color,
                          edgecolor='white', linewidth=0.6)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                        f'{v:.2f}', ha='center', va='bottom', fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(MODELS, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold', pad=8)
        ax.set_ylim(ylim)
        ax.spines[['top','right']].set_visible(False)
        ax.yaxis.grid(True, linestyle='--', alpha=0.5)
        ax.set_axisbelow(True)
        if metric == 'Cat Acc':
            ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g%%'))
        ax.legend(fontsize=9)

    fig.suptitle('Model Evaluation Summary', fontsize=13, fontweight='bold', y=1.02)
    fig.tight_layout()
    path = os.path.join(HERE, "fig_overall_scores.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ─── Figure 2: COMET delta diverging bars ────────────────────────────────────
def fig_comet_delta(summary_df):
    metrics = ['Overall', 'Rel Score', 'Cat Acc']
    mlabels = ['Δ Overall (1–5)', 'Δ Rel. Score (1–5)', 'Δ Cat. Acc. (%)']
    idx = summary_df.set_index(['Model','Condition'])

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric, mlabel in zip(axes, metrics, mlabels):
        deltas = [round(idx.loc[(m,'COMET')][metric] - idx.loc[(m,'Baseline')][metric], 3)
                  for m in MODELS]
        colors = ['#70AD47' if d >= 0 else '#ED7D31' for d in deltas]
        bars = ax.barh(MODELS[::-1], deltas[::-1], color=colors[::-1],
                       edgecolor='white', linewidth=0.6)
        for bar, v in zip(bars, deltas[::-1]):
            xpos = v + 0.005 if v >= 0 else v - 0.005
            ha = 'left' if v >= 0 else 'right'
            ax.text(xpos, bar.get_y() + bar.get_height()/2,
                    f'{v:+.2f}', va='center', ha=ha, fontsize=9)
        ax.axvline(0, color='black', linewidth=0.8)
        ax.set_title(mlabel, fontsize=10, fontweight='bold')
        ax.spines[['top','right']].set_visible(False)
        ax.xaxis.grid(True, linestyle='--', alpha=0.5)
        ax.set_axisbelow(True)

    fig.suptitle('COMET vs. Baseline (Δ = COMET − Baseline)', fontsize=12,
                 fontweight='bold', y=1.02)
    green_patch = mpatches.Patch(color='#70AD47', label='Improvement')
    red_patch   = mpatches.Patch(color='#ED7D31', label='Regression')
    fig.legend(handles=[green_patch, red_patch], loc='lower center',
               ncol=2, bbox_to_anchor=(0.5, -0.08), fontsize=9)
    fig.tight_layout()
    path = os.path.join(HERE, "fig_comet_delta.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ─── Figure 3: per-category heatmap ───────────────────────────────────────────
def fig_category_heatmap(cat_df):
    row_labels = [f"{r['Model']}\n({r['Condition']})" for _, r in cat_df.iterrows()]
    matrix = np.array([[r[cat] if r[cat] is not None else np.nan for cat in CATS]
                        for _, r in cat_df.iterrows()], dtype=float)

    fig, ax = plt.subplots(figsize=(13, 5))
    im = ax.imshow(matrix, cmap='RdYlGn', vmin=1, vmax=5, aspect='auto')

    ax.set_xticks(range(len(CATS)))
    ax.set_xticklabels(CAT_LABELS, fontsize=8.5)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.5)

    # draw horizontal dividers between models
    model_changes = [i for i in range(1, len(row_labels))
                     if cat_df.iloc[i]['Model'] != cat_df.iloc[i-1]['Model']]
    for y in model_changes:
        ax.axhline(y - 0.5, color='white', linewidth=2)

    # annotate cells
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            if not np.isnan(v):
                ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                        fontsize=7.5, color='black' if 2 < v < 4.5 else 'white')

    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cb.set_label('Avg Overall Score (1–5)', fontsize=9)
    ax.set_title('Avg Overall Mapping Score by Model and Meme Category',
                 fontsize=12, fontweight='bold', pad=10)
    fig.tight_layout()
    path = os.path.join(HERE, "fig_category_heatmap.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ─── Figure 4: per-category grouped bars (Baseline only for readability) ──────
def fig_category_bars(cat_df):
    # Split by condition for side-by-side panels
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
    x = np.arange(len(CATS))
    w = 0.18

    for ax, cond in zip(axes, ['Baseline', 'COMET']):
        sub = cat_df[cat_df['Condition'] == cond].reset_index(drop=True)
        for i, (model, color) in enumerate(zip(MODELS, MODEL_COLORS)):
            row = sub[sub['Model'] == model].iloc[0]
            vals = [row[cat] if row[cat] is not None else 0 for cat in CATS]
            offset = (i - 1.5) * w
            ax.bar(x + offset, vals, w, label=model, color=color,
                   edgecolor='white', linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(CAT_LABELS, fontsize=8)
        ax.set_ylim(0, 5.5)
        ax.set_title(f'KR Condition: {cond}', fontsize=11, fontweight='bold')
        ax.yaxis.grid(True, linestyle='--', alpha=0.5)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        ax.set_ylabel('Avg Overall Score (1–5)', fontsize=9)
        ax.legend(fontsize=8.5, loc='upper right')
        ax.axhline(3, color='grey', linewidth=0.8, linestyle=':')

    fig.suptitle('Per-Category Avg Overall Score by Model', fontsize=13,
                 fontweight='bold', y=1.02)
    fig.tight_layout()
    path = os.path.join(HERE, "fig_category_bars.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ─── Figure 5: mappings per image ─────────────────────────────────────────────
def fig_mappings_per_image(summary_df):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(MODELS))
    w = 0.35
    for i, (cond, color) in enumerate(COND_COLORS.items()):
        vals = [summary_df[(summary_df['Model']==m) & (summary_df['Condition']==cond)]['Maps/Img'].values[0]
                for m in MODELS]
        bars = ax.bar(x + i*w - w/2, vals, w, label=cond, color=color,
                      edgecolor='white', linewidth=0.6)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                    f'{v:.2f}', ha='center', va='bottom', fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=10)
    ax.set_ylabel('Avg Mappings per Image', fontsize=10)
    ax.set_title('Average Number of Analogical Mappings per Image',
                 fontsize=11, fontweight='bold')
    ax.set_ylim(0, 4.5)
    ax.yaxis.grid(True, linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(fontsize=9)
    fig.tight_layout()
    path = os.path.join(HERE, "fig_mappings_per_image.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ─── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading data...")
    summary_df, cat_df = load_all()

    print("\n=== SUMMARY ===")
    print(summary_df.to_string(index=False))

    print("\nGenerating LaTeX tables...")
    make_latex(summary_df, cat_df)

    print("\nGenerating figures...")
    fig_overall_scores(summary_df)
    fig_comet_delta(summary_df)
    fig_category_heatmap(cat_df)
    fig_category_bars(cat_df)
    fig_mappings_per_image(summary_df)

    print("\nAll done.")
