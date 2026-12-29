"""Makale tablolarını results/ dosyalarından üretir (paper/tables/*.tex). Elle sayı yazılmaz.
Kullanım: .venv/bin/python src/make_tables.py"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, T = ROOT / "results", ROOT / "paper/tables"
T.mkdir(exist_ok=True)
DIM = {"system_quality": "System quality", "information_quality": "Information quality",
       "service_quality": "Service quality", "use": "Use", "user_satisfaction": "User satisfaction",
       "net_benefits": "Net benefits", "underlying_service": "Underlying service"}
ORDER = list(DIM)


def fmt(x, d=2):
    return f"{x:.{d}f}"


def n(x):
    return f"{int(x):,}".replace(",", "{,}")


def write(name, lines):
    (T / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


cov = pd.read_csv(R / "rq1/coverage.csv")
apps = {("central", "education"): 5, ("central", "general"): 3, ("central", "health"): 2,
        ("local", "general"): 6, ("local", "infrastructure"): 2, ("local", "transport"): 7}
L = [r"\begin{tabular}{llrr}", r"\toprule", r"Level & Sector & Apps & Reviews \\", r"\midrule"]
for _, r in cov.iterrows():
    L.append(f"{r.level.capitalize()} & {r.sector.capitalize()} & {apps[(r.level, r.sector)]} & {n(r.reviews_total)} \\\\")
L += [r"\midrule", f"Total & & {sum(apps.values())} & {n(cov.reviews_total.sum())} \\\\", r"\bottomrule", r"\end{tabular}"]
write("data.tex", L)

d = pd.read_csv(R / "rq1/dimension_overall.csv").set_index("category")
L = [r"\begin{tabular}{lrrrr}", r"\toprule",
     r"Dimension & Mentions & Share of reviews & Positive & Negative \\", r"\midrule"]
for c in ORDER:
    r = d.loc[c]
    L.append(f"{DIM[c]} & {n(r.n_mentions)} & {fmt(r.mention_rate * 100, 1)}\\% & "
             f"{fmt(r.share_positive * 100, 1)}\\% & {fmt(r.share_negative * 100, 1)}\\% \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("dimensions.tex", L)

c = pd.read_csv(R / "rq1/central_vs_local_sector_stratified.csv")
c = c[c.sector == "general"].set_index("category")
bs = pd.read_csv(R / "rq1/central_local_general_bootstrap.csv").set_index("category")
L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
     r"Dimension & Central $n$ & Local $n$ & Central neg. & Local neg. & OR (central vs.\ local) [95\% CI] \\", r"\midrule"]
for k in ORDER:
    r, b = c.loc[k], bs.loc[k]
    L.append(f"{DIM[k]} & {n(r.central_n)} & {n(r.local_n)} & {fmt(r.central_neg_share * 100, 1)}\\% & "
             f"{fmt(r.local_neg_share * 100, 1)}\\% & {fmt(r.odds_ratio_central_vs_local)} "
             f"[{fmt(b.or_ci_low)}, {fmt(b.or_ci_high)}] \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("central_local.tex", L)

g = pd.read_csv(R / "gold02_three_setups/summary.csv").set_index("run")
names = {"gold02_gemma31b_detailed": "Domestic cloud API (31B)", "gold02_qwen35_4b_gptq_bs1": "On-premise GPU (4B, 4-bit)",
         "gold02_gemma12b_mlx8": "Edge device (12B, 8-bit)"}
L = [r"\begin{tabular}{lrrrr}", r"\toprule",
     r"Setup & Detection micro-F1 & Sentiment acc. & Cell $\kappa$ & 95\% CI \\", r"\midrule"]
for k, v in names.items():
    r = g.loc[k]
    L.append(f"{v} & {fmt(r.detect_micro_f1)} & {fmt(r.sentiment_acc_on_matched)} & {fmt(r.kappa_cells)} & "
             f"[{fmt(r.kappa_ci_low)}, {fmt(r.kappa_ci_high)}] \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("gold02_setups.tex", L)

v = pd.read_csv(R / "local20k_agreement/validity.csv").set_index("run")
a = pd.read_csv(R / "local20k_agreement/agreement.csv")
fl = pd.read_csv(R / "local20k_agreement/fleiss.csv").iloc[0]
vn = {"full_gemma31b_detailed": "Domestic cloud API (31B)", "local20k_qwen35_4b_gptq": "On-premise GPU (4B, 4-bit)",
      "local20k_gemma12b_mlx8": "Edge device (12B, 8-bit)"}
L = [r"\begin{tabular}{lrr}", r"\toprule", r"Setup & Valid outputs & Share valid \\", r"\midrule"]
att = {"full_gemma31b_detailed": 504117, "local20k_qwen35_4b_gptq": 20000, "local20k_gemma12b_mlx8": 20000}
for k, nm in vn.items():
    L.append(f"{nm} & {n(v.loc[k, 'valid'])} / {n(att[k])} & {fmt(v.loc[k, 'valid'] / att[k] * 100, 2)}\\% \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("validity.tex", L)
short = {"full_gemma31b_detailed": "Cloud 31B", "local20k_qwen35_4b_gptq": "GPU 4B", "local20k_gemma12b_mlx8": "Edge 12B"}
L = [r"\begin{tabular}{llrrr}", r"\toprule", r"Setup A & Setup B & Common $n$ & Cell $\kappa$ & 95\% CI \\", r"\midrule"]
for _, r in a.iterrows():
    L.append(f"{short[r.run_a]} & {short[r.run_b]} & {n(r.n_common)} & {fmt(r.kappa_cells)} & [{fmt(r.ci_low)}, {fmt(r.ci_high)}] \\\\")
L += [r"\midrule", f"All three (Fleiss) & & {n(fl.n_common)} & {fmt(fl.fleiss_kappa)} & \\\\", r"\bottomrule", r"\end{tabular}"]
write("agreement20k.tex", L)

sp = pd.read_csv(R / "cost/setup_speed.csv").set_index("setting")
lab = {"cloud_api": ("Cloud API", "31B", 25), "on_premise_gpu": ("On-premise GPU", "4B, 4-bit", 1),
       "edge_device": ("Edge device", "12B, 8-bit", 25)}
L = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
     r"Setting & Model & Texts & Reviews/ & Valid & Prompt tok./ & Output tok./ & Texts per \\",
     r" & & & request & (\%) & text & text & active hour \\", r"\midrule"]
for k, (nm, md, rpr) in lab.items():
    r = sp.loc[k]
    L.append(f"{nm} & {md} & {n(r.n_texts)} & {rpr} & {100 * r.valid_share:.2f} & {n(round(r.prompt_tokens_per_text))} & "
             f"{fmt(r.completion_tokens_per_text, 1)} & {n(round(r.texts_per_active_hour))} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("speed.tex", L)

FN = {"whitespace_ratio": "Whitespace ratio", "color_entropy": "Color entropy", "n_colors_1pct": "Number of colors",
      "edge_density": "Edge density", "edge_contrast_med": "Median edge contrast", "share_edges_aa": "Edges passing WCAG AA",
      "ocr_chars_per_mpx": "OCR text density", "vlm_complexity": "VLM: complexity", "vlm_text_amount": "VLM: text amount",
      "vlm_dated": "VLM: dated design"}
c = pd.read_csv(R / "rq2/correlations.csv")
L = [r"\begin{tabular}{lrrrr}", r"\toprule",
     r" & \multicolumn{2}{c}{Negative share of system quality} & \multicolumn{2}{c}{Mean rating} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Feature & $\rho$ & 95\% CI & $\rho$ & 95\% CI \\", r"\midrule"]
for f, nm in FN.items():
    a = c[(c.feature == f) & (c.outcome == "sq_negative_share")].iloc[0]
    b = c[(c.feature == f) & (c.outcome == "mean_rating")].iloc[0]
    L.append(f"{nm} & {fmt(a.rho_pooled)} & [{fmt(a.ci_low_cluster_boot)}, {fmt(a.ci_high_cluster_boot)}] & "
             f"{fmt(b.rho_pooled)} & [{fmt(b.ci_low_cluster_boot)}, {fmt(b.ci_high_cluster_boot)}] \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("rq2_corr.tex", L)

g = pd.read_csv(R / "rq2/vlm_agreement.csv")
PAIR = {"evren_gemma31b vs mac_gemma12b": "Cloud--Edge", "evren_gemma31b vs ubuntu_qwen4b": "Cloud--GPU",
        "mac_gemma12b vs ubuntu_qwen4b": "Edge--GPU", "all three (Fleiss)": "All three"}
FE = {"text_amount": "Text amount", "perceived_complexity": "Perceived complexity", "screen_type": "Screen type",
      "design_style": "Design style"}
L = [r"\begin{tabular}{l" + "r" * len(PAIR) + "}", r"\toprule", "Feature & " + " & ".join(PAIR.values()) + r" \\", r"\midrule"]
for f, nm in FE.items():
    L.append(nm + " & " + " & ".join(fmt(g[(g.feature == f) & (g.pair == pp)].kappa.iloc[0]) for pp in PAIR) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("rq2_vlm_agreement.tex", L)

rr = pd.read_csv(R / "rq3/reply_rates.csv")
dl = pd.read_csv(R / "rq3/reply_delay.csv").set_index("level")
ty = pd.read_csv(R / "rq3/types_by_level.csv").set_index("level")
L = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
     r" & & Reply & Median delay & Same & \multicolumn{3}{c}{Reply type (\%)} \\", r"\cmidrule(lr){6-8}",
     r"Level & Reviews & rate (\%) & (days) & day (\%) & Template & Redirect & Problem-solving \\", r"\midrule"]
for lv in ("central", "local"):
    r = rr[(rr.by == "level") & (rr.level == lv)].iloc[0]
    L.append(f"{lv.capitalize()} & {n(r.n)} & {100 * r.reply_rate:.1f} & {fmt(dl.median_days[lv])} & "
             f"{100 * dl.share_same_day[lv]:.1f} & {100 * ty.template[lv]:.1f} & {100 * ty.redirect[lv]:.1f} & "
             f"{100 * ty.resolve[lv]:.1f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("rq3_replies.tex", L)

lg = pd.read_csv(R / "rq3/reply_logit.csv")
lg = lg[lg.term == "low"]
SPEC = {"year_fe": "Year fixed effects (first)", "period": "Period + sector (main)", "app_fe": "Application fixed effects"}
L = [r"\begin{tabular}{lccc}", r"\toprule", r"Specification & All (18 apps) & Central (10) & Local (8) \\", r"\midrule"]
for sp_, nm in SPEC.items():
    cells = []
    for smp in ("all", "central", "local"):
        r = lg[(lg.spec == sp_) & (lg["sample"] == smp)].iloc[0]
        star = "" if r.converged else r"$^\dagger$"
        cells.append(f"{fmt(r.odds_ratio)} [{fmt(r.ci_low)}, {fmt(r.ci_high)}]{star}")
    L.append(nm + " & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("rq3_logit.tex", L)

ex = pd.read_csv(R / "rq4/event_excess_over_placebo.csv")
OUT4 = {"d_mean_rating": "Mean rating", "d_neg_share": "Share of 1--2 star reviews",
        "d_neg_system_quality": "Negative share, system quality"}
L = [r"\begin{tabular}{llrrrr}", r"\toprule", r"Outcome & Level & Releases & Release & Placebo & Difference [95\% CI] \\",
     r"\midrule"]
for o, nm in OUT4.items():
    for lv in ("all", "central", "local"):
        r = ex[(ex.outcome == o) & (ex.level == lv)].iloc[0]
        L.append(f"{nm if lv == 'all' else ''} & {lv.capitalize()} & {n(r.n_real)} & {r.real_mean:+.3f} & "
                 f"{r.placebo_mean:+.3f} & {r.excess:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("rq4_event.tex", L)

bs = pd.read_csv(R / "rq4/burst_sensitivity.csv")
DEF = {"A_count": "A: count", "B_count_share": "B: count and share"}
L = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Definition & $z$ threshold & Burst days & Apps & Near a release (\%) \\",
     r"\midrule"]
for _, r in bs.sort_values(["definition", "z_threshold"]).iterrows():
    L.append(f"{DEF[r.definition]} & {r.z_threshold:.1f} & {n(r.n_burst_days)} & {int(r.n_apps)} & "
             f"{100 * r.share_near_release:.1f} \\\\")
L += [r"\midrule", f"All days with a negative review & & & & {100 * bs.baseline_share_near_release.iloc[0]:.1f} \\\\",
      r"\bottomrule", r"\end{tabular}"]
write("rq4_bursts.tex", L)

print("tablolar:", sorted(p.name for p in T.glob("*.tex")))
