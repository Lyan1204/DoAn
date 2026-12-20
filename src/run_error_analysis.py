"""
run_error_analysis.py - Phân tích lỗi (MÔ TẢ) cho cấu hình đã chốt (RF tuned, KNN tuned, seed 42).

Dùng dự đoán out-of-fold của LOEO (3 đợt) và dự đoán test phiên C:
  1. Cấu trúc lỗi: tỉ lệ lỗi là nhầm sang lớp kề (|dự đoán - thật| = 1) hay lệch xa, và "bỏ sót người" (đoán 0 khi có người).
  2. Lỗi theo khoảng cách tới điểm đổi nhãn gần nhất (phút): lỗi tập trung ở thời điểm chuyển hay trải đều?
  3. Phiên C, lớp 3: recall khi ánh sáng thấp (S1_Light<20 và S2_Light<20) so với còn lại.

Chạy: PYTHONPATH=src python src/run_error_analysis.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FEATURES, LABEL, load_data

OUT = "results"
pd.set_option("display.width", 220)
df = load_data()
oof = pd.read_csv(f"{OUT}/predictions/loeo_oof_predictions.csv", parse_dates=["ts"])
models = ["RF tuned", "KNN tuned"]

# --- 1. Cấu trúc lỗi (gộp 3 đợt) ---
rows = []
for m in models:
    err = oof[oof[m] != oof.y_true]
    d = (err[m] - err.y_true).abs()
    occ = oof[oof.y_true > 0]
    rows.append({"model": m, "n_errors": len(err), "error_rate": len(err) / len(oof),
                 "pct_adjacent_class(|d|=1)": float((d == 1).mean()), "pct_far(|d|>=2)": float((d >= 2).mean()),
                 "miss_occupancy(thật>0, đoán 0)": float(((occ[m] == 0)).mean()),
                 "false_occupied(thật 0, đoán>0)": float((oof[oof.y_true == 0][m] > 0).mean())})
S1 = pd.DataFrame(rows)
S1.to_csv(f"{OUT}/tables/error_structure.csv", index=False)
print("== 1. Cấu trúc lỗi (gộp 3 đợt) ==")
print(S1.round(4).to_string(index=False))

# --- 2. Lỗi theo khoảng cách tới điểm đổi nhãn ---
def dist_to_change(g):
    """Khoảng cách (phút) từ mỗi dòng đến điểm đổi nhãn gần nhất trong cùng fold (liên tục < 1 giờ)."""
    g = g.sort_values("ts").reset_index(drop=True)
    t = g.ts.values.astype("datetime64[s]").astype(np.int64)
    chg = np.flatnonzero((g.y_true.values[1:] != g.y_true.values[:-1]) & (np.diff(t) < 3600)) + 1
    if len(chg) == 0:
        return pd.Series(np.inf, index=g.index), g
    ct = t[chg]
    dmin = np.abs(t[:, None] - ct[None, :]).min(axis=1) / 60.0
    return pd.Series(dmin, index=g.index), g

parts = []
for fold, g in oof.groupby("fold"):
    d, gg = dist_to_change(g)
    gg["dist_min"] = d.values
    parts.append(gg)
Z = pd.concat(parts, ignore_index=True)
bins = [0, 5, 15, 30, 60, np.inf]
labels = ["<5", "5–15", "15–30", "30–60", ">60"]
Z["bin"] = pd.cut(Z.dist_min, bins=bins, labels=labels, right=False)
# Mẫu có người nằm xa điểm đổi nhãn (>= 60 phút): chúng đến từ đâu và lỗi nằm ở đâu?
far = Z[(Z.dist_min >= 60) & (Z.y_true > 0)]
rows_far = []
for m in models:
    err = far[m] != far.y_true
    from_c3 = (far.fold == "hold-out C") & (far.y_true == 3)
    rows_far.append({"model": m, "n_occupied_far": len(far), "n_from_C_class3": int(from_c3.sum()),
                     "n_errors": int(err.sum()), "n_errors_from_C_class3": int((err & from_c3).sum())})
pd.DataFrame(rows_far).to_csv(f"{OUT}/tables/error_far_occupied.csv", index=False)
rows = []
for m in models:
    Z["err"] = (Z[m] != Z.y_true).astype(int)
    for b, g in Z.groupby("bin", observed=True):
        rows.append({"model": m, "dist_to_label_change_min": b, "n": len(g), "error_rate": g.err.mean(),
                     "error_rate_if_true_occupied": g[g.y_true > 0].err.mean() if (g.y_true > 0).any() else np.nan})
S2 = pd.DataFrame(rows)
S2.to_csv(f"{OUT}/tables/error_by_distance_to_change.csv", index=False)
print("\n== 2. Tỉ lệ lỗi theo khoảng cách tới điểm đổi nhãn (phút) — gộp 3 đợt ==")
print(S2.round(4).to_string(index=False))
print("Số điểm đổi nhãn trong các đợt giữ lại:",
      int(sum(((g.sort_values('ts').y_true.diff().fillna(0) != 0)).sum() for _, g in oof.groupby('fold'))))

# --- 3. Phiên C, lớp 3 theo mức ánh sáng ---
t2 = pd.read_csv(f"{OUT}/predictions/level2_test_predictions.csv", parse_dates=["ts"])
feat = df[["ts"] + FEATURES]
T = t2.merge(feat, on="ts", how="left")
T["low_light"] = (T.S1_Light < 20) & (T.S2_Light < 20)
rows = []
for m in ("RF tuned", "KNN tuned"):
    for lab in (2, 3):
        g = T[T.y_true == lab]
        for ll, gg in g.groupby("low_light"):
            rows.append({"model": m, "true_class": lab, "low_light(S1&S2<20 lux)": bool(ll), "n": len(gg),
                         "recall": float((gg[m] == lab).mean()), "pred_0": float((gg[m] == 0).mean()),
                         "pred_1": float((gg[m] == 1).mean())})
S3 = pd.DataFrame(rows)
S3.to_csv(f"{OUT}/tables/error_phase_C_by_light.csv", index=False)
print("\n== 3. Phiên C: recall theo mức ánh sáng ==")
print(S3.round(4).to_string(index=False))

# --- Hình 11 ---
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
w = .38; xs = np.arange(len(labels))
for i, m in enumerate(models):
    g = S2[S2.model == m].set_index("dist_to_label_change_min").reindex(labels)
    axes[0].bar(xs + (i - .5) * w, g.error_rate.values, w, label=m)
axes[0].set_xticks(xs); axes[0].set_xticklabels(labels); axes[0].set_xlabel("khoảng cách tới điểm đổi nhãn gần nhất (phút)")
axes[0].set_ylabel("tỉ lệ lỗi"); axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=.3)
axes[0].set_title("(a) Lỗi theo khoảng cách tới điểm đổi nhãn (gộp 3 đợt)", fontsize=10)
c3 = S3[S3.true_class == 3]
cats = ["ánh sáng thấp", "ánh sáng thường"]
for i, m in enumerate(("RF tuned", "KNN tuned")):
    g = c3[c3.model == m].set_index("low_light(S1&S2<20 lux)")
    vals = [g.loc[True, "recall"] if True in g.index else np.nan, g.loc[False, "recall"] if False in g.index else np.nan]
    bars = axes[1].bar(np.arange(2) + (i - .5) * w, vals, w, label=m)
    ns = [int(g.loc[True, "n"]) if True in g.index else 0, int(g.loc[False, "n"]) if False in g.index else 0]
    for b, v, n_ in zip(bars, vals, ns):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}\n(n={n_})", ha="center", fontsize=8)
axes[1].set_xticks(range(2)); axes[1].set_xticklabels(cats); axes[1].set_ylim(0, 1.05); axes[1].set_ylabel("recall lớp 3")
axes[1].set_title("(b) Phiên C, lớp 3: recall theo mức ánh sáng", fontsize=10); axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=.3)
fig.suptitle("Phân tích lỗi", fontsize=10); fig.tight_layout(rect=[0, 0, 1, .94])
fig.savefig(f"{OUT}/figures/fig11_error_analysis.png", dpi=150); plt.close(fig)
print("\nĐã lưu.")
