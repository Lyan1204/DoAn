"""
run_loeo.py - Đánh giá bổ sung leave-one-episode-out (LOEO) trên 3 đợt có người: E1, E2, C.

Mỗi fold giữ một đợt làm test, huấn luyện trên các đợt còn lại + phiên B (toàn lớp 0).
Không phải forward-chaining: dữ liệu huấn luyện có thể muộn hơn đợt test (blocked CV theo đợt).

Lưu ý độc lập: cấu hình 'tuned' được chọn bằng validation E1<->E2, nên kết quả fold E1/E2 của nó KHÔNG
độc lập với việc chọn tham số; fold C là độc lập. Cấu hình 'baseline' (mặc định) không bị ảnh hưởng.

Phần 1: so sánh 4 cấu hình mô hình + mô hình hằng, từng fold và gộp (pooled).
Phần 2: ablation (drop-one, keep-only) với cấu hình đã chốt, từng fold -> kiểm tra tính nhất quán.

Chạy: PYTHONPATH=src python src/run_loeo.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from common import (CLASSES, FEATURES, LABEL, RANDOM_SEED, SENSOR_GROUPS, cols_only, cols_without, evaluate,
                    load_data, make_knn, make_loeo_folds, make_rf)

OUT = "results"
cfg = json.load(open(f"{OUT}/best_config.json", encoding="utf-8"))
df = load_data()
y_all = df[LABEL].values
folds = make_loeo_folds(df)
GROUPS = list(SENSOR_GROUPS)
pd.set_option("display.width", 220)

MODELS = {
    "KNN baseline (k=5)": ("KNN", lambda s: make_knn()),
    "KNN tuned": ("KNN", lambda s: make_knn(**cfg["KNN"]["params"])),
    "RF baseline (300 cây)": ("RF", lambda s: make_rf(s)),
    "RF tuned": ("RF", lambda s: make_rf(s, **cfg["RF"]["params"])),
}


def fold_eval(make, cols, fold, seeds):
    X = df[cols].values
    outs, preds = [], None
    for s in seeds:
        m = make(s).fit(X[fold.train_idx], y_all[fold.train_idx])
        p = m.predict(X[fold.val_idx])
        outs.append(evaluate(y_all[fold.val_idx], p))
        if s == RANDOM_SEED:
            preds = p
    return outs, preds


# ---------------- Phần 1: so sánh mô hình ----------------
SEEDS5 = [42, 43, 44, 45, 46]
rows, pooled_true, pooled_pred = [], [], {k: [] for k in list(MODELS) + ["Hằng"]}
fold_names = [f.name for f in folds]
for f in folds:
    yt = y_all[f.val_idx]
    pooled_true.append(yt)
    print(f"{f.name}: test {np.bincount(yt, minlength=4).tolist()} | train {np.bincount(y_all[f.train_idx], minlength=4).tolist()}")
    for name, (kind, mk) in MODELS.items():
        seeds = SEEDS5 if kind == "RF" else [RANDOM_SEED]
        outs, p = fold_eval(mk, FEATURES, f, seeds)
        pooled_pred[name].append(p)
        rows.append({"fold": f.name, "model": name, "macro_f1": np.mean([o["macro_f1"] for o in outs]),
                     "sd": np.std([o["macro_f1"] for o in outs]), "accuracy": np.mean([o["accuracy"] for o in outs]),
                     **{f"R{c}": np.mean([o["recall"][c] for o in outs]) for c in CLASSES},
                     "independent_of_tuning": not (name.endswith("tuned") and f.name != "hold-out C")})
    d = DummyClassifier(strategy="most_frequent").fit(df[FEATURES].values[f.train_idx], y_all[f.train_idx])
    pd_ = d.predict(df[FEATURES].values[f.val_idx]); pooled_pred["Hằng"].append(pd_)
    o = evaluate(yt, pd_)
    rows.append({"fold": f.name, "model": "Hằng", "macro_f1": o["macro_f1"], "sd": 0.0, "accuracy": o["accuracy"],
                 **{f"R{c}": o["recall"][c] for c in CLASSES}, "independent_of_tuning": True})
M = pd.DataFrame(rows)
M.to_csv(f"{OUT}/tables/loeo_main_by_fold.csv", index=False)
print("\n== LOEO theo fold (Macro-F1 trên lớp có mặt; RF: TB 5 seed) ==")
print(M.round(4).to_string(index=False))

summ = M.groupby("model").agg(mean_macro_f1=("macro_f1", "mean"), sd_over_folds=("macro_f1", "std"),
                              min_fold=("macro_f1", "min")).reset_index()
yt_all = np.concatenate(pooled_true)
prow = []
for name in pooled_pred:
    p = np.concatenate(pooled_pred[name])
    o = evaluate(yt_all, p)
    prow.append({"model": name, "pooled_macro_f1_4cls": o["macro_f1"], "pooled_accuracy": o["accuracy"],
                 **{f"R{c}": o["recall"][c] for c in CLASSES}})
    if name in ("RF tuned", "KNN tuned", "RF baseline (300 cây)", "KNN baseline (k=5)"):
        pd.DataFrame(o["cm"], index=[f"thật {c}" for c in CLASSES], columns=[f"đoán {c}" for c in CLASSES]) \
            .to_csv(f"{OUT}/tables/loeo_pooled_cm_{name.split()[0]}_{name.split()[1].strip('(')}.csv")
P = pd.DataFrame(prow).merge(summ, on="model")
P.to_csv(f"{OUT}/tables/loeo_summary.csv", index=False)
print("\n== LOEO: trung bình theo fold và gộp (pooled, đủ 4 lớp) ==")
print(P.round(4).to_string(index=False))
# lưu dự đoán out-of-fold (RF seed 42) cho phân tích lỗi
fold_col = np.concatenate([[f.name] * len(f.val_idx) for f in folds])
pd.DataFrame({"fold": fold_col, "ts": df.iloc[np.concatenate([f.val_idx for f in folds])]["ts"].values,
              "y_true": yt_all, **{k: np.concatenate(v) for k, v in pooled_pred.items()}}) \
    .to_csv(f"{OUT}/predictions/loeo_oof_predictions.csv", index=False)

# ---------------- Phần 2: ablation theo từng đợt ----------------
SEEDS3 = [42, 43, 44]
variants = [("full", "đủ 16 đặc trưng", FEATURES)] + \
           [("drop-one", f"bỏ {g}", cols_without(g)) for g in GROUPS] + \
           [("keep-only", f"chỉ {g}", cols_only(g)) for g in GROUPS]
arows = []
for kind, mk in (("RF", MODELS["RF tuned"][1]), ("KNN", MODELS["KNN tuned"][1])):
    for typ, vname, cols in variants:
        for f in folds:
            outs, _ = fold_eval(mk, cols, f, SEEDS3 if kind == "RF" else [RANDOM_SEED])
            arows.append({"model": kind, "type": typ, "variant": vname, "fold": f.name,
                          "macro_f1": float(np.mean([o["macro_f1"] for o in outs]))})
Aab = pd.DataFrame(arows)
base = Aab[Aab.type == "full"].set_index(["model", "fold"]).macro_f1
Aab["delta"] = Aab.apply(lambda r: r.macro_f1 - base[(r.model, r.fold)], axis=1)
Aab.to_csv(f"{OUT}/tables/loeo_ablation_by_fold.csv", index=False)
cons = (Aab[Aab.type != "full"].groupby(["model", "type", "variant"])
        .agg(mean_delta=("delta", "mean"), n_folds_worse=("delta", lambda d: int((d < -1e-9).sum())),
             n_folds_better=("delta", lambda d: int((d > 1e-9).sum()))).reset_index())
cons.to_csv(f"{OUT}/tables/loeo_ablation_consistency.csv", index=False)
print("\n== LOEO ablation: Macro-F1 theo fold (RF: TB 3 seed) ==")
print(Aab.pivot_table(index=["model", "type", "variant"], columns="fold", values="macro_f1", sort=False).round(3).to_string())
print("\n== Nhất quán giữa 3 đợt (Δ so với đủ đặc trưng) ==")
print(cons.round(4).to_string(index=False))

# ---------------- Hình 9, 10 ----------------
fig, ax = plt.subplots(figsize=(8.5, 4.4))
order = ["Hằng", "KNN baseline (k=5)", "KNN tuned", "RF baseline (300 cây)", "RF tuned"]
w = .16; xs = np.arange(len(fold_names))
for i, name in enumerate(order):
    v = [M[(M.fold == fn) & (M.model == name)].macro_f1.iloc[0] for fn in fold_names]
    ax.bar(xs + (i - 2) * w, v, w, label=name)
ax.set_xticks(xs); ax.set_xticklabels(fold_names); ax.set_ylabel("Macro-F1 (lớp có mặt trong đợt test)")
ax.set_ylim(0, 1.0); ax.grid(axis="y", alpha=.3); ax.legend(fontsize=7, ncol=2, loc="upper left")
ax.set_title("Leave-one-episode-out: Macro-F1 theo đợt giữ lại", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig9_loeo_by_fold.png", dpi=150); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, kind in zip(axes, ("RF", "KNN")):
    d = Aab[(Aab.model == kind) & (Aab.type == "drop-one")].pivot(index="variant", columns="fold", values="delta")
    d = d.loc[[f"bỏ {g}" for g in GROUPS], fold_names]
    im = ax.imshow(d.values, cmap="RdBu", vmin=-.5, vmax=.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["giữ lại E1", "giữ lại E2", "giữ lại C"], fontsize=8)
    ax.set_yticks(range(5)); ax.set_yticklabels(d.index)
    for i in range(5):
        for j in range(3):
            ax.text(j, i, f"{d.values[i, j]:+.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(d.values[i, j]) > 0.25 else "black")
    ax.set_title(f"{kind} tuned: Δ Macro-F1 khi bỏ nhóm", fontsize=10)
fig.suptitle("Tính nhất quán của ablation giữa các đợt (đỏ = giảm, xanh = tăng)", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, .93]); fig.savefig(f"{OUT}/figures/fig10_loeo_ablation_heatmap.png", dpi=150); plt.close(fig)
print("\nĐã lưu.")
