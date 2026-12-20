"""
run_level2_search.py - Mức 2: tối ưu k (KNN) và siêu tham số RF CHỈ bằng validation.

- Tập huấn luyện: A+B (đã chọn ở G2). Hai fold: E1->E2 và E2->E1 (có gap 2 giờ).
- Chỉ tiêu chọn: trung bình Macro-F1 (đủ 4 lớp) trên 2 fold.
- Script này KHÔNG dùng nhãn test (phiên C) ở bất kỳ bước nào.
- Kết quả chốt được ghi vào results/best_config.json; đánh giá test nằm ở run_level2_test.py.

Chạy: PYTHONPATH=src python src/run_level2_search.py
"""
import itertools
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FEATURES, LABEL, RANDOM_SEED, evaluate, load_data, make_knn, make_rf, make_validation_folds

OUT = "results"
df = load_data()
X, y = df[FEATURES].values, df[LABEL].values
folds = make_validation_folds(df, include_B=True)   # phiên B luôn ở phía train

KNN_GRID = {"n_neighbors": [1, 3, 5, 7, 11, 15, 21, 31, 51],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"]}
RF_GRID = {"n_estimators": [100, 300],
           "max_depth": [None, 5, 10, 20],
           "min_samples_leaf": [1, 5, 20],
           "class_weight": [None, "balanced"]}


def grid(d):
    keys = list(d)
    return [dict(zip(keys, v)) for v in itertools.product(*[d[k] for k in keys])]


def score(make_model, params):
    """Macro-F1 trên từng fold validation (mỗi fold đều có đủ 4 lớp)."""
    out = []
    for f in folds:
        m = make_model(**params)
        m.fit(X[f.train_idx], y[f.train_idx])
        out.append(evaluate(y[f.val_idx], m.predict(X[f.val_idx]))["macro_f1"])
    return out


rows = []
t0 = time.time()
for p in grid(KNN_GRID):
    s = score(lambda **kw: make_knn(**kw), p)
    rows.append({"model": "KNN", **p, "fold1_E1toE2": s[0], "fold2_E2toE1": s[1], "mean_macro_f1": np.mean(s)})
print(f"KNN xong: {len(grid(KNN_GRID))} cấu hình, {time.time()-t0:.0f}s")
t0 = time.time()
for p in grid(RF_GRID):
    s = score(lambda **kw: make_rf(RANDOM_SEED, **kw), p)
    rows.append({"model": "RF", **p, "fold1_E1toE2": s[0], "fold2_E2toE1": s[1], "mean_macro_f1": np.mean(s)})
print(f"RF xong: {len(grid(RF_GRID))} cấu hình, {time.time()-t0:.0f}s")

R = pd.DataFrame(rows)
R.to_csv(f"{OUT}/tables/level2_validation_search.csv", index=False)

# Chọn theo quy tắc đã đăng ký: trung bình cao nhất; hòa (< 1e-4) -> cấu hình đứng trước trong lưới
best = {}
for name, cols in (("KNN", list(KNN_GRID)), ("RF", list(RF_GRID))):
    sub = R[R.model == name].reset_index(drop=True)
    top = sub["mean_macro_f1"].max()
    first = sub[sub["mean_macro_f1"] >= top - 1e-4].index[0]
    row = sub.loc[first]
    params = {c: (None if (isinstance(row[c], float) and np.isnan(row[c])) or row[c] is None else row[c]) for c in cols}
    # đưa về kiểu Python thuần để ghi JSON; tham số nguyên phải là int (pandas có thể ép thành float khi có NaN)
    params = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
    for k in ("n_neighbors", "n_estimators", "max_depth", "min_samples_leaf"):
        if k in params and params[k] is not None:
            params[k] = int(params[k])
    best[name] = {"params": params, "val_mean_macro_f1": float(row["mean_macro_f1"]),
                  "val_fold1": float(row["fold1_E1toE2"]), "val_fold2": float(row["fold2_E2toE1"])}
with open(f"{OUT}/best_config.json", "w", encoding="utf-8") as fh:
    json.dump(best, fh, indent=2, ensure_ascii=False)
print("\nCấu hình đã chốt:\n", json.dumps(best, indent=2, ensure_ascii=False))

# Mức baseline (G2) để so: KNN k=5 uniform euclidean; RF 300 cây, mặc định
base = R[(R.model == "KNN") & (R.n_neighbors == 5) & (R.weights == "uniform") & (R.metric == "euclidean")]
print("\nBaseline KNN (k=5) validation:", round(float(base.mean_macro_f1.iloc[0]), 4))
baseRF = R[(R.model == "RF") & (R.n_estimators == 300) & (R.max_depth.isna()) & (R.min_samples_leaf == 1) & (R.class_weight.isna())]
print("Baseline RF (300 cây, mặc định) validation:", round(float(baseRF.mean_macro_f1.iloc[0]), 4))

print("\nTop 5 KNN:\n", R[R.model == "KNN"].sort_values("mean_macro_f1", ascending=False).head(5)
      [["n_neighbors", "weights", "metric", "fold1_E1toE2", "fold2_E2toE1", "mean_macro_f1"]].round(4).to_string(index=False))
print("\nTop 5 RF:\n", R[R.model == "RF"].sort_values("mean_macro_f1", ascending=False).head(5)
      [["n_estimators", "max_depth", "min_samples_leaf", "class_weight", "fold1_E1toE2", "fold2_E2toE1", "mean_macro_f1"]].round(4).to_string(index=False))

# Hình 6: đường validation
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
K = R[R.model == "KNN"]
for (w, m), g in K.groupby(["weights", "metric"]):
    axes[0].plot(g.n_neighbors, g.mean_macro_f1, marker="o", ms=3, label=f"{w}, {m}")
axes[0].set_xscale("log"); axes[0].set_xlabel("k (thang log)"); axes[0].set_ylabel("Macro-F1 validation (trung bình 2 fold)")
axes[0].set_title("KNN theo k", fontsize=10); axes[0].legend(fontsize=8); axes[0].grid(alpha=.3)
Rf = R[R.model == "RF"].copy()
Rf["depth"] = Rf.max_depth.apply(lambda v: "None" if pd.isna(v) else str(int(v)))
order = ["5", "10", "20", "None"]
for cw in (None, "balanced"):
    sub = Rf[Rf.class_weight.isna()] if cw is None else Rf[Rf.class_weight == cw]
    best_by_depth = sub.groupby("depth").mean_macro_f1.max().reindex(order)
    axes[1].plot(order, best_by_depth.values, marker="o", label=f"class_weight={cw}")
axes[1].set_xlabel("max_depth"); axes[1].set_ylabel("Macro-F1 validation (tốt nhất theo các tham số còn lại)")
axes[1].set_title("RF theo độ sâu", fontsize=10); axes[1].legend(fontsize=8); axes[1].grid(alpha=.3)
fig.suptitle("Macro-F1 trên validation theo siêu tham số (chỉ dùng validation, chưa chạm test)", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, .94]); fig.savefig(f"{OUT}/figures/fig6_level2_validation_curves.png", dpi=150); plt.close(fig)
print("\nĐã lưu bảng, hình và best_config.json")
