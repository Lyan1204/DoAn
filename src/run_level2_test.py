"""
run_level2_test.py - Đánh giá test (phiên C) cho cấu hình ĐÃ CHỐT ở Mức 2 và so với baseline Mức 1.

Chỉ đọc results/best_config.json (chốt bằng validation). Không điều chỉnh gì dựa trên kết quả ở đây.
Có thêm:
  - RF: trung bình 5 seed (42-46) + độ lệch chuẩn;
  - block bootstrap (khối ~30 phút) cho Macro-F1 và cho hiệu giữa hai mô hình;
  - thời gian fit/predict của cấu hình đã chốt.

Chạy: PYTHONPATH=src python src/run_level2_test.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from common import (CLASSES, FEATURES, LABEL, RANDOM_SEED, evaluate, fast_macro_f1, final_train_test,
                    load_data, make_knn, make_rf, time_fit_predict)

OUT = "results"
SEEDS = [42, 43, 44, 45, 46]
BLOCK = 59            # ~ 30 phút (30,5 s/mẫu)
N_BOOT = 2000

cfg = json.load(open(f"{OUT}/best_config.json", encoding="utf-8"))
df = load_data()
tr, te = final_train_test(df, include_B=True)           # train = A+B (đã chọn ở G2), test = C
X_tr, y_tr = df.iloc[tr][FEATURES].values, df.iloc[tr][LABEL].values
X_te, y_te = df.iloc[te][FEATURES].values, df.iloc[te][LABEL].values
print("Train:", np.bincount(y_tr, minlength=4).tolist(), "| Test:", np.bincount(y_te, minlength=4).tolist())

variants = {
    "KNN baseline (k=5)":  lambda s=0: make_knn(),
    "KNN tuned": lambda s=0: make_knn(**cfg["KNN"]["params"]),
    "RF baseline (300 cây)": lambda s=RANDOM_SEED: make_rf(s),
    "RF tuned": lambda s=RANDOM_SEED: make_rf(s, **cfg["RF"]["params"]),
}
print("Cấu hình đã chốt:", json.dumps({k: v["params"] for k, v in cfg.items()}, ensure_ascii=False))

rows, preds, res = [], {}, {}
for name, mk in variants.items():
    is_rf = name.startswith("RF")
    seeds = SEEDS if is_rf else [RANDOM_SEED]
    scores = []
    for s in seeds:
        m = mk(s).fit(X_tr, y_tr)
        p = m.predict(X_te)
        r = evaluate(y_te, p)
        scores.append(r["macro_f1"])
        if s == RANDOM_SEED:                       # seed 42 là mô hình "chính" (định trước)
            preds[name], res[name] = p, r
    r = res[name]
    rows.append({"model": name, "macro_f1_seed42": r["macro_f1"], "macro_f1_mean": np.mean(scores),
                 "macro_f1_sd": np.std(scores) if is_rf else 0.0, "macro_f1_4cls": r["macro_f1_4cls"],
                 "accuracy": r["accuracy"], **{f"R{c}": r["recall"][c] for c in (0, 2, 3)},
                 **{f"P{c}": r["precision"][c] for c in (0, 2, 3)}})
dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
rd = evaluate(y_te, dummy.predict(X_te))
rows.append({"model": "Hằng (luôn đoán 0)", "macro_f1_seed42": rd["macro_f1"], "macro_f1_mean": rd["macro_f1"],
             "macro_f1_sd": 0.0, "macro_f1_4cls": rd["macro_f1_4cls"], "accuracy": rd["accuracy"],
             **{f"R{c}": rd["recall"][c] for c in (0, 2, 3)}, **{f"P{c}": rd["precision"][c] for c in (0, 2, 3)}})
S = pd.DataFrame(rows)

# Thời gian chạy (máy hiện tại, 1 lõi CPU) cho cấu hình đã chốt
rt = {}
rt["KNN tuned"] = time_fit_predict(lambda: variants["KNN tuned"](), X_tr, y_tr, X_te)
rt["RF tuned"] = time_fit_predict(lambda: variants["RF tuned"](RANDOM_SEED), X_tr, y_tr, X_te)
rt["KNN baseline (k=5)"] = time_fit_predict(lambda: variants["KNN baseline (k=5)"](), X_tr, y_tr, X_te)
rt["RF baseline (300 cây)"] = time_fit_predict(lambda: variants["RF baseline (300 cây)"](RANDOM_SEED), X_tr, y_tr, X_te)
S["fit_s"] = S["model"].map(lambda k: rt.get(k, (np.nan, np.nan))[0])
S["predict_s"] = S["model"].map(lambda k: rt.get(k, (np.nan, np.nan))[1])
S.to_csv(f"{OUT}/tables/level2_test_summary.csv", index=False)
pd.set_option("display.width", 220)
print("\n== Test (phiên C) ==")
print(S.round(4).to_string(index=False))

for k in ("KNN tuned", "RF tuned"):
    print(f"\nConfusion matrix {k} (hàng = thật, cột = dự đoán):\n", res[k]["cm"])
    pd.DataFrame(res[k]["cm"], index=[f"thật {c}" for c in CLASSES], columns=[f"đoán {c}" for c in CLASSES]) \
        .to_csv(f"{OUT}/tables/level2_cm_{k.split()[0]}_tuned.csv")

# ---- Block bootstrap trên test (cặp: cùng chỉ số lấy mẫu cho mọi mô hình) ----
rng = np.random.default_rng(RANDOM_SEED)
n = len(y_te)
starts = np.arange(0, n, BLOCK)
blocks = [np.arange(s, min(s + BLOCK, n)) for s in starts]
names = list(variants)
boot = {k: [] for k in names}
for _ in range(N_BOOT):
    pick = rng.integers(0, len(blocks), len(blocks))
    idx = np.concatenate([blocks[i] for i in pick])[:n]
    for k in names:
        boot[k].append(fast_macro_f1(y_te[idx], preds[k][idx]))
boot = {k: np.array(v) for k, v in boot.items()}
ci = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
brow = []
for k in names:
    lo, hi = ci(boot[k])
    brow.append({"quantity": k, "point": fast_macro_f1(y_te, preds[k]), "ci95_low": lo, "ci95_high": hi})
for a, b in (("RF tuned", "KNN tuned"), ("RF baseline (300 cây)", "KNN baseline (k=5)"),
             ("RF tuned", "RF baseline (300 cây)"), ("KNN tuned", "KNN baseline (k=5)")):
    d = boot[a] - boot[b]
    lo, hi = ci(d)
    brow.append({"quantity": f"{a} − {b}", "point": fast_macro_f1(y_te, preds[a]) - fast_macro_f1(y_te, preds[b]),
                 "ci95_low": lo, "ci95_high": hi, "P(diff>0)": float((d > 0).mean())})
B = pd.DataFrame(brow)
B.to_csv(f"{OUT}/tables/level2_test_bootstrap.csv", index=False)
print(f"\n== Block bootstrap ({N_BOOT} lần, khối {BLOCK} mẫu ≈ 30 phút, {len(blocks)} khối) ==")
print(B.round(4).to_string(index=False))

pd.DataFrame({"ts": df.iloc[te]["ts"].values, "y_true": y_te, **{k: preds[k] for k in names}}) \
    .to_csv(f"{OUT}/predictions/level2_test_predictions.csv", index=False)

# ---- Hình 7: Macro-F1 + khoảng tin cậy ----
fig, ax = plt.subplots(figsize=(7.5, 4.2))
lab = names + ["Hằng"]
pts = [fast_macro_f1(y_te, preds[k]) for k in names] + [rd["macro_f1"]]
lo = [ci(boot[k])[0] for k in names] + [rd["macro_f1"]]
hi = [ci(boot[k])[1] for k in names] + [rd["macro_f1"]]
ypos = np.arange(len(lab))
ax.errorbar(pts, ypos, xerr=[np.array(pts) - np.array(lo), np.array(hi) - np.array(pts)], fmt="o", capsize=4)
ax.set_yticks(ypos); ax.set_yticklabels(lab); ax.invert_yaxis(); ax.set_xlabel("Macro-F1 (lớp 0,2,3) trên phiên C")
ax.grid(axis="x", alpha=.3); ax.set_xlim(0, 1)
ax.set_title("Macro-F1 test với khoảng tin cậy 95% (block bootstrap)", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig7_level2_test_ci.png", dpi=150); plt.close(fig)
print("\nĐã lưu.")
