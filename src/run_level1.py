"""
run_level1.py - Mức 1: chạy RF và KNN trên CÙNG bộ đặc trưng, CÙNG tập test (phiên C).

Quy trình (đã đăng ký trước, không sửa sau khi nhìn test):
  Bước 1. Validation theo đợt (E1->E2, E2->E1) cho RF, KNN, và mô hình hằng (luôn đoán lớp 0),
          với hai lựa chọn tập huấn luyện: "A" và "A+B".
  Bước 2. Quy tắc chọn tập huấn luyện (áp dụng CHUNG cho hai mô hình):
          chọn phương án có trung bình Macro-F1 validation (trung bình trên RF, KNN và 2 fold) cao hơn;
          nếu chênh lệch < 0.01 thì chọn "A" (đơn giản hơn, không làm lệch tỉ lệ lớp 0).
  Bước 3. Huấn luyện lại trên tập đã chọn, đánh giá trên phiên C ĐÚNG MỘT LẦN.
  Bước 4. Xuất bảng, confusion matrix, recall từng lớp, dòng thời gian dự đoán, thời gian chạy.

Chạy: python src/run_level1.py     (đầu ra trong results/)
"""
import json
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier

from common import (CLASSES, FEATURES, LABEL, RANDOM_SEED, evaluate, final_train_test,
                    load_data, make_knn, make_rf, make_validation_folds, time_fit_predict)

OUT = "results"
RF_SEEDS = [42, 43, 44, 45, 46]   # RF có tính ngẫu nhiên -> lặp nhiều seed để đo độ dao động
np.random.seed(RANDOM_SEED)

df = load_data()
X_all, y_all = df[FEATURES].values, df[LABEL].values
print("Đặc trưng (%d): %s" % (len(FEATURES), FEATURES))

# ---------------------------------------------------------------------------
# Bước 1. Validation
# ---------------------------------------------------------------------------
def fit_predict(kind, tr, te, seed=RANDOM_SEED):
    if kind == "RF":
        m = make_rf(seed)
    elif kind == "KNN":
        m = make_knn()
    else:  # mô hình hằng: luôn đoán lớp phổ biến nhất của train (sàn so sánh)
        m = DummyClassifier(strategy="most_frequent")
    m.fit(X_all[tr], y_all[tr])
    return m.predict(X_all[te])

rows = []
for inc_B in (False, True):
    for fold in make_validation_folds(df, inc_B):
        for kind in ("RF", "KNN", "Hằng(0)"):
            seeds = RF_SEEDS if kind == "RF" else [RANDOM_SEED]
            vals = []
            for s in seeds:
                pred = fit_predict(kind, fold.train_idx, fold.val_idx, s)
                vals.append(evaluate(y_all[fold.val_idx], pred)["macro_f1"])
            rows.append({"train": "A+B" if inc_B else "A", "fold": fold.name, "model": kind,
                         "macro_f1_val": float(np.mean(vals)), "sd_over_seeds": float(np.std(vals))})
val = pd.DataFrame(rows)
val.to_csv(f"{OUT}/tables/level1_validation.csv", index=False)
print("\n== Validation (Macro-F1 trên đủ 4 lớp, mỗi fold đều có đủ 4 lớp) ==")
print(val.round(4).to_string(index=False))

# ---------------------------------------------------------------------------
# Bước 2. Chọn tập huấn luyện theo quy tắc đã đăng ký
# ---------------------------------------------------------------------------
m = val[val.model.isin(["RF", "KNN"])].groupby("train")["macro_f1_val"].mean()
print("\nTrung bình Macro-F1 validation (RF,KNN x 2 fold):", m.round(4).to_dict())
include_B = bool(m["A+B"] - m["A"] >= 0.01)
print("Quy tắc: A+B nếu hơn A tối thiểu 0.01 -> chọn:", "A+B" if include_B else "A")

# ---------------------------------------------------------------------------
# Bước 3. Đánh giá test (phiên C) đúng một lần
# ---------------------------------------------------------------------------
tr, te = final_train_test(df, include_B)
X_tr, y_tr, X_te, y_te = X_all[tr], y_all[tr], X_all[te], y_all[te]
print("\nTrain:", np.bincount(y_tr, minlength=4).tolist(), "| Test:", np.bincount(y_te, minlength=4).tolist())

res, preds = {}, {}
for kind in ("RF", "KNN", "Hằng(0)"):
    preds[kind] = fit_predict(kind, tr, te)      # test chỉ được dùng ở bước này
    res[kind] = evaluate(y_te, preds[kind])

# Độ dao động của RF theo seed (cùng train/test)
rf_seed_scores = [evaluate(y_te, fit_predict("RF", tr, te, s))["macro_f1"] for s in RF_SEEDS]

# Thời gian chạy (cùng máy, cùng dữ liệu; trung vị 5 lần)
rt = {}
rt["RF"] = time_fit_predict(lambda: make_rf(RANDOM_SEED), X_tr, y_tr, X_te)
rt["KNN"] = time_fit_predict(lambda: make_knn(), X_tr, y_tr, X_te)

# ---------------------------------------------------------------------------
# Bước 4. Xuất kết quả
# ---------------------------------------------------------------------------
summary = []
for k, r in res.items():
    summary.append({
        "model": k, "macro_f1_present(0,2,3)": r["macro_f1"], "macro_f1_4cls": r["macro_f1_4cls"],
        "accuracy": r["accuracy"],
        **{f"P{c}": r["precision"][c] for c in CLASSES},
        **{f"R{c}": r["recall"][c] for c in CLASSES},
        **{f"F1_{c}": r["f1"][c] for c in CLASSES},
        "fit_s": rt.get(k, (np.nan, np.nan))[0], "predict_s": rt.get(k, (np.nan, np.nan))[1],
    })
S = pd.DataFrame(summary)
S.to_csv(f"{OUT}/tables/level1_test_summary.csv", index=False)
print("\n== Kết quả test (phiên C) ==")
print(S.round(4).to_string(index=False))
print("\nRF Macro-F1 theo 5 seed:", np.round(rf_seed_scores, 4).tolist(),
      "| trung bình %.4f, sd %.4f" % (np.mean(rf_seed_scores), np.std(rf_seed_scores)))
for k in ("RF", "KNN"):
    print(f"\nConfusion matrix {k} (hàng = thật 0..3, cột = dự đoán 0..3):\n", res[k]["cm"])
    pd.DataFrame(res[k]["cm"], index=[f"thật {c}" for c in CLASSES],
                 columns=[f"đoán {c}" for c in CLASSES]).to_csv(f"{OUT}/tables/level1_cm_{k}.csv")

# Lưu dự đoán để phân tích lỗi / demo
pd.DataFrame({"ts": df.loc[te, "ts"].values, "y_true": y_te, "pred_RF": preds["RF"],
              "pred_KNN": preds["KNN"]}).to_csv(f"{OUT}/predictions/level1_test_predictions.csv", index=False)

# Ghi cấu hình để tái lập
cfg = {"python": sys.version.split()[0], "sklearn": sklearn.__version__, "numpy": np.__version__,
       "pandas": pd.__version__, "platform": platform.platform(), "seed": RANDOM_SEED,
       "features": FEATURES, "train_option": "A+B" if include_B else "A",
       "train_counts": np.bincount(y_tr, minlength=4).tolist(), "test_counts": np.bincount(y_te, minlength=4).tolist(),
       "rf": "RandomForestClassifier(n_estimators=300, random_state=seed, other=default)",
       "knn": "StandardScaler -> KNeighborsClassifier(n_neighbors=5, other=default)"}
json.dump(cfg, open(f"{OUT}/level1_config.json", "w"), ensure_ascii=False, indent=2)

# Hình: confusion matrix
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
for ax, k in zip(axes, ("RF", "KNN")):
    cm = res[k]["cm"]
    ax.imshow(cm, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
    ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xlabel("nhãn dự đoán"); ax.set_ylabel("nhãn thật")
    ax.set_title(f"{k} — Macro-F1 (0,2,3) = {res[k]['macro_f1']:.3f}", fontsize=10)
fig.suptitle("Confusion matrix trên tập test = phiên C (lớp 1 không có trong test)", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, .94]); fig.savefig(f"{OUT}/figures/fig3_confusion_matrices_level1.png", dpi=150); plt.close(fig)

# Hình: recall từng lớp
fig, ax = plt.subplots(figsize=(6.5, 4))
w = 0.35; xs = np.arange(3)
for i, k in enumerate(("RF", "KNN")):
    ax.bar(xs + (i - .5) * w, [res[k]["recall"][c] for c in (0, 2, 3)], w, label=k)
ax.set_xticks(xs); ax.set_xticklabels(["lớp 0", "lớp 2", "lớp 3"]); ax.set_ylim(0, 1.05); ax.set_ylabel("recall")
ax.legend(); ax.grid(axis="y", alpha=.3)
ax.set_title("Recall từng lớp trên test (phiên C)", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig4_recall_per_class_level1.png", dpi=150); plt.close(fig)

# Hình: dòng thời gian thật vs dự đoán trên phiên C
t = df.loc[te, "ts"].values
fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
for ax, (lab, v) in zip(axes, (("Nhãn thật", y_te), ("RF", preds["RF"]), ("KNN", preds["KNN"]))):
    ax.step(t, v, where="post", lw=1.2); ax.set_ylabel(lab); ax.set_yticks([0, 1, 2, 3]); ax.grid(alpha=.3)
axes[-1].set_xlabel("thời gian (phiên C)")
fig.suptitle("Nhãn thật và dự đoán theo thời gian trên phiên C", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, .95]); fig.savefig(f"{OUT}/figures/fig5_timeline_pred_vs_true.png", dpi=150); plt.close(fig)
print("\nĐã lưu bảng/hình vào", OUT)
