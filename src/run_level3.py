"""
run_level3.py - Mức 3: vai trò của từng nhóm cảm biến và độ bền khi thiếu cảm biến.

Hai thí nghiệm TÁCH BIỆT (không gộp bảng):
  (A) Loại nhóm khỏi bộ đặc trưng rồi HUẤN LUYỆN LẠI:
        - drop-one : bỏ lần lượt từng nhóm (5 biến thể)
        - keep-only: chỉ giữ một nhóm (5 biến thể)
      -> trả lời "nhóm nào mang thông tin".
  (B) Thiếu giá trị đo lúc SUY LUẬN: huấn luyện trên đủ đặc trưng, lúc dự đoán thay một nhóm bằng NaN,
      Imputer (trung vị, fit trên train) điền lại
      -> trả lời "mô hình đã huấn luyện chịu được mất một nhóm cảm biến đến đâu".

Quy ước (đã đăng ký trước): dùng cấu hình đã chốt ở Mức 2 cho mọi biến thể; RF lấy trung bình 5 seed;
đánh giá trên test phiên C; kèm Macro-F1 validation (seed 42, 2 fold) để so trong-phiên với ngoài-phiên.
Ablation là phân tích MÔ TẢ, không dùng để chọn bộ đặc trưng cuối.

Chạy: PYTHONPATH=src python src/run_level3.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (FEATURES, LABEL, RANDOM_SEED, SENSOR_GROUPS, cols_only, cols_without, evaluate,
                    final_train_test, load_data, make_knn, make_rf, make_validation_folds)

OUT = "results"
SEEDS = [42, 43, 44, 45, 46]
cfg = json.load(open(f"{OUT}/best_config.json", encoding="utf-8"))
df = load_data()
tr, te = final_train_test(df, include_B=True)
folds = make_validation_folds(df, include_B=True)
y_all = df[LABEL].values
GROUPS = list(SENSOR_GROUPS)


def factory(kind, seed=RANDOM_SEED, imputer=False):
    if kind == "RF":
        return make_rf(seed, imputer=imputer, **cfg["RF"]["params"])
    return make_knn(imputer=imputer, **cfg["KNN"]["params"])


def run(kind, cols):
    """Huấn luyện trên A+B với bộ cột `cols`, trả về chỉ tiêu test (RF: trung bình 5 seed) + validation."""
    X = df[cols].values
    seeds = SEEDS if kind == "RF" else [RANDOM_SEED]
    f1s, rec = [], []
    for s in seeds:
        m = factory(kind, s).fit(X[tr], y_all[tr])
        r = evaluate(y_all[te], m.predict(X[te]))
        f1s.append(r["macro_f1"]); rec.append([r["recall"][c] for c in (0, 2, 3)])
    # validation (seed 42) để đối chiếu trong-phiên
    v = []
    for f in folds:
        m = factory(kind, RANDOM_SEED).fit(X[f.train_idx], y_all[f.train_idx])
        v.append(evaluate(y_all[f.val_idx], m.predict(X[f.val_idx]))["macro_f1"])
    rec = np.mean(rec, axis=0)
    return {"test_macro_f1": float(np.mean(f1s)), "test_sd": float(np.std(f1s)),
            "R0": rec[0], "R2": rec[1], "R3": rec[2], "val_macro_f1": float(np.mean(v)), "n_features": len(cols)}


# ---------------- (A) loại nhóm / chỉ giữ một nhóm ----------------
variants = [("full", "đủ 16 đặc trưng", FEATURES)]
variants += [("drop-one", f"bỏ {g}", cols_without(g)) for g in GROUPS]
variants += [("keep-only", f"chỉ {g}", cols_only(g)) for g in GROUPS]
rows = []
for kind in ("RF", "KNN"):
    for typ, name, cols in variants:
        rows.append({"model": kind, "type": typ, "variant": name, **run(kind, cols)})
A = pd.DataFrame(rows)
for kind in ("RF", "KNN"):
    base_t = A[(A.model == kind) & (A.type == "full")].test_macro_f1.iloc[0]
    base_v = A[(A.model == kind) & (A.type == "full")].val_macro_f1.iloc[0]
    m = A.model == kind
    A.loc[m, "delta_test"] = A.loc[m, "test_macro_f1"] - base_t
    A.loc[m, "delta_val"] = A.loc[m, "val_macro_f1"] - base_v
A.to_csv(f"{OUT}/tables/level3_ablation.csv", index=False)
pd.set_option("display.width", 220)
print("== (A) Ablation: test = phiên C (RF: TB 5 seed); val = TB 2 fold, seed 42 ==")
print(A.round(4).to_string(index=False))

# ---------------- (B) thiếu giá trị đo lúc suy luận ----------------
X = df[FEATURES].values
brow = []
for kind in ("RF", "KNN"):
    seeds = SEEDS if kind == "RF" else [RANDOM_SEED]
    models = [factory(kind, s, imputer=True).fit(X[tr], y_all[tr]) for s in seeds]
    for g in [None] + GROUPS:
        Xt = X[te].copy()
        if g is not None:
            Xt[:, [FEATURES.index(c) for c in SENSOR_GROUPS[g]]] = np.nan
        rs = [evaluate(y_all[te], m.predict(Xt)) for m in models]
        f1 = [r["macro_f1"] for r in rs]
        brow.append({"model": kind, "missing_group": "không thiếu" if g is None else g,
                     "test_macro_f1": float(np.mean(f1)), "sd": float(np.std(f1)),
                     "R0": float(np.mean([r["recall"][0] for r in rs])),
                     "R2": float(np.mean([r["recall"][2] for r in rs])),
                     "R3": float(np.mean([r["recall"][3] for r in rs]))})
Bt = pd.DataFrame(brow)
for kind in ("RF", "KNN"):
    m = Bt.model == kind
    Bt.loc[m, "delta"] = Bt.loc[m, "test_macro_f1"] - Bt[m & (Bt.missing_group == "không thiếu")].test_macro_f1.iloc[0]
Bt.to_csv(f"{OUT}/tables/level3_missing_at_inference.csv", index=False)
print("\n== (B) Thiếu giá trị đo lúc suy luận (huấn luyện đủ đặc trưng; imputer trung vị) ==")
print(Bt.round(4).to_string(index=False))

# ---------------- Hình 8 ----------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
w = .38; xs = np.arange(len(GROUPS))
for i, kind in enumerate(("RF", "KNN")):
    d = A[(A.model == kind) & (A.type == "drop-one")].set_index("variant")
    axes[0].bar(xs + (i - .5) * w, [d.loc[f"bỏ {g}", "delta_test"] for g in GROUPS], w, label=kind)
axes[0].axhline(0, c="k", lw=.8); axes[0].set_xticks(xs); axes[0].set_xticklabels(GROUPS)
axes[0].set_ylabel("Δ Macro-F1 so với đủ đặc trưng"); axes[0].set_title("(a) Bỏ một nhóm — test (phiên C)", fontsize=10)
axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=.3)
for i, kind in enumerate(("RF", "KNN")):
    d = A[(A.model == kind) & (A.type == "keep-only")].set_index("variant")
    axes[1].bar(xs + (i - .5) * w, [d.loc[f"chỉ {g}", "test_macro_f1"] for g in GROUPS], w, label=kind)
    full = A[(A.model == kind) & (A.type == "full")].test_macro_f1.iloc[0]
    axes[1].axhline(full, ls="--", lw=1, c=f"C{i}")
axes[1].set_xticks(xs); axes[1].set_xticklabels(GROUPS); axes[1].set_ylabel("Macro-F1 test")
axes[1].set_title("(b) Chỉ giữ một nhóm (đường nét đứt = đủ đặc trưng)", fontsize=10); axes[1].grid(axis="y", alpha=.3)
for i, kind in enumerate(("RF", "KNN")):
    d = Bt[(Bt.model == kind) & (Bt.missing_group != "không thiếu")].set_index("missing_group")
    axes[2].bar(xs + (i - .5) * w, [d.loc[g, "delta"] for g in GROUPS], w, label=kind)
axes[2].axhline(0, c="k", lw=.8); axes[2].set_xticks(xs); axes[2].set_xticklabels(GROUPS)
axes[2].set_title("(c) Thiếu giá trị nhóm lúc suy luận — Δ Macro-F1", fontsize=10); axes[2].grid(axis="y", alpha=.3)
fig.suptitle("Vai trò của các nhóm cảm biến và độ bền khi thiếu cảm biến (test = phiên C)", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, .94]); fig.savefig(f"{OUT}/figures/fig8_level3_ablation.png", dpi=150); plt.close(fig)
print("\nĐã lưu.")
