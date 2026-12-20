"""
common.py - Thành phần dùng chung cho Đề 19 (Room Occupancy Estimation).

Nội dung:
  1. Nạp dữ liệu và gán "phiên đo" (A, B, C) theo khoảng trống thời gian > 1 giờ.
  2. Định nghĩa nhóm cảm biến (dùng cho Mức 3) và bộ đặc trưng.
  3. Chia tập theo thời gian/phiên (đã được duyệt ở G1):
       - TEST  = phiên C (dùng đúng một lần ở cuối).
       - TRAIN/VAL = phiên A (+ tuỳ chọn phiên B). Validation theo đợt E1/E2 trong phiên A,
         cắt ở giữa quãng phòng trống dài, có khoảng đệm (gap) >= 2 giờ.
  4. Pipeline RF / KNN (mọi bước có học tham số nằm TRONG Pipeline -> không rò rỉ).
  5. Hàm đánh giá: Macro-F1, P/R/F1 từng lớp, confusion matrix, thời gian chạy.

Chạy thử: python src/common.py
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# Cấu hình (chỉnh đường dẫn tại đây hoặc bằng biến môi trường DATA_PATH)
# ----------------------------------------------------------------------------
DATA_PATH = os.environ.get("DATA_PATH", "data/raw/Occupancy_Estimation.csv")
RANDOM_SEED = 42                       # seed cố định cho mọi thao tác ngẫu nhiên
LABEL = "Room_Occupancy_Count"
CLASSES = [0, 1, 2, 3]                 # nhãn đã xác minh từ dữ liệu và tài liệu UCI
GAP = pd.Timedelta(hours=2)            # khoảng đệm quanh ranh giới cùng phiên (căn cứ ACF, G1)
SESSION_BREAK_S = 3600                 # khoảng trống > 1 giờ => sang phiên đo mới
CUT_E1_E2 = pd.Timestamp("2017-12-23 03:44:12")  # giữa quãng phòng trống ~16 giờ giữa 2 đợt có người

# Nhóm cảm biến (Mức 3 sẽ loại từng nhóm). Date/Time KHÔNG đưa vào mô hình.
SENSOR_GROUPS = {
    "Temp":  ["S1_Temp", "S2_Temp", "S3_Temp", "S4_Temp"],
    "Light": ["S1_Light", "S2_Light", "S3_Light", "S4_Light"],
    "Sound": ["S1_Sound", "S2_Sound", "S3_Sound", "S4_Sound"],
    "CO2":   ["S5_CO2", "S5_CO2_Slope"],
    "PIR":   ["S6_PIR", "S7_PIR"],
}
FEATURES = [c for g in SENSOR_GROUPS.values() for c in g]   # 16 đặc trưng


# ----------------------------------------------------------------------------
# 1. Nạp dữ liệu
# ----------------------------------------------------------------------------
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Đọc CSV, ghép Date+Time thành timestamp, sắp xếp theo thời gian, gán phiên A/B/C."""
    df = pd.read_csv(path)
    df["ts"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%Y/%m/%d %H:%M:%S")
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    dt = df["ts"].diff().dt.total_seconds()
    sess_id = (dt > SESSION_BREAK_S).fillna(False).cumsum()
    df["sess"] = sess_id.map({0: "A", 1: "B", 2: "C"})
    assert df["sess"].notna().all(), "Số phiên khác 3: kiểm tra lại dữ liệu"
    missing = [c for c in FEATURES + [LABEL] if c not in df.columns]
    assert not missing, f"Thiếu cột: {missing}"
    return df


# ----------------------------------------------------------------------------
# 2. Chia tập
# ----------------------------------------------------------------------------
@dataclass
class Fold:
    name: str
    train_idx: np.ndarray
    val_idx: np.ndarray


def make_validation_folds(df: pd.DataFrame, include_B: bool) -> list[Fold]:
    """Hai fold theo đợt trong phiên A: E1->E2 và E2->E1, bỏ các dòng cách điểm cắt < GAP.
    include_B=True: thêm phiên B (24 h phòng trống) vào phía train của cả hai fold."""
    a = df["sess"] == "A"
    e1 = a & (df["ts"] < CUT_E1_E2 - GAP)
    e2 = a & (df["ts"] >= CUT_E1_E2 + GAP)
    b = df["sess"] == "B"
    idx = lambda m: np.flatnonzero(m.values)
    f1 = Fold("E1->E2", idx(e1 | b) if include_B else idx(e1), idx(e2))
    f2 = Fold("E2->E1", idx(e2 | b) if include_B else idx(e2), idx(e1))
    return [f1, f2]


def final_train_test(df: pd.DataFrame, include_B: bool):
    """Tập huấn luyện cuối (A hoặc A+B) và tập test (phiên C)."""
    train_mask = df["sess"].isin(["A", "B"] if include_B else ["A"])
    test_mask = df["sess"] == "C"
    return np.flatnonzero(train_mask.values), np.flatnonzero(test_mask.values)


# ----------------------------------------------------------------------------
# 3. Mô hình (Pipeline => scaler chỉ fit trên train)
# ----------------------------------------------------------------------------
def make_rf(seed: int = RANDOM_SEED, imputer: bool = False, **kw) -> Pipeline:
    """Random Forest. Không cần chuẩn hoá nên không có bước scaler.
    imputer=True: thêm SimpleImputer(median) fit trên train, dùng cho thí nghiệm 'thiếu giá trị đo'."""
    params = dict(n_estimators=300, random_state=seed, n_jobs=-1)
    params.update(kw)
    steps = ([("imputer", SimpleImputer(strategy="median"))] if imputer else [])
    return Pipeline(steps + [("clf", RandomForestClassifier(**params))])


def make_knn(imputer: bool = False, **kw) -> Pipeline:
    """KNN: (imputer) -> chuẩn hoá z-score (fit trên train) -> KNN. Mặc định k=5 cho baseline."""
    params = dict(n_neighbors=5)
    params.update(kw)
    steps = ([("imputer", SimpleImputer(strategy="median"))] if imputer else [])
    return Pipeline(steps + [("scaler", StandardScaler()), ("clf", KNeighborsClassifier(**params))])


# ----------------------------------------------------------------------------
# 3b. Tiện ích cho Mức 3 và LOEO
# ----------------------------------------------------------------------------
def cols_without(group: str) -> list[str]:
    """Bộ đặc trưng sau khi loại toàn bộ một nhóm cảm biến."""
    return [c for g, cs in SENSOR_GROUPS.items() if g != group for c in cs]


def cols_only(group: str) -> list[str]:
    """Bộ đặc trưng chỉ gồm một nhóm cảm biến."""
    return list(SENSOR_GROUPS[group])


def make_loeo_folds(df: pd.DataFrame) -> list[Fold]:
    """Leave-one-episode-out trên 3 đợt có người: E1, E2 (trong phiên A) và C.
    Huấn luyện: các đợt còn lại + phiên B (toàn lớp 0). Giữa E1 và E2 bỏ khoảng đệm GAP mỗi phía.
    Fold giữ C: huấn luyện = toàn bộ A+B (trùng với test chính)."""
    a, b, c = (df["sess"] == "A"), (df["sess"] == "B"), (df["sess"] == "C")
    e1 = a & (df["ts"] < CUT_E1_E2 - GAP)
    e2 = a & (df["ts"] >= CUT_E1_E2 + GAP)
    idx = lambda m: np.flatnonzero(m.values)
    return [
        Fold("hold-out E1", idx(e2 | b | c), idx(e1)),
        Fold("hold-out E2", idx(e1 | b | c), idx(e2)),
        Fold("hold-out C",  idx(a | b),      idx(c)),
    ]


def fast_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-F1 trên các lớp có mặt trong y_true (cài bằng numpy để chạy bootstrap nhanh)."""
    f1s = []
    for k in CLASSES:
        tp = np.sum((y_true == k) & (y_pred == k))
        fp = np.sum((y_true != k) & (y_pred == k))
        fn = np.sum((y_true == k) & (y_pred != k))
        if tp + fn == 0:          # lớp không có mặt trong y_true -> bỏ qua
            continue
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


# ----------------------------------------------------------------------------
# 4. Đánh giá
# ----------------------------------------------------------------------------
def evaluate(y_true, y_pred) -> dict:
    """Chỉ tiêu chính: Macro-F1 trên các lớp CÓ MẶT trong y_true.
    (Test phiên C không có lớp 1 nên Macro-F1 chính = trung bình F1 của lớp 0,2,3.)
    Ngoài ra trả về Macro-F1 trên đủ 4 lớp (zero_division=0) để minh bạch."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    present = sorted(set(y_true.tolist()))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    return {
        "present_labels": present,
        "macro_f1": f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
        "macro_f1_4cls": f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": dict(zip(CLASSES, p)),
        "recall": dict(zip(CLASSES, r)),
        "f1": dict(zip(CLASSES, f)),
        "support": dict(zip(CLASSES, s)),
        "cm": confusion_matrix(y_true, y_pred, labels=CLASSES),  # hàng = thật, cột = dự đoán
    }


def time_fit_predict(make_model, X_tr, y_tr, X_te, repeats: int = 5):
    """Đo riêng thời gian fit và predict (trung vị của nhiều lần chạy, giây)."""
    fit_t, pred_t = [], []
    for _ in range(repeats):
        m = make_model()
        t0 = time.perf_counter(); m.fit(X_tr, y_tr); fit_t.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); m.predict(X_te); pred_t.append(time.perf_counter() - t0)
    return float(np.median(fit_t)), float(np.median(pred_t))


if __name__ == "__main__":
    d = load_data()
    print("Phiên:", d["sess"].value_counts().sort_index().to_dict())
    for inc in (False, True):
        for fo in make_validation_folds(d, inc):
            ytr = d.iloc[fo.train_idx][LABEL].value_counts().reindex(CLASSES, fill_value=0).tolist()
            yva = d.iloc[fo.val_idx][LABEL].value_counts().reindex(CLASSES, fill_value=0).tolist()
            print(f"include_B={inc} {fo.name}: train {ytr} | val {yva}")
    tr, te = final_train_test(d, include_B=False)
    print("Test (phiên C):", d.iloc[te][LABEL].value_counts().reindex(CLASSES, fill_value=0).tolist())
