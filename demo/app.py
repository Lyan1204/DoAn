"""
Demo Đề 19: phát lại kết quả dự đoán của RF/KNN theo thời gian (chỉ đọc kết quả đã lưu, không huấn luyện lại).
Chạy:  streamlit run demo/app.py      (từ thư mục gốc dự án, sau khi đã chạy các script trong src/)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
CLASSES = [0, 1, 2, 3]
MODELS = {"RF (đã chọn)": "RF tuned", "KNN (đã chọn)": "KNN tuned", "RF baseline": "RF baseline (300 cây)",
          "KNN baseline (k=5)": "KNN baseline (k=5)", "Mô hình hằng": "Hằng"}
FOLDS = {"Giữ lại phiên C (test chính)": "hold-out C", "Giữ lại đợt E1": "hold-out E1", "Giữ lại đợt E2": "hold-out E2"}

st.set_page_config(page_title="Demo Nguyễn Ngọc Luân 66131914", layout="wide")
st.title("Phân loại mức hiện diện trong phòng từ dữ liệu cảm biến IoT")
st.caption("Phát lại dữ liệu đã ghi: không phải hệ thống thời gian thực. Dự đoán là kết quả ngoài fold của leave-one-episode-out (seed 42).")


@st.cache_data
def load():
    oof = pd.read_csv(ROOT / "results/predictions/loeo_oof_predictions.csv", parse_dates=["ts"])
    abl = pd.read_csv(ROOT / "results/tables/loeo_ablation_by_fold.csv")
    return oof, abl


oof, abl = load()
with st.sidebar:
    fold_name = st.selectbox("Đợt được giữ lại làm test", list(FOLDS))
    model_name = st.selectbox("Mô hình", list(MODELS))
fold, col = FOLDS[fold_name], MODELS[model_name]
d = oof[oof.fold == fold].sort_values("ts").reset_index(drop=True)
y, p = d.y_true.values, d[col].values
present = sorted(set(y.tolist()))

tab1, tab2 = st.tabs(["Phát lại theo thời gian", "Vai trò nhóm cảm biến (ablation)"])
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Macro-F1 (lớp có mặt trong test)", f"{f1_score(y, p, labels=present, average='macro', zero_division=0):.3f}")
    c2.metric("Accuracy", f"{(y == p).mean():.3f}")
    c3.metric("Số mẫu", f"{len(d):,}".replace(",", "."))
    k = st.slider("Thời điểm phát lại (số mẫu đã qua)", 1, len(d), len(d))
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.step(d.ts[:k], y[:k], where="post", label="nhãn thật", lw=2)
    ax.step(d.ts[:k], p[:k], where="post", label=f"dự đoán: {model_name}", lw=1.4, alpha=.85)
    ax.set_xlim(d.ts.min(), d.ts.max()); ax.set_yticks(CLASSES); ax.set_ylabel("số người"); ax.legend(loc="upper right"); ax.grid(alpha=.3)
    st.pyplot(fig)
    now = d.iloc[k - 1]
    st.write(f"Tại {now.ts:%d/%m/%Y %H:%M:%S}: nhãn thật = **{int(now.y_true)}**, dự đoán = **{int(now[col])}**")
    cm = confusion_matrix(y, p, labels=CLASSES)
    fig2, ax2 = plt.subplots(figsize=(4, 3.4))
    ax2.imshow(cm, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax2.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax2.set_xticks(CLASSES); ax2.set_yticks(CLASSES); ax2.set_xlabel("dự đoán"); ax2.set_ylabel("thật")
    st.pyplot(fig2)
with tab2:
    kind = "RF" if model_name.startswith("RF") else "KNN"
    t = abl[(abl.model == kind) & (abl.fold == fold)].set_index("variant")[["macro_f1", "delta"]]
    t.columns = ["Macro-F1", "Δ so với đủ 16 đặc trưng"]
    st.caption(f"Cấu hình đã chọn của {kind}; đợt giữ lại: {fold_name}. Ablation là phân tích mô tả, không dùng để chọn đặc trưng.")
    st.dataframe(t.style.format("{:+.3f}", subset=["Δ so với đủ 16 đặc trưng"]).format("{:.3f}", subset=["Macro-F1"]))
