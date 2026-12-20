"""
diag_extra.py - Các số liệu chẩn đoán dùng trong báo cáo (đều ghi ra results/tables/).

1. spearman_label.csv        : tương quan hạng Spearman giữa từng đặc trưng và nhãn.
2. high_corr_pairs.csv       : cặp đặc trưng có |Spearman| >= 0.9.
3. co2_slope_window_check.csv: tương quan giữa cột S5_CO2_Slope và độ dốc hồi quy tuyến tính của S5_CO2
                               trên cửa sổ 25 mẫu (lùi, tiến, giữa) trong từng phiên.
4. shift_medians.csv         : trung vị một số đặc trưng theo (phiên, lớp) và tỉ lệ mẫu ánh sáng thấp.
5. sampling_gaps.csv         : phân loại khoảng cách giữa hai bản ghi liên tiếp trong cùng phiên.

Chạy: PYTHONPATH=src python src/diag_extra.py
"""
import numpy as np
import pandas as pd

from common import FEATURES, LABEL, load_data

OUT = "results/tables"
df = load_data()

# 1. Spearman với nhãn
sp = df[FEATURES + [LABEL]].corr(method="spearman")[LABEL].drop(LABEL)
sp = sp.reindex(sp.abs().sort_values(ascending=False).index).rename("spearman_with_label").reset_index()
sp.columns = ["feature", "spearman_with_label"]
sp.to_csv(f"{OUT}/spearman_label.csv", index=False)

# 2. Cặp đặc trưng tương quan cao
c = df[FEATURES].corr(method="spearman")
pairs = [(a, b, c.loc[a, b]) for i, a in enumerate(FEATURES) for b in FEATURES[i + 1:] if abs(c.loc[a, b]) >= 0.9]
pd.DataFrame(pairs, columns=["feature_a", "feature_b", "spearman"]).to_csv(f"{OUT}/high_corr_pairs.csv", index=False)

# 3. Cửa sổ của S5_CO2_Slope
W = 25
rows = []
for sess, g in df.groupby("sess"):
    t = (g["ts"] - g["ts"].iloc[0]).dt.total_seconds().values
    co2 = g["S5_CO2"].values.astype(float)
    sl = g["S5_CO2_Slope"].values
    n = len(g)
    slope = lambda a, b: np.polyfit(t[a:b], co2[a:b], 1)[0]
    back = np.full(n, np.nan); fwd = np.full(n, np.nan); cen = np.full(n, np.nan)
    h = W // 2
    for i in range(n):
        if i - W + 1 >= 0: back[i] = slope(i - W + 1, i + 1)
        if i + W <= n: fwd[i] = slope(i, i + W)
        if i - h >= 0 and i + h + 1 <= n: cen[i] = slope(i - h, i + h + 1)
    corr = lambda a: float(np.corrcoef(a[~np.isnan(a)], sl[~np.isnan(a)])[0, 1])
    rows.append({"session": sess, "n": n, "corr_backward_25": corr(back), "corr_forward_25": corr(fwd), "corr_centered_25": corr(cen)})
pd.DataFrame(rows).to_csv(f"{OUT}/co2_slope_window_check.csv", index=False)

# 4. Trung vị theo phiên và lớp
cols = ["S1_Light", "S2_Light", "S5_CO2", "S1_Sound", "S6_PIR", "S7_PIR", "S1_Temp"]
med = df.groupby(["sess", LABEL])[cols].median().reset_index()
med["n"] = df.groupby(["sess", LABEL]).size().values
low = df.assign(low_light=(df.S1_Light < 20) & (df.S2_Light < 20)).groupby(["sess", LABEL]).low_light.mean().values
med["frac_low_light"] = low
med.to_csv(f"{OUT}/shift_medians.csv", index=False)

# 5. Khoảng cách lấy mẫu trong phiên
dt = df["ts"].diff().dt.total_seconds()
within = dt.where(df["sess"].eq(df["sess"].shift(1))).dropna()
cat = pd.cut(within, [0, 40, 70, 100, 400, 5000], labels=["30–31 s", "61–62 s", "92 s", "154–215 s", "1532 s"])
cat.value_counts().sort_index().rename("n").reset_index().to_csv(f"{OUT}/sampling_gaps.csv", index=False)
print("Spearman (top 5):\n", sp.head(5).round(3).to_string(index=False))
print("\nCO2 slope window check:\n", pd.DataFrame(rows).round(4).to_string(index=False))
print("\nKhoảng cách lấy mẫu:\n", cat.value_counts().sort_index().to_string())
