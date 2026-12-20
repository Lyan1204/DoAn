"""
diag_shift.py - Chẩn đoán MÔ TẢ (không dùng để chọn mô hình): vì sao điểm test phiên C thấp hơn validation?
So sánh phân phối đặc trưng của lớp 2 và lớp 3 giữa phiên A và phiên C.
Chạy: PYTHONPATH=src python src/diag_shift.py
"""
import pandas as pd
from common import load_data, LABEL
pd.set_option('display.width', 200)
df = load_data()
cols = ['S1_Light', 'S2_Light', 'S3_Light', 'S1_Sound', 'S5_CO2', 'S5_CO2_Slope', 'S6_PIR', 'S7_PIR', 'S1_Temp']
for lab in (2, 3):
    for s in ('A', 'C'):
        g = df[(df.sess == s) & (df[LABEL] == lab)]
        print(f"\nlớp {lab}, phiên {s} (n={len(g)}): phân vị 25/50/75")
        print(g[cols].quantile([.25, .5, .75]).round(2).to_string())
print("\nTỉ lệ mẫu lớp 3 có S1_Light<20 và S2_Light<20:")
for s in ('A', 'C'):
    g = df[(df.sess == s) & (df[LABEL] == 3)]
    print(f"  phiên {s}: {((g.S1_Light < 20) & (g.S2_Light < 20)).mean():.3f}")
for s in ('A', 'C'):
    g = df[df.sess == s]
    print(f"Phiên {s}: CO2 dòng đầu = {int(g.S5_CO2.iloc[0])}; CO2 tối đa khi lớp 3 = {int(g[g[LABEL]==3].S5_CO2.max())}")
