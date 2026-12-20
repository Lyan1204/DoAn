"""
run_all.py - Chạy toàn bộ quy trình của Đề 19 bằng một lệnh (từ thư mục gốc dự án).

    python run_all.py                       # chạy tất cả (khoảng 5 phút)
    python run_all.py --data đường\\dẫn\\Occupancy_Estimation.csv
    python run_all.py --from 6 --to 10      # chỉ chạy các bước 6..10 (xem danh sách bên dưới)

Mỗi bước ghi log vào results/logs/. Dừng ngay ở bước đầu tiên bị lỗi.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("G1  Kiểm toán cơ bản", "audit_basic.py"),
    ("G1  Phiên đo và đoạn nhãn", "audit_sessions.py"),
    ("G1  Thống kê đặc trưng", "audit_features.py"),
    ("G1  ACF và các phương án chia tập", "audit_acf_splits.py"),
    ("G1  Hình dòng thời gian và ACF", "audit_figures.py"),
    ("Mức 1  Baseline RF/KNN", "run_level1.py"),
    ("Mức 2  Tìm siêu tham số (chỉ validation)", "run_level2_search.py"),
    ("Mức 2  Đánh giá test + bootstrap", "run_level2_test.py"),
    ("Mức 3  Ablation theo nhóm cảm biến", "run_level3.py"),
    ("LOEO  Leave-one-episode-out", "run_loeo.py"),
    ("Phân tích lỗi", "run_error_analysis.py"),
    ("Chẩn đoán dịch chuyển phân phối", "diag_shift.py"),
    ("Số liệu mô tả bổ sung", "diag_extra.py"),
    ("Hình minh họa quy trình", "make_diagrams.py"),
]

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(ROOT / "data" / "raw" / "Occupancy_Estimation.csv"))
ap.add_argument("--from", dest="first", type=int, default=1)
ap.add_argument("--to", dest="last", type=int, default=len(STEPS))
a = ap.parse_args()

if not Path(a.data).is_file():
    sys.exit(f"Không tìm thấy dữ liệu: {a.data}\nHãy đặt Occupancy_Estimation.csv vào data/raw/ hoặc dùng --data.")
for d in ("tables", "figures", "predictions", "logs"):
    (ROOT / "results" / d).mkdir(parents=True, exist_ok=True)
env = dict(os.environ, DATA_PATH=a.data, PYTHONPATH=str(ROOT / "src"), PYTHONUTF8="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
t_all = time.time()
for i, (name, script) in enumerate(STEPS, 1):
    if not a.first <= i <= a.last:
        continue
    t0 = time.time()
    print(f"[{i:2d}/{len(STEPS)}] {name} ({script}) ...", end=" ", flush=True)
    r = subprocess.run([sys.executable, str(ROOT / "src" / script)], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
    (ROOT / "results" / "logs" / f"{script[:-3]}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode != 0:
        print("LỖI")
        print("\n".join((r.stdout + r.stderr).strip().splitlines()[-15:]))
        sys.exit(f"Dừng ở bước {i}. Xem results/logs/{script[:-3]}.log")
    print(f"xong ({time.time() - t0:.0f}s)")
print(f"Hoàn tất sau {time.time() - t_all:.0f}s. Kết quả ở results/tables, results/figures, results/predictions.")
