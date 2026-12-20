# Đề 19 – Phân loại mức hiện diện trong phòng từ dữ liệu cảm biến IoT (RF vs KNN)

## 1. Chuẩn bị 
Cần Python 3.10 trở lên. Cấu trúc thư mục:
```
de19/
├── data/raw/Occupancy_Estimation.csv   <- tự đặt vào (tải từ UCI, id 864)
├── src/                                 <- mã nguồn
├── demo/app.py                          <- demo Streamlit
├── results/                             <- kết quả (có sẵn bản đã chạy; chạy lại sẽ ghi đè)
├── run_all.py, requirements.txt, README.md, PREREGISTRATION_G3.md
```
Cài thư viện (nên dùng môi trường ảo):
```
python -m venv .venv
.venv\Scripts\activate            (Windows)     |   source .venv/bin/activate   (macOS/Linux)
pip install -r requirements.txt
```

## 2. Chạy toàn bộ bằng một lệnh (khoảng 3–5 phút)
Mở terminal **tại thư mục gốc `de19`** (không phải trong `src`) và chạy:
```
python run_all.py
```
Tùy chọn: `--data duong_dan\Occupancy_Estimation.csv` nếu tệp dữ liệu để chỗ khác; `--from 6 --to 10` để chạy một đoạn các bước.
Mỗi bước in "xong (…s)" và ghi log vào `results/logs/`. Nếu có lỗi, script dừng và in 15 dòng cuối của log.

## 3. Chạy từng script riêng (khi cần)
Cũng từ thư mục gốc, đặt hai biến môi trường rồi chạy:
```
PowerShell:  $env:DATA_PATH="data/raw/Occupancy_Estimation.csv"; $env:PYTHONPATH="src"; python src/run_level1.py
bash/zsh:    export DATA_PATH=data/raw/Occupancy_Estimation.csv PYTHONPATH=src; python src/run_level1.py
```
Thứ tự bắt buộc giữa các script `run_*`: run_level1 → run_level2_search → run_level2_test → run_level3 → run_loeo → run_error_analysis
(run_level2_test và run_level3 đọc `results/best_config.json` do run_level2_search ghi; run_error_analysis đọc dự đoán do run_level2_test và run_loeo ghi).

## 4. Chức năng từng tệp trong `src/`
| Tệp | Chức năng | Đầu ra chính |
|---|---|---|
| common.py | Thư viện dùng chung (không chạy riêng): nạp dữ liệu, gán phiên A/B/C, chia validation/LOEO, pipeline RF/KNN, hàm đánh giá | – |
| audit_basic.py | G1: kích thước, giá trị thiếu, dòng trùng, thứ tự thời gian, khoảng cách lấy mẫu, phân bố lớp theo ngày | in ra màn hình |
| audit_sessions.py | G1: tách 3 phiên đo, các đoạn nhãn liên tiếp, độ liên tục của nhãn | in ra màn hình |
| audit_features.py | G1: thống kê đặc trưng, Spearman, dịch chuyển giữa phiên, kiểm tra CO2 slope | in ra màn hình |
| audit_acf_splits.py | G1: tự tương quan (ACF), mô phỏng rò rỉ khi chia ngẫu nhiên, đối chiếu các phương án chia tập | tables/acf_decorrelation.csv, split_options_class_counts.csv |
| audit_figures.py | G1: vẽ dòng thời gian nhãn theo phiên và đường ACF | figures/fig1…, fig2… |
| run_level1.py | Mức 1: chọn tập huấn luyện (A hay A+B) bằng validation; baseline RF/KNN; test phiên C | tables/level1_*, figures/fig3–5, predictions/level1_* |
| run_level2_search.py | Mức 2: tìm siêu tham số CHỈ bằng validation; ghi cấu hình đã chốt | results/best_config.json, tables/level2_validation_search.csv, fig6 |
| run_level2_test.py | Mức 2: test cấu hình đã chốt, 5 seed, block bootstrap, thời gian chạy | tables/level2_test_*, fig7, predictions/level2_* |
| run_level3.py | Mức 3: bỏ/giữ từng nhóm cảm biến; thiếu giá trị lúc suy luận | tables/level3_*, fig8 |
| run_loeo.py | Leave-one-episode-out (3 đợt) và ablation theo đợt | tables/loeo_*, fig9–10, predictions/loeo_oof_predictions.csv |
| run_error_analysis.py | Phân tích lỗi: lớp kề, khoảng cách tới điểm đổi nhãn, mức ánh sáng | tables/error_*, fig11 |
| diag_shift.py | Chẩn đoán dịch chuyển phân phối giữa phiên A và C (mô tả) | tables/diag_shift.txt (khi chuyển hướng đầu ra) |
| diag_extra.py | Spearman với nhãn, cặp đặc trưng tương quan cao, cửa sổ CO2 slope, trung vị theo phiên | tables/spearman_label.csv, … |
| make_diagrams.py | Vẽ hai hình minh họa (quy trình, vai trò các khối dữ liệu) | figures/fig_workflow.png, fig_split_design.png |

## 5. Demo
```
streamlit run demo/app.py
```
Demo chỉ đọc kết quả đã lưu (`results/predictions/loeo_oof_predictions.csv`, `results/tables/loeo_ablation_by_fold.csv`), không huấn luyện lại; cần chạy `run_all.py` ít nhất một lần (hoặc dùng sẵn thư mục `results/` kèm theo).
Đây là phát lại dữ liệu đã ghi, không phải hệ thống thời gian thực. Dự đoán của RF trong demo dùng seed 42.

## 6. Lỗi thường gặp
- `Không tìm thấy dữ liệu`: chưa đặt `Occupancy_Estimation.csv` vào `data/raw/` hoặc sai đường dẫn `--data`.
- `ModuleNotFoundError: common`: chạy script riêng mà chưa đặt `PYTHONPATH=src`, hoặc không đứng ở thư mục gốc.
- `FileNotFoundError: results/best_config.json`: chạy `run_level2_test.py` hoặc `run_level3.py` trước `run_level2_search.py`.
- Con số hơi khác sau khi chạy lại: chỉ thời gian chạy (fit/predict) thay đổi theo máy; các số khác phải giống hệt vì đã cố định seed.

## 7. Nguyên tắc
- Tập test (phiên C) không dùng để chọn tập huấn luyện, siêu tham số hay bộ đặc trưng (xem PREREGISTRATION_G3.md).
- Thời gian fit/predict phụ thuộc phần cứng: dùng số đo trên máy của bạn khi báo cáo.
