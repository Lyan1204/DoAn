# Đăng ký trước thí nghiệm G3 (viết TRƯỚC khi chạy Mức 2, Mức 3, LOEO)

Mục đích: chứng minh các lựa chọn không được điều chỉnh sau khi nhìn kết quả test.

## Dữ liệu và chia tập 
- Test chính: phiên C (2.045 mẫu). Train cuối: A+B (đã chọn ở G2 theo quy tắc đăng ký trước).
- Validation: hai fold theo đợt trong phiên A (E1->E2, E2->E1), cắt tại 2017-12-23 03:44:12, gap 2 giờ mỗi phía, phiên B luôn nằm ở phía train.
- Đặc trưng: 16 cột cảm biến; không dùng Date/Time.

## Mức 2 – tối ưu siêu tham số (CHỈ dùng validation; không đọc nhãn test)
- Chỉ tiêu chọn: trung bình Macro-F1 (đủ 4 lớp) của 2 fold validation.
- KNN: k ∈ {1,3,5,7,11,15,21,31,51}; weights ∈ {uniform, distance}; metric ∈ {euclidean, manhattan} (36 cấu hình). Có StandardScaler trong Pipeline.
- RF: n_estimators ∈ {100,300}; max_depth ∈ {None,5,10,20}; min_samples_leaf ∈ {1,5,20}; class_weight ∈ {None,'balanced'} (48 cấu hình); seed 42 khi tìm kiếm.
- Quy tắc chọn: Macro-F1 trung bình cao nhất; nếu hòa (chênh < 1e-4) chọn cấu hình đứng trước trong thứ tự lưới (đơn giản hơn).
- Sau khi chốt, ghi results/best_config.json rồi mới chạy đánh giá test.
- Đánh giá test cho cấu hình đã chốt: RF lấy trung bình 5 seed (42–46) và báo seed 42; KNN xác định.

## Mức 3 – loại nhóm cảm biến
- Nhóm: Temp (S1–S4), Light (S1–S4), Sound (S1–S4), CO2 (S5_CO2, S5_CO2_Slope), PIR (S6, S7).
- Cấu hình mô hình: dùng cấu hình đã chốt ở Mức 2 cho mọi biến thể (không tune lại từng biến thể).
- Biến thể: đủ đặc trưng; loại từng nhóm (5); chỉ giữ một nhóm (5).
- Đánh giá trên test phiên C (RF: trung bình 5 seed). Kết quả ablation là phân tích mô tả, KHÔNG dùng để chọn bộ đặc trưng cuối.
- Bảng riêng “thiếu giá trị đo lúc suy luận”: huấn luyện trên đủ đặc trưng, lúc dự đoán thay giá trị của một nhóm bằng NaN rồi điền trung vị của train (SimpleImputer fit trên train). Không gộp với bảng loại nhóm.

## Leave-one-episode-out (LOEO)
- Ba đợt: E1, E2 (trong phiên A), C. Mỗi fold giữ một đợt làm test, huấn luyện trên các đợt còn lại + phiên B; gap 2 giờ giữa E1 và E2.
- Fold giữ C trùng với test chính (huấn luyện A+B).
- Hai bộ cấu hình: baseline (Mức 1) và đã chốt ở Mức 2. Lưu ý: cấu hình Mức 2 được chọn trên chính E1/E2 nên kết quả fold E1/E2 của nó không độc lập; fold C là độc lập.
- Chỉ tiêu: Macro-F1 trên lớp có mặt trong mỗi fold, recall từng lớp, Macro-F1 gộp (pooled) trên đủ 4 lớp.

## Độ bất định và phân tích lỗi
- Block bootstrap (khối ≈ 30 phút ≈ 59 mẫu, 2.000 lần, seed 42) cho Macro-F1 trên test C và cho hiệu RF − KNN.
- Phân tích lỗi: lỗi theo lớp, theo đợt, theo khoảng cách tới điểm đổi nhãn, tỉ lệ nhầm lớp kề nhau.

## Cam kết
- Không dùng test để chọn siêu tham số, bộ đặc trưng hay tập huấn luyện.
- Mọi con số trong báo cáo truy ngược được về tệp trong results/.
