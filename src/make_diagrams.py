"""
make_diagrams.py - Hai hình minh họa cho báo cáo (không phải kết quả thực nghiệm):
  fig_workflow.png      : quy trình thực hiện đề tài.
  fig_split_design.png  : vai trò của từng khối dữ liệu (E1, vùng đệm, E2, B, C) trong từng giao thức đánh giá.
Chạy: PYTHONPATH=src python src/make_diagrams.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams["font.family"] = "DejaVu Sans"
OUT = "results/figures"


# ---------------- Quy trình ----------------
def box(ax, x, y, w, h, text, fc="#e8f0fe", ec="#3b5bdb"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.6, wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.4, color="#444"))


fig, ax = plt.subplots(figsize=(11, 5.2))
ax.set_xlim(0, 11); ax.set_ylim(0, 5.2); ax.axis("off")
w, h = 2.25, 1.15
row1 = [("Dữ liệu UCI\n(Occupancy_Estimation.csv)\n10.129 dòng × 19 cột", "#fff4e6", "#e8590c"),
        ("Kiểm toán dữ liệu\nphiên đo, phân bố lớp,\ntự tương quan (ACF)", "#e8f0fe", "#3b5bdb"),
        ("Thiết kế chia tập\ntest = phiên C\nvalidation theo đợt E1/E2", "#e8f0fe", "#3b5bdb"),
        ("Pipeline\n(Scaler chỉ fit trên train)\nRF và KNN cùng đặc trưng", "#e8f0fe", "#3b5bdb")]
xs = [0.2, 2.95, 5.7, 8.45]
for (t, fc, ec), x in zip(row1, xs):
    box(ax, x, 3.5, w, h, t, fc, ec)
for x in xs[:-1]:
    arrow(ax, x + w, 4.07, x + w + 0.45, 4.07)
row2 = [("Mức 1\nbaseline RF/KNN\nMacro-F1, ma trận nhầm lẫn", "#e6fcf5", "#0b7285"),
        ("Mức 2\nchọn k, số cây, độ sâu\nbằng validation", "#e6fcf5", "#0b7285"),
        ("Mức 3\nloại nhóm cảm biến\n(+ thiếu giá trị đo)", "#e6fcf5", "#0b7285"),
        ("Bổ sung\nLOEO, bootstrap,\nphân tích lỗi", "#e6fcf5", "#0b7285")]
for (t, fc, ec), x in zip(row2, xs):
    box(ax, x, 1.55, w, h, t, fc, ec)
for x in xs[:-1]:
    arrow(ax, x + w, 2.12, x + w + 0.45, 2.12)
ax.plot([xs[3] + w / 2, xs[3] + w / 2], [3.5, 3.1], c="#444", lw=1.4)
ax.plot([xs[3] + w / 2, xs[0] + w / 2], [3.1, 3.1], c="#444", lw=1.4)
arrow(ax, xs[0] + w / 2, 3.1, xs[0] + w / 2, 2.7)
box(ax, 2.95, 0.15, 5.0, 0.85, "Sản phẩm: báo cáo 5 chương, slide trình bày, demo,\nmã nguồn + hướng dẫn tái lập", "#fff9db", "#e67700")
ax.plot([xs[3] + w / 2, xs[3] + w / 2], [1.55, 0.575], c="#444", lw=1.4)
arrow(ax, xs[3] + w / 2, 0.575, 7.97, 0.575)
ax.text(0.2, 0.55, "Đăng ký trước kế hoạch thí nghiệm\n(không dùng test để chọn tham số,\nđặc trưng hay tập huấn luyện)", fontsize=8, color="#666", va="center")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_workflow.png", dpi=150); plt.close(fig)

# ---------------- Vai trò các khối dữ liệu ----------------
cols = ["E1\n(1.662 mẫu*)", "vùng đệm\n(±2 giờ quanh\nđiểm cắt)", "E2\n(3.178 mẫu*)", "phiên B\n(2.779 mẫu)", "phiên C\n(2.045 mẫu)"]
rows = [
    ("Validation, fold 1 (E1→E2)", ["train", "bỏ", "val", "train", "không dùng"]),
    ("Validation, fold 2 (E2→E1)", ["val", "bỏ", "train", "train", "không dùng"]),
    ("Đánh giá chính (Mức 1–3)\n= LOEO giữ lại C", ["train", "train", "train", "train", "test"]),
    ("LOEO giữ lại E1", ["test", "bỏ", "train", "train", "train"]),
    ("LOEO giữ lại E2", ["train", "bỏ", "test", "train", "train"]),
]
color = {"train": "#a5d8ff", "val": "#ffd8a8", "test": "#ffa8a8", "bỏ": "#ced4da", "không dùng": "#f1f3f5"}
fig, ax = plt.subplots(figsize=(11, 4.6))
cw, rh, x0, y0 = 1.7, 0.62, 2.6, 0.2
ax.set_xlim(0, x0 + cw * 5 + 0.2); ax.set_ylim(0, y0 + rh * (len(rows) + 1) + 0.6); ax.axis("off")
top = y0 + rh * len(rows)
for j, c in enumerate(cols):
    ax.text(x0 + cw * (j + 0.5), top + 0.42, c, ha="center", va="center", fontsize=8.5, fontweight="bold")
for i, (name, roles) in enumerate(rows):
    y = top - rh * (i + 1)
    ax.text(x0 - 0.1, y + rh / 2, name, ha="right", va="center", fontsize=8.5)
    for j, r in enumerate(roles):
        ax.add_patch(Rectangle((x0 + cw * j, y), cw, rh, fc=color[r], ec="white", lw=2))
        ax.text(x0 + cw * (j + 0.5), y + rh / 2, r, ha="center", va="center", fontsize=9)
ax.text(0.05, 0.02, "* sau khi bỏ vùng đệm. Phiên B (toàn lớp 0) luôn nằm ở phía huấn luyện. Phiên C chỉ là test ở đánh giá chính và fold LOEO giữ lại C.",
        fontsize=7.6, color="#555")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_split_design.png", dpi=150); plt.close(fig)
print("ok")
