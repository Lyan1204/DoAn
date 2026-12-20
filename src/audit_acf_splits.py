import pandas as pd, numpy as np
pd.set_option('display.width',220); pd.set_option('display.max_columns',50)
import os
P = os.environ.get('DATA_PATH', 'data/raw/Occupancy_Estimation.csv')
df = pd.read_csv(P)
df['ts'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%Y/%m/%d %H:%M:%S')
y = 'Room_Occupancy_Count'
dt = df['ts'].diff().dt.total_seconds()
df['sess'] = (dt > 3600).fillna(False).cumsum().map({0:'A',1:'B',2:'C'})
feats = [c for c in df.columns if c not in ['Date','Time','ts','sess',y]]
SEC = 30.5  # giây/mẫu (trung vị khoảng cách 30–31 s)

# ---- ACF theo phiên (A và C; B có nhãn hằng nên chỉ dùng cho đặc trưng) ----
def acf(x, maxlag):
    x = np.asarray(x, float); x = x - x.mean()
    d = (x**2).sum()
    if d == 0: return np.full(maxlag+1, np.nan)
    return np.array([ (x[:len(x)-k]*x[k:]).sum()/d for k in range(maxlag+1)])
maxlag = 480
rows = []
for name in feats+[y]:
    vals = {}
    for s in ['A','C']:
        a = acf(df.loc[df.sess==s, name], maxlag)
        def first_below(th):
            idx = np.where(a < th)[0]
            return int(idx[0]) if len(idx) else None
        vals[s] = (first_below(0.5), first_below(0.2))
    rows.append((name, vals['A'][0], vals['A'][1], vals['C'][0], vals['C'][1]))
t = pd.DataFrame(rows, columns=['var','A_lag<0.5','A_lag<0.2','C_lag<0.5','C_lag<0.2'])
for c in ['A_lag<0.5','A_lag<0.2','C_lag<0.5','C_lag<0.2']:
    t[c.replace('lag','min')] = (t[c]*SEC/60).round(1)
print('== Lag (mẫu) khi ACF đầu tiên < 0.5 / < 0.2 (None = không giảm tới ngưỡng trong 480 mẫu ≈ 4 h) ==')
print(t.to_string(index=False))
t.to_csv('results/tables/acf_decorrelation.csv', index=False)

# ---- Rò rỉ theo chia ngẫu nhiên: tỉ lệ mẫu test có hàng xóm liền kề (±1) trong train ----
rng = np.random.default_rng(42)
n = len(df); frac=[]
for _ in range(200):
    test = rng.random(n) < 0.2
    idx = np.where(test)[0]
    nb = ((idx>0)&(~test[np.clip(idx-1,0,n-1)])) | ((idx<n-1)&(~test[np.clip(idx+1,0,n-1)]))
    frac.append(nb.mean())
print('\nChia ngẫu nhiên 80/20: tỉ lệ mẫu test có >=1 hàng xóm liền kề (±30 s) nằm trong train: %.3f' % np.mean(frac))
print('P(y_t = y_{t-1}) =', round((df[y]==df[y].shift(1))[1:].mean(),5))

# ---- Đối chiếu các phương án chia tập theo thời gian ----
def counts(mask): 
    c = df.loc[mask, y].value_counts().reindex([0,1,2,3], fill_value=0)
    return list(c.values)+[int(mask.sum())]
rows=[]
N=len(df)
def add(name, mask): rows.append([name]+counts(mask))
# (1) 60/20/20 theo hàng
i1, i2 = int(0.6*N), int(0.8*N)
r = np.arange(N)
add('P1 chia 60/20/20 theo hàng — train', r<i1)
add('P1 — val', (r>=i1)&(r<i2))
add('P1 — test', r>=i2)
# (2) theo ngày lịch: 2 ngày cuối làm val/test
days = df['ts'].dt.date.astype(str)
add('P2 theo ngày lịch — test = 2018-01-11', days=='2018-01-11')
add('P2 — val = 2018-01-10', days=='2018-01-10')
# (3) theo phiên
add('P3 phiên — train/val = A+B', df.sess.isin(['A','B']))
add('P3 — test = C', df.sess=='C')
# episode E1/E2 trong A: cắt tại điểm giữa khoảng trống dài (19:39 12-22 → 11:48 12-23)
cut = pd.Timestamp('2017-12-22 19:39:40') + (pd.Timestamp('2017-12-23 11:48:45')-pd.Timestamp('2017-12-22 19:39:40'))/2
print('\nĐiểm cắt giữa hai đợt có người E1/E2:', cut)
E1 = (df.sess=='A') & (df.ts<cut)
E2 = (df.sess=='A') & (df.ts>=cut)
add('P3 — E1 (A trước điểm cắt)', E1)
add('P3 — E2 (A sau điểm cắt)', E2)
add('P3 — B (phòng trống 24 h)', df.sess=='B')
out = pd.DataFrame(rows, columns=['Phương án / tập','lớp 0','lớp 1','lớp 2','lớp 3','tổng'])
print('\n== Phân bố lớp theo từng phương án chia ==')
print(out.to_string(index=False))
out.to_csv('results/tables/split_options_class_counts.csv', index=False)
# số hàng trống dài trong A giữa E1 và E2, và sau E2
print('\nE1 rows:', int(E1.sum()), ' E2 rows (gồm cả phần phòng trống 12-24):', int(E2.sum()))
