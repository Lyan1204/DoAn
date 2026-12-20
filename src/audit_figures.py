import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
plt.rcParams['font.family'] = 'DejaVu Sans'
import os
P = os.environ.get('DATA_PATH', 'data/raw/Occupancy_Estimation.csv')
df = pd.read_csv(P)
df['ts'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%Y/%m/%d %H:%M:%S')
y = 'Room_Occupancy_Count'
dt = df['ts'].diff().dt.total_seconds()
df['sess'] = (dt > 3600).fillna(False).cumsum().map({0:'A',1:'B',2:'C'})
cols = {0:'#9aa0a6',1:'#4c9be8',2:'#f2a33a',3:'#d9534f'}

# ---- Hình 1: nhãn theo thời gian, tách 3 phiên đo ----
fig, axes = plt.subplots(3,1, figsize=(11,7.5), gridspec_kw={'height_ratios':[5305,2779,2045]})
titles = {'A':'Phiên A (22–24/12/2017)','B':'Phiên B (25–26/12/2017) — toàn nhãn 0','C':'Phiên C (10–11/01/2018)'}
for ax,(s,g) in zip(axes, df.groupby('sess')):
    for k in [0,1,2,3]:
        m = g[y]==k
        ax.scatter(g.loc[m,'ts'], g.loc[m,y], s=3, c=cols[k], label=f'lớp {k}')
    ax.set_title(titles[s], fontsize=10, loc='left'); ax.set_yticks([0,1,2,3]); ax.set_ylabel('số người')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m %H:%M'))
    ax.grid(alpha=.3)
axes[0].axvline(pd.Timestamp('2017-12-23 03:44'), ls='--', c='k', lw=1)
axes[0].text(pd.Timestamp('2017-12-23 04:20'), 2.6, 'điểm cắt đề xuất\nE1 | E2', fontsize=8)
axes[0].legend(ncol=4, loc='upper right', markerscale=4, fontsize=8)
fig.suptitle('Nhãn số người theo thời gian, tách theo 3 phiên đo (cách nhau khoảng 1 ngày và 15 ngày)', fontsize=10)
fig.tight_layout(rect=[0,0,1,.96]); fig.savefig('results/figures/fig1_label_timeline_sessions.png', dpi=150); plt.close(fig)

# ---- Hình 2: ACF theo thời gian (phút) ----
SEC=30.5
def acf(x, maxlag):
    x = np.asarray(x,float); x=x-x.mean(); d=(x**2).sum()
    return np.array([(x[:len(x)-k]*x[k:]).sum()/d for k in range(maxlag+1)])
maxlag=480
fig, ax = plt.subplots(figsize=(8.5,4.8))
sel = [(y,'nhãn (số người)','k'),('S5_CO2','S5_CO2','#d9534f'),('S1_Light','S1_Light','#f2a33a'),('S1_Temp','S1_Temp','#4c9be8'),('S1_Sound','S1_Sound','#6aa84f')]
a_sess = df[df.sess=='A']
x = np.arange(maxlag+1)*SEC/60
for col,lab,c in sel:
    ax.plot(x, acf(a_sess[col], maxlag), label=lab, color=c)
ax.axhline(0.5, ls=':', c='gray'); ax.axhline(0.2, ls=':', c='gray')
ax.axvline(120, ls='--', c='k', lw=1); ax.text(122, .85, 'gap đề xuất ≥ 2 giờ', fontsize=8)
ax.set_xlabel('độ trễ (phút)'); ax.set_ylabel('ACF'); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_title('Tự tương quan (ACF) trong phiên A — nhãn giảm dưới 0,2 sau ≈ 2 giờ', fontsize=10)
fig.tight_layout(); fig.savefig('results/figures/fig2_acf_session_A.png', dpi=150); plt.close(fig)
print('ok')
