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
print('n_features =', len(feats), feats)
groups = {
 'Temp':['S1_Temp','S2_Temp','S3_Temp','S4_Temp'],
 'Light':['S1_Light','S2_Light','S3_Light','S4_Light'],
 'Sound':['S1_Sound','S2_Sound','S3_Sound','S4_Sound'],
 'CO2':['S5_CO2','S5_CO2_Slope'],
 'PIR':['S6_PIR','S7_PIR']}
assert sorted(sum(groups.values(),[]))==sorted(feats)
print('\n== describe ==')
print(df[feats].describe().T[['min','25%','50%','75%','max','mean','std']].round(3))
print('\nnunique:', df[feats].nunique().to_dict())
print('\nPIR rate (fraction 1) overall / by label:')
print(df.groupby(y)[['S6_PIR','S7_PIR']].mean().round(3))
print('light==0 fraction:', {c: round((df[c]==0).mean(),3) for c in groups['Light']})
print('\n== Median of features for label 0, by session (domain shift check) ==')
print(df[df[y]==0].groupby('sess')[['S1_Temp','S3_Temp','S1_Light','S2_Light','S1_Sound','S5_CO2','S5_CO2_Slope','S6_PIR','S7_PIR']].median().round(3))
print('\nMedian of features for label 0 vs 1/2/3 within A:')
print(df[df.sess=='A'].groupby(y)[['S1_Temp','S3_Temp','S1_Light','S2_Light','S1_Sound','S5_CO2','S6_PIR','S7_PIR']].median().round(3))
print('\nMedian by label within C:')
print(df[df.sess=='C'].groupby(y)[['S1_Temp','S3_Temp','S1_Light','S2_Light','S1_Sound','S5_CO2','S6_PIR','S7_PIR']].median().round(3))
print('\n== Spearman with label ==')
sp = df[feats+[y]].corr(method='spearman')[y].drop(y).sort_values(key=abs, ascending=False)
print(sp.round(3))
print('\n== Spearman between features: pairs with |rho|>=0.9 ==')
c = df[feats].corr(method='spearman')
pairs = [(a,b,round(c.loc[a,b],3)) for i,a in enumerate(feats) for b in feats[i+1:] if abs(c.loc[a,b])>=0.9]
for p in pairs: print(p)
# CO2 slope: look-back vs look-forward
print('\n== S5_CO2_Slope: look-back vs look-forward windows (corr, within-session) ==')
res = []
for sess, g in df.groupby('sess'):
    t = (g['ts']-g['ts'].iloc[0]).dt.total_seconds().values
    co2 = g['S5_CO2'].values.astype(float)
    sl = g['S5_CO2_Slope'].values
    for w in [2,3,5,10,20,40]:
        back = np.full(len(g), np.nan); fwd = np.full(len(g), np.nan); cen = np.full(len(g), np.nan)
        for i in range(len(g)):
            if i-w+1>=0:
                tt=t[i-w+1:i+1]; cc=co2[i-w+1:i+1]
                back[i]=np.polyfit(tt,cc,1)[0] if np.ptp(tt)>0 else np.nan
            if i+w<=len(g):
                tt=t[i:i+w]; cc=co2[i:i+w]
                fwd[i]=np.polyfit(tt,cc,1)[0] if np.ptp(tt)>0 else np.nan
        def corr(a):
            m = ~np.isnan(a)
            return np.corrcoef(a[m], sl[m])[0,1] if m.sum()>10 else np.nan
        res.append((sess,w,corr(back),corr(fwd)))
r = pd.DataFrame(res, columns=['sess','window_samples','corr_lookback','corr_lookforward'])
print(r.round(3).to_string(index=False))
