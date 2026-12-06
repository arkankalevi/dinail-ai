"""Fase 3: bandingkan 4 konfigurasi ukuran blur dengan metrik yang sama.
Threshold dikalibrasi di TRAIN (pusat plateau akurasi), dibandingkan di VAL. TEST tidak disentuh."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import itertools, json
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from src.features import decide, DEFAULT_T, photo_type_from_name

d = pd.read_csv('results/features.csv')
d['y'] = (d.category != 'layak').astype(int)          # 1 = tidak layak
CONFIGS = {
    'A_laplacian_lokal_p90': 'blur',
    'B_tenengrad_p95': 'tenengrad',
    'C_laplacian_global': 'lapvar_global',
    'D_reblur_per_sumbu': 'sharp_axis',
}

def pred(df, T):
    return df.apply(lambda r: int(len(decide(r.to_dict(), T, photo_type_from_name(r.image_id))) > 0), axis=1)

def calibrate(tr, key):
    v = tr[key]
    blur_grid = np.unique(np.round(np.geomspace(max(v.min(), 1e-3) + 1e-3, v.quantile(0.6), 25), 2))
    rows = []
    for tb, tt, tc, ha in itertools.product(blur_grid, [8, 10, 12, 15], [0.3, 0.4, 0.5], [0.0]):
        T = dict(DEFAULT_T, blur_key=key, blur=float(tb), tilt=tt, coin=tc, hand_area=ha)
        rows.append((accuracy_score(tr.y, pred(tr, T)), T))
    best = max(a for a, _ in rows)
    plateau = [T for a, T in rows if a >= best - 0.015]
    T = dict(DEFAULT_T, blur_key=key)
    for k in ('blur', 'tilt', 'coin', 'hand_area'):
        T[k] = float(np.median([t[k] for t in plateau]))
    return T, best, len(plateau)

tr, va = d[d.split == 'train'], d[d.split == 'val']
results, store = [], {}
for name, key in CONFIGS.items():
    T, tbest, n_plat = calibrate(tr, key)
    p = pred(va, T)
    cm = confusion_matrix(va.y, p, labels=[0, 1])
    vv = va.assign(p=p)
    real = vv[vv.source == 'real']
    cats = {c: round(float(g.p.mean()), 2) for c, g in vv[vv.y == 1].groupby('category')}
    results.append(dict(konfigurasi=name, thr_blur=round(T['blur'], 1), thr_tilt=T['tilt'], thr_coin=T['coin'],
        acc_train=round(tbest, 3), acc_val=round(accuracy_score(va.y, p), 3),
        precision=round(precision_score(va.y, p, zero_division=0), 3), recall=round(recall_score(va.y, p, zero_division=0), 3),
        f1=round(f1_score(va.y, p, zero_division=0), 3), spesifisitas_foto_asli=round(1 - float(real.p.mean()), 2),
        TN=cm[0, 0], FP=cm[0, 1], FN=cm[1, 0], TP=cm[1, 1], **{f'rec_{k}': v for k, v in cats.items()}))
    store[name] = (T, vv)
res = pd.DataFrame(results)
res.to_csv('results/perbandingan_konfigurasi.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(res.T.to_string())
best = sys.argv[1] if len(sys.argv) > 1 else res.sort_values(['f1', 'acc_val'], ascending=False).iloc[0].konfigurasi
print('\nDIPAKAI:', best)
T, vv = store[best]
if len(sys.argv) > 2:   # override manual threshold blur (hasil uji pemisahan foto asli vs blur sintetis, lihat README)
    T = dict(T, blur=float(sys.argv[2]), blur_override=True)
    p = pred(va, T); vv = va.assign(p=p)
    cm = confusion_matrix(va.y, p, labels=[0, 1])
    print('OVERRIDE blur =', T['blur'], '| acc_val', round(accuracy_score(va.y, p), 3), '| precision', round(precision_score(va.y, p), 3),
          '| recall', round(recall_score(va.y, p), 3), '| f1', round(f1_score(va.y, p), 3), '| CM', cm.tolist())
json.dump(dict(T, config=best), open('results/thresholds.json', 'w'), indent=1)
vv.to_csv('results/val_predictions.csv', index=False)
