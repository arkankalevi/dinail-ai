"""Fase 5: evaluasi akhir di set TEST dengan threshold yang sudah dibekukan (konfigurasi C)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from src.features import decide, photo_type_from_name

T = json.load(open('app/thresholds.json'))
d = pd.read_csv('results/features.csv')
d['y'] = (d.category != 'layak').astype(int)
d['reasons'] = d.apply(lambda r: ','.join(decide(r.to_dict(), T, photo_type_from_name(r.image_id))), axis=1)
d['p'] = (d.reasons != '').astype(int)

def summarize(df, name):
    cm = confusion_matrix(df.y, df.p, labels=[0, 1])
    out = dict(set=name, n=len(df), accuracy=round(accuracy_score(df.y, df.p), 3),
               precision=round(precision_score(df.y, df.p, zero_division=0), 3),
               recall=round(recall_score(df.y, df.p, zero_division=0), 3),
               f1=round(f1_score(df.y, df.p, zero_division=0), 3), TN=cm[0, 0], FP=cm[0, 1], FN=cm[1, 0], TP=cm[1, 1])
    print(out)
    return out

te = d[d.split == 'test']
rows = [summarize(te, 'test (semua)'), summarize(te[te.source == 'real'], 'test (foto asli saja)'),
        summarize(d[d.split == 'val'], 'val (referensi)')]
print('recall per kategori (test):', {c: round(float(g.p.mean()), 2) for c, g in te[te.y == 1].groupby('category')})
print('jumlah per kategori (test):', te.category.value_counts().to_dict())
pd.DataFrame(rows).to_csv('results/hasil_test.csv', index=False)
fails = te[te.y != te.p][['image_id', 'source', 'category', 'reasons', 'blur', 'lapvar_global', 'coin_support', 'n_nails', 'n_cut', 'sharp_axis', 'tilt']]
fails.to_csv('results/kasus_gagal_test.csv', index=False)
print('\nKASUS GAGAL (test):'); print(fails[['image_id', 'category', 'reasons', 'lapvar_global', 'coin_support']].round(2).to_string(index=False))
real = d[d.source == 'real']
print('\nSEMUA 32 foto asli yang ditolak:'); print(real[real.p == 1][['image_id', 'split', 'reasons', 'lapvar_global', 'coin_support', 'tilt']].round(2).to_string(index=False))
