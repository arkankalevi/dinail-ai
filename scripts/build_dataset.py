import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from src.features import extract_features
from src.synth import make_synthetic
lab = pd.read_csv('data/labels/labels_draft.csv')
os.makedirs('data/synth', exist_ok=True)
rows = []
rng = np.random.default_rng(42)
for _, r in lab.iterrows():
    path = f'data/raw/{r.image_id}'
    img = cv2.imread(path)
    f = extract_features(img)
    rows.append(dict(image_id=r.image_id, session_id=r.session_id, split=r.split, source='real', category='layak', **f))
    for cat, im in make_synthetic(img, rng).items():
        name = f"{r.image_id[:-4]}__{cat}.jpg"
        cv2.imwrite(f'data/synth/{name}', im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        fs = extract_features(cv2.imread(f'data/synth/{name}'))
        rows.append(dict(image_id=name, session_id=r.session_id, split=r.split, source='synthetic', category=cat, **fs))
    print(r.image_id, flush=True)
pd.DataFrame(rows).to_csv('results/features.csv', index=False)
print('done', len(rows))
