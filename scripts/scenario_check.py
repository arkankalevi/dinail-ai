"""Uji skenario keluhan pada foto tim yang lulus: blur, miring, koin dihapus, kuku terpotong, jenis foto salah, kuku disamarkan.
Opsional: folder foto benda (tanpa tangan) sebagai argumen 1 -> semuanya harus ditolak."""
import os, sys, glob, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
import cv2, numpy as np
from fastapi.testclient import TestClient
from app.main import app
from src.features import photo_type_from_name
from src.preprocessing import preprocess
from src.checks import find_reference_coin
from src.synth import remove_coin
import src.nails as N

c = TestClient(app)


def post(img, t):
    ok, buf = cv2.imencode('.jpg', img)
    return c.post('/v1/analyze', files={'image': ('x.jpg', buf.tobytes(), 'image/jpeg')}, data=dict(photo_type=t)).json()


base = []
for f in sorted(glob.glob('data/raw/*.jpg')):
    t = photo_type_from_name(f)
    if post(cv2.imread(f), t)['quality']['pass']:
        base.append((f, t))
print(f'foto tim yang lulus (dasar skenario): {len(base)} dari 32')
S = {}
add = lambda k, j: S.setdefault(k, []).append(j['quality']['codes'])
for f, t in base:
    img = cv2.imread(f); bgr, gray = preprocess(img)
    add('blur gaussian 1.5', post(cv2.GaussianBlur(bgr, (0, 0), 1.5), t)); add('blur gaussian 2.5', post(cv2.GaussianBlur(bgr, (0, 0), 2.5), t))
    k = np.zeros((15, 15), np.float32); k[7, :] = 1 / 15; add('blur gerak 15 px', post(cv2.filter2D(bgr, -1, k), t))
    for ang in (25, 35, 45):
        M = cv2.getRotationMatrix2D((bgr.shape[1] / 2, bgr.shape[0] / 2), ang, 1.0)
        add(f'miring {ang} derajat', post(cv2.warpAffine(bgr, M, (bgr.shape[1], bgr.shape[0]), borderMode=cv2.BORDER_REFLECT), t))
    coin = find_reference_coin(gray)
    if coin is not None:
        add('koin dihapus', post(remove_coin(bgr, coin), t))
    nd = N.detect_nails(bgr, gray)
    if nd['nails']:
        add('dipotong di kuku teratas', post(bgr[int(min(n['center'][1] for n in nd['nails'])):], t))
    add('jenis foto salah', post(img, 'four_fingers' if t == 'thumb' else 'thumb'))
    if len(nd['nails']) >= 2:
        x, y, w, h = nd['nails'][0]['bbox']; m = np.zeros(bgr.shape[:2], np.uint8); cv2.rectangle(m, (x - 10, y - 10), (x + w + 10, y + h + 10), 255, -1)
        add('satu kuku disamarkan', post(cv2.inpaint(bgr, m, 9, cv2.INPAINT_TELEA), t))
    m = np.zeros(bgr.shape[:2], np.uint8)
    for n in nd['nails']:
        x, y, w, h = n['bbox']; cv2.rectangle(m, (x - 10, y - 10), (x + w + 10, y + h + 10), 255, -1)
    add('semua kuku disamarkan', post(cv2.inpaint(bgr, m, 9, cv2.INPAINT_TELEA), t))
for k, v in S.items():
    print(f"{k:28s} ditolak {sum(1 for c_ in v if c_)}/{len(v)}")
if len(sys.argv) > 1:
    objs = sorted(glob.glob(sys.argv[1] + '/*.jpg'))[:int(sys.argv[2]) if len(sys.argv) > 2 else 40]
    rej = 0; cc = {}
    for f in objs:
        j = post(cv2.imread(f), 'thumb'); rej += (not j['quality']['pass'])
        for cd in j['quality']['codes']:
            cc[cd] = cc.get(cd, 0) + 1
    print(f'{len(objs)} foto benda: ditolak {rej}/{len(objs)}', cc)
