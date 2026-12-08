"""Latih pengklasifikasi 'foto tangan' vs 'foto benda' dengan dataset open source gratis.

Fitur : MobileNetV3 pralatih ImageNet (timm, Apache-2.0) dibekukan -> vektor 1280-d.
Kepala: regresi logistik (scikit-learn) dilatih di atas fitur itu, lalu dimasukkan ke ONNX bersama backbone
        supaya layanan cukup memakai OpenCV DNN (tanpa PyTorch/timm di VPS).

Data positif (tangan)  : Sign-Language-Digits (Apache-2.0), 11k Hands (sampel DS), nails_segmentation (CC BY 4.0), foto tim sesi train.
Data negatif (benda)   : foto koin di meja (data tambahan DS), contoh OpenCV (samples/data), contoh scikit-image, foto tim dengan tangan dihapus.
Evaluasi tertahan      : porsi tiap dataset yang tidak dipakai melatih + foto tim sesi val/test.

Pakai (di environment yang punya torch, timm, scikit-learn, opencv):
  python train_hand_classifier.py --arch mobilenetv3_small_100 --weights mnv3s.pth --out ../../dinail_ai/models/hand_cls.onnx \
     --signs DIR --hands DIR --nails DIR --coins DIR --cvsamples DIR --sksamples DIR --team DIR --labels labels_draft.csv --synth DIR
"""
import argparse, glob, json, os, random
import cv2, numpy as np, torch, timm
from sklearn.linear_model import LogisticRegression

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
SIZE = 224


def prep(bgr):
    """Resize seluruh gambar ke 224x224 (tanpa crop agar tangan di tepi tidak terpotong), normalisasi ImageNet, CHW."""
    rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)


def load_model(arch, weights):
    m = timm.create_model(arch, pretrained=False, num_classes=0)
    sd = torch.load(weights, map_location="cpu")
    sd = {k: v for k, v in sd.items() if not k.startswith("classifier")}
    print("muat bobot:", m.load_state_dict(sd, strict=False))
    return m.eval()


@torch.no_grad()
def feats(model, paths, flip=False):
    out = []
    for i in range(0, len(paths), 32):
        batch = []
        for p in paths[i:i + 32]:
            im = cv2.imread(p)
            if im is None:
                continue
            if flip:
                im = im[:, ::-1]
            batch.append(prep(np.ascontiguousarray(im)))
        out.append(model(torch.from_numpy(np.stack(batch))).numpy())
    return np.concatenate(out)


def listing(d, n=None, seed=0, exts=(".jpg", ".jpeg", ".png", ".JPG")):
    fs = sorted(p for p in glob.glob(os.path.join(d, "**", "*"), recursive=True) if p.endswith(exts))
    random.Random(seed).shuffle(fs)
    return fs[:n] if n else fs


def split(fs, frac=0.7):
    k = int(len(fs) * frac)
    return fs[:k], fs[k:]


def main():
    a = argparse.ArgumentParser()
    for k in ("signs", "hands", "nails", "coins", "cvsamples", "sksamples", "team", "labels", "synth", "weights", "out"):
        a.add_argument("--" + k, required=True)
    a.add_argument("--arch", default="mobilenetv3_small_100")
    a.add_argument("--C", type=float, default=1.0)
    a.add_argument("--thr", type=float, default=0.5)
    a = a.parse_args()
    model = load_model(a.arch, a.weights)
    import csv
    lab = {r["image_id"]: r["split"] for r in csv.DictReader(open(a.labels))}
    # ---- susun data (path, label, kelompok, apakah_train)
    sets = []
    def add(name, paths, y, train_frac=0.7):
        tr, ev = split(paths, train_frac)
        sets.append((name, y, tr, ev))
    add("sign digits (tangan)", listing(a.signs, 500), 1)
    add("11k Hands (tangan)", listing(a.hands), 1)
    add("nails web (tangan/kuku)", listing(a.nails), 1)
    add("koin di meja (benda)", listing(a.coins), 0)
    add("contoh OpenCV (benda)", listing(a.cvsamples), 0)
    add("contoh scikit-image (benda)", [p for p in listing(a.sksamples) if os.path.basename(p)[:-4] not in ("astronaut", "camera")], 0)
    team = sorted(glob.glob(os.path.join(a.team, "*.jpg")))
    sets.append(("foto tim (tangan)", 1, [p for p in team if lab.get(os.path.basename(p)) == "train"], [p for p in team if lab.get(os.path.basename(p)) != "train"]))
    synth = sorted(glob.glob(os.path.join(a.synth, "*__not_hand.jpg")))
    sets.append(("foto tim tanpa tangan (benda)", 0, [p for p in synth if lab.get(os.path.basename(p).split("__")[0] + ".jpg") == "train"],
                 [p for p in synth if lab.get(os.path.basename(p).split("__")[0] + ".jpg") != "train"]))
    Xtr, ytr, ev = [], [], []
    for name, y, tr, e in sets:
        if tr:
            f = feats(model, tr); f2 = feats(model, tr, flip=True)        # augmentasi cermin
            Xtr += [f, f2]; ytr += [np.full(len(f) * 2, y)]
        ev.append((name, y, feats(model, e) if e else np.zeros((0, 1280)), len(tr), len(e)))
    X = np.concatenate(Xtr); y = np.concatenate(ytr)
    clf = LogisticRegression(C=a.C, max_iter=2000, class_weight="balanced").fit(X, y)
    print(f"latih: {len(y)} sampel (tangan {int(y.sum())}, benda {int((1 - y).sum())})")
    tot, ok = 0, 0
    rows = []
    for name, yy, f, ntr, ne in ev:
        if ne == 0:
            continue
        p = clf.predict_proba(f)[:, 1]; hit = int(((p >= a.thr) == bool(yy)).sum()); tot += ne; ok += hit
        rows.append(dict(set=name, n_latih=ntr, n_uji=ne, benar=hit, akurasi=round(hit / ne, 3)))
        print(f"  uji tertahan {name:34s} n={ne:4d} benar={hit:4d} ({hit / ne:.1%})")
    print(f"TOTAL uji tertahan: {ok}/{tot} = {ok / tot:.1%}")
    json.dump(dict(arch=a.arch, thr=a.thr, C=a.C, evaluasi=rows, total_uji=tot, total_benar=ok), open(os.path.splitext(a.out)[0] + "_hasil.json", "w"), indent=1, ensure_ascii=False)
    # ---- ekspor ONNX: backbone + kepala logistik, keluaran = peluang tangan
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.b = model
            self.h = torch.nn.Linear(X.shape[1], 1)
            self.h.weight.data = torch.tensor(clf.coef_, dtype=torch.float32); self.h.bias.data = torch.tensor(clf.intercept_, dtype=torch.float32)
        def forward(self, x):
            return torch.sigmoid(self.h(self.b(x)))
    net = Net().eval()
    torch.onnx.export(net, torch.zeros(1, 3, SIZE, SIZE), a.out, input_names=["input"], output_names=["hand_prob"], opset_version=13, dynamo=False)
    print("ONNX disimpan:", a.out, round(os.path.getsize(a.out) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
