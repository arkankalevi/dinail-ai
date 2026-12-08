"""Latih segmentasi kuku (U-Net kecil, PyTorch) dari dataset nails_segmentation (COCO polygon), ekspor ke ONNX.
Inferensi di layanan memakai OpenCV DNN (tanpa PyTorch).
Pakai:  python scripts/train_nail_detector.py --data /path/nails_segmentation_120_dengan_anotasi --steps 3000
Bisa dilanjutkan: checkpoint disimpan di dinail_ai/models/nail_unet.pt"""
import argparse, glob, json, os, random, sys, time
import cv2, numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

S = 256
torch.set_num_threads(max(1, os.cpu_count() or 1))


def load_dataset(root, extra_dir=None):
    j = json.load(open(glob.glob(f'{root}/annotations/*.json')[0]))
    by = {}
    for a in j['annotations']:
        by.setdefault(a['image_id'], []).append(a)
    items = []
    for im in sorted(j['images'], key=lambda x: x['file_name']):
        img = cv2.imread(f"{root}/images/{im['file_name']}")
        if img is None:
            continue
        h, w = img.shape[:2]
        sx, sy = w / im['width'], h / im['height']
        m = np.zeros((h, w), np.uint8)
        for a in by.get(im['id'], []):
            for poly in a['segmentation']:
                pts = (np.array(poly, np.float32).reshape(-1, 2) * [sx, sy]).astype(np.int32)
                cv2.fillPoly(m, [pts], 255)
        items.append((img, m))
    return items


def letterbox(img, mask=None, size=S):
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[:nh, :nw] = r
    if mask is None:
        return canvas, s
    mr = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    mc = np.zeros((size, size), np.uint8); mc[:nh, :nw] = mr
    return canvas, mc


def augment(img, mask, rng):
    h, w = img.shape[:2]
    if rng.random() < 0.5: img, mask = img[:, ::-1], mask[:, ::-1]
    if rng.random() < 0.5: img, mask = img[::-1], mask[::-1]
    k = rng.integers(0, 4); img, mask = np.rot90(img, k), np.rot90(mask, k)
    img, mask = np.ascontiguousarray(img), np.ascontiguousarray(mask)
    h, w = img.shape[:2]
    ang = rng.uniform(-25, 25); sc = rng.uniform(0.6, 1.5)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[:, 2] += rng.uniform(-0.12, 0.12, 2) * [w, h]
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8, 8)) % 180
    hsv[..., 1] *= rng.uniform(0.6, 1.3); hsv[..., 2] *= rng.uniform(0.7, 1.3)
    img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.25: img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 2.0))
    if rng.random() < 0.25: img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    return img, mask


def to_tensor(img):
    x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(x.transpose(2, 0, 1))


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, c=(8, 16, 32, 64)):
        super().__init__()
        self.e1, self.e2, self.e3, self.b = block(3, c[0]), block(c[0], c[1]), block(c[1], c[2]), block(c[2], c[3])
        self.pool = nn.MaxPool2d(2)
        self.u3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2); self.d3 = block(c[2] * 2, c[2])
        self.u2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2); self.d2 = block(c[1] * 2, c[1])
        self.u1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2); self.d1 = block(c[0] * 2, c[0])
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2)); b = self.b(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1)); d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)


def dice_loss(logit, y):
    p = torch.sigmoid(logit); inter = (p * y).sum((1, 2, 3)); den = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    return 1 - ((2 * inter + 1) / (den + 1)).mean()


def iou(logit, y, thr=0.5):
    p = (torch.sigmoid(logit) > thr).float(); inter = (p * y).sum(); un = p.sum() + y.sum() - inter
    return (inter / un.clamp(min=1)).item()


CROP = 128


def sample_batch(train, r, bs):
    xs, ys = [], []
    for _ in range(bs):
        im, mk = train[r.integers(len(train))]
        im, mk = augment(im, mk, r); im, mk = letterbox(im, mk)
        ys_, xs_ = np.nonzero(mk)
        if len(ys_) and r.random() < 0.7:          # 70% potongan berpusat di sekitar kuku
            i = r.integers(len(ys_)); cy, cx = ys_[i], xs_[i]
        else:
            cy, cx = r.integers(CROP // 2, S - CROP // 2, 2)
        y0 = int(np.clip(cy - CROP // 2 + r.integers(-24, 25), 0, S - CROP)); x0 = int(np.clip(cx - CROP // 2 + r.integers(-24, 25), 0, S - CROP))
        xs.append(to_tensor(im[y0:y0 + CROP, x0:x0 + CROP])); ys.append(torch.from_numpy((mk[y0:y0 + CROP, x0:x0 + CROP] > 0).astype(np.float32))[None])
    return torch.stack(xs), torch.stack(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--budget', type=float, default=1e9, help='batas detik per sesi (untuk dilanjutkan)')
    ap.add_argument('--ckpt', default='dinail_ai/models/nail_unet.pt'); ap.add_argument('--onnx', default='dinail_ai/models/nail_unet.onnx')
    ap.add_argument('--extra', default=None, help='folder berisi images/ dan masks/ tambahan (pseudo-label; file neg_* = negatif tanpa kuku)')
    ap.add_argument('--init', default=None, help='bobot awal (.pt) untuk fine-tune'); ap.add_argument('--lr', type=float, default=4e-3)
    ap.add_argument('--pos_repeat', type=int, default=6); ap.add_argument('--neg_repeat', type=int, default=2); ap.add_argument('--use_last', action='store_true')
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.ckpt), exist_ok=True)
    items = load_dataset(a.data)
    rng = np.random.default_rng(0); idx = rng.permutation(len(items))
    nval = max(8, len(items) // 8); val_idx, tr_idx = idx[:nval], idx[nval:]
    train = [items[i] for i in tr_idx]
    if a.extra:
        for p in sorted(glob.glob(f'{a.extra}/images/*.jpg')):
            m = cv2.imread(p.replace('/images/', '/masks/').replace('.jpg', '.png'), 0)
            if m is not None:
                rep = a.neg_repeat if os.path.basename(p).startswith('neg_') else a.pos_repeat
                train += [(cv2.imread(p), m)] * rep
    val = [letterbox(*items[i]) for i in val_idx]
    vx = torch.stack([to_tensor(v[0]) for v in val]); vy = torch.stack([torch.from_numpy((v[1] > 0).astype(np.float32))[None] for v in val])
    model = UNet(); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    if a.init and not os.path.exists(a.ckpt):
        w = torch.load(a.init); model.load_state_dict(w['model'] if 'model' in w else w); print('bobot awal dari', a.init, flush=True)
    step, best = 0, 0.0
    if os.path.exists(a.ckpt):
        ck = torch.load(a.ckpt)
        if 'step' in ck:
            model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); step, best = ck['step'], ck['best']; print('lanjut dari langkah', step, flush=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.1, last_epoch=step - 1 if step else -1) if not step else \
        torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.1)
    if step:
        for _ in range(step): sched.step()
    t0 = time.time(); r = np.random.default_rng(1000 + step); tl = 0.0; n = 0
    model.train()
    while step < a.steps:
        x, y = sample_batch(train, r, 8)
        lo = model(x); loss = F.binary_cross_entropy_with_logits(lo, y, pos_weight=torch.tensor(3.0)) + dice_loss(lo, y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1; tl += loss.item(); n += 1
        if step % 50 == 0 or step == a.steps:
            model.eval()
            with torch.no_grad(): vi = iou(model(vx), vy)
            model.train()
            if vi > best: best = vi; torch.save(model.state_dict(), a.ckpt.replace('.pt', '_best.pt'))
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, best=best), a.ckpt)
            print(f'langkah {step}/{a.steps} loss {tl / n:.3f} val_iou {vi:.3f} best {best:.3f} ({time.time() - t0:.0f}s)', flush=True); tl = 0.0; n = 0
            if time.time() - t0 > a.budget and step < a.steps:
                print('budget habis, lanjutkan dengan perintah yang sama'); return
    model.load_state_dict(torch.load(a.ckpt)['model'] if a.use_last else torch.load(a.ckpt.replace('.pt', '_best.pt'))); model.eval()
    torch.onnx.export(model, torch.zeros(1, 3, S, S), a.onnx, input_names=['input'], output_names=['logits'], opset_version=13, dynamo=False)
    print('ONNX disimpan:', a.onnx)


if __name__ == '__main__':
    main()
