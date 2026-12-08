# Pengklasifikasi foto tangan vs benda (dipakai layanan)

Memenuhi revisi: *deteksi "tangan terdeteksi" dilatih dengan dataset open source gratis*. Foto benda (bukan tangan/jari/kuku) ditolak dan kategori "tangan terdeteksi" tidak boleh lulus.

## Model
`dinail_ai/models/hand_cls.onnx` (6 MB), dijalankan lewat OpenCV DNN (`dinail_ai/handcls.py`, tanpa PyTorch di VPS).
- **Backbone:** MobileNetV3-small pralatih ImageNet (pytorch-image-models/timm, Apache-2.0), dibekukan.
- **Kepala:** regresi logistik (scikit-learn) di atas fitur 1024-d, dilatih dengan data di bawah, lalu digabung ke ONNX; keluarannya peluang "foto tangan".
- Masukan: seluruh gambar diubah ke 224x224 (tanpa crop agar tangan di tepi tidak terpotong). Threshold di layanan: 0,7.

## Data (semuanya open source/gratis)
| Peran | Dataset | Jumlah dipakai |
|---|---|---|
| Tangan | Sign-Language-Digits-Dataset (ardamavi, Apache-2.0) | 500 |
| Tangan | 11k Hands (Afifi 2019), sampel dari DS | 150 |
| Tangan/kuku | nails_segmentation (ejakunskas, Roboflow Universe, CC BY 4.0), sampel dari DS | 120 |
| Tangan | foto tim dinail.co (sesi train) | 16 |
| Benda | foto koin di meja tanpa tangan (data tambahan DS) | 100 |
| Benda | gambar contoh OpenCV (`samples/data`) | 24 |
| Benda | gambar contoh scikit-image (tanpa foto yang berisi orang) | 21 |
| Benda | foto tim dengan tangan dihapus (sesi train) | 16 |

Setiap dataset dibagi 70% latih dan 30% uji tertahan (foto tim dibagi menurut sesi). Data tidak di-commit.

## Hasil uji tertahan: 306 dari 308 benar (99,4%)
| Set | n uji | Benar |
|---|---|---|
| Sign digits (tangan) | 150 | 150 |
| 11k Hands (tangan) | 45 | 45 |
| nails web (tangan/kuku) | 36 | 34 |
| Foto tim sesi val+test (tangan) | 16 | 16 |
| Foto koin di meja (benda) | 30 | 30 |
| Contoh OpenCV (benda) | 8 | 8 |
| Contoh scikit-image (benda) | 7 | 7 |
| Foto tim tanpa tangan (benda) | 16 | 16 |

Rincian: `hasil_latih.json`. Pada 11 gambar benda lain dari repo yang berbeda (anjing, kuil, bunga, dll., tidak dipakai melatih) peluang tangan maksimum 0,41, jauh di bawah threshold 0,7; peluang terendah pada foto tangan asli 0,81.

## Melatih ulang
```bash
pip install torch timm scikit-learn opencv-python-headless
# bobot: https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/mobilenetv3_small_100_lamb-266a294c.pth
python train_hand_classifier.py --arch mobilenetv3_small_100 --weights mnv3s.pth --out ../../dinail_ai/models/hand_cls.onnx \
   --signs DIR --hands DIR --nails DIR --coins DIR --cvsamples DIR --sksamples DIR --team ../../data/raw \
   --labels ../../data/labels/labels_draft.csv --synth ../../data/synth
```

## Batasan
- Negatif berjumlah kecil (sekitar 230 gambar) dan kurang beragam; benda dengan tampilan sangat berbeda dari data latih belum teruji. Menambah foto benda sehari-hari beragam akan memperkuat model.
- Foto close-up satu kuku dari web kadang dinilai bukan tangan (2 dari 36).
