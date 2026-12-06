# Dataset open source yang dipakai

Foto **tidak di-commit** (`.gitignore`). Letakkan hasil unduhan di folder yang sama bila ingin melatih ulang.

| Dataset | Sumber / lisensi | Dipakai untuk |
|---|---|---|
| nails_segmentation (ejakunskas) | Roboflow Universe, CC BY 4.0: https://universe.roboflow.com/ejakunskas-gmail-com/nails_segmentation-af3sr | detektor kuku (U-Net) dan contoh tangan untuk pengklasifikasi |
| Sign-Language-Digits-Dataset (ardamavi) | GitHub, Apache-2.0: https://github.com/ardamavi/Sign-Language-Digits-Dataset | contoh tangan untuk pengklasifikasi tangan |
| 11k Hands (Afifi, 2019) | sampel dari DS; penggunaan akademik: https://www.kaggle.com/datasets/shyambhu/hands-and-palm-images-dataset | contoh tangan untuk pengklasifikasi |
| Foto koin rupiah di meja | sampel dari DS (sumber persisnya mengikuti `daftar_dataset_publik.csv`; konfirmasi ke DS sebelum sitasi final) | contoh benda (negatif) dan contoh negatif detektor kuku |
| Gambar contoh OpenCV | https://github.com/opencv/opencv/tree/4.x/samples/data (Apache-2.0) | contoh benda (negatif) |
| Gambar contoh scikit-image | paket `scikit-image` (`skimage.data`, BSD/domain publik; foto yang berisi orang tidak dipakai) | contoh benda (negatif) |
| Bobot MobileNetV3-small pralatih ImageNet | pytorch-image-models/timm, Apache-2.0: https://github.com/huggingface/pytorch-image-models | backbone pengklasifikasi tangan |

Batasan dari DS: dipakai hanya untuk melatih/menguji bagian deteksi; **tidak** untuk mengukur akurasi ukuran. Cek ulang lisensi tiap berkas sebelum dokumen final.
