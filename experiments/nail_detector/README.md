# Detektor kuku (dipakai layanan)

Model `models/nail_unet.onnx` (0,5 MB): U-Net kecil (kanal 8-16-32-64) untuk segmentasi kuku, dijalankan lewat `cv2.dnn` di layanan (tanpa PyTorch di VPS). PyTorch hanya dipakai saat melatih.

## Cara model dibuat
1. **Pra-latih** dari dataset publik `nails_segmentation` (114 gambar, anotasi COCO polygon; Roboflow Universe, CC BY 4.0): 8000 langkah, potongan 128 px, IoU validasi pada gambar web sekitar 0,30.
   ```bash
   python train_nail_detector.py --data /path/nails_segmentation_120_dengan_anotasi --steps 8000
   ```
2. **Label semu domain tim:** model dijalankan pada foto tim di sesi **train** (jempol harus 1 kuku, empat jari harus 4 kuku). Hanya foto yang hitungannya cocok dengan kebenaran dan lolos penyaringan (11 foto) dipakai sebagai label; ditambah 60 foto benda tanpa tangan sebagai contoh negatif (file `neg_*`).
3. **Fine-tune** 3000 langkah dari bobot langkah 1:
   ```bash
   python train_nail_detector.py --data ... --extra folder_extra --init nail_unet.pt --lr 1.5e-3 --steps 3000 --use_last
   ```
Skrip pembuat label semu tidak disertakan (dikerjakan manual dengan `src/nails.py`).

## Pasca-proses di layanan (`src/nails.py`)
Threshold peluang 0,7; buang komponen terlalu kecil/besar; buang komponen yang tertutup lingkaran koin; ukuran antar-kuku harus mirip (0,5x sampai 3x median); kuku yang menyentuh tepi foto dianggap terpotong.

## Hasil dan batasan
- Hitungan kuku tepat pada 12 dari 16 foto tim sesi val+test (parameter pasca-proses dipilih di 16 foto itu, jadi optimistis) dan 11 dari 16 di train.
- 40 dari 40 foto benda nyata (tidak dipakai melatih) menghasilkan 0 kuku.
- Pada tangan utuh berlatar putih (40 foto), 39 terdeteksi dengan jumlah kuku 4 sampai 6 (sering lebih dari 5 karena potongan palsu).
- Objek berwarna jenuh (mis. kotak merah atau hijau) dapat terbaca sebagai kuku. Data latih kecil; lebih banyak foto tim berlabel akan memperbaiki hasil.
