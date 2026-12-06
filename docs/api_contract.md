# Kontrak API Layanan AI Validasi Foto, v2.1

Mengikuti kontrak dari Hima dan FS (`POST /v1/analyze`, multipart/form-data). Dua tambahan opsional dari tim AI: field `photo_type` dan beberapa field respons tambahan (`quality.codes`, `quality.checks`, `coin.source`, `photo_type`, `api_version`). Klien yang hanya memakai field kontrak asli tidak terpengaruh.
Sumber kebenaran mesin: `docs/openapi.json` (juga di `/docs`) dan `docs/response.schema.json`.

## Ringkasan
| | |
|---|---|
| Base URL | `http://<host>:8000` (atau domain VPS, lihat `deploy/DEPLOY.md`) |
| Autentikasi | Header `X-API-Key` bila server menyetel `API_KEY` (opsional) |
| Waktu respons | target < 10 detik per foto (terukur di bawah 1 detik di mesin pengembang) |
| Konkurensi | satu foto diproses per waktu (antrean) |

## `POST /v1/analyze` (multipart/form-data)
| Field | Wajib | Isi |
|---|---|---|
| `image` | ya | JPEG/PNG/WebP, maks 12 MB |
| `coin` | tidak | `50` \| `100` \| `200` \| `500` \| `1000` (jenis koin yang dipakai) |
| `nail_width_px` | tidak | lebar kuku dalam piksel dari alat ukur di UI/admin (piksel gambar asli) |
| `coin_diameter_px` | tidak | jalur admin: diameter koin diukur manual kalau deteksi gagal |
| `photo_type` | tidak (tambahan) | `thumb` (jempol) atau `four_fingers` (empat jari); alias `jempol`, `empat_jari`. Bila tidak dikirim, jenis ditebak dari jumlah kuku (1 = jempol, 4 atau lebih = empat jari) dan muncul peringatan |

```bash
curl -X POST http://HOST:8000/v1/analyze -H "X-API-Key: KUNCI" \
  -F "image=@foto.jpg;type=image/jpeg" -F "photo_type=four_fingers" -F "coin=500" -F "nail_width_px=80"
```

### Respons 200
Field: `ok`, `quality{pass, reasons, metrik}`, `coin{found, center_px, radius_px, diameter_px, score, type, diameter_mm, alternatives}`, `scale_px_per_mm`, `nail{width_px, width_mm, suggestion}`, `warnings[]`, `elapsed_ms`.

```json
{
  "ok": true,
  "quality": {
    "pass": true,
    "reasons": [],
    "codes": [],
    "metrik": {"ketajaman": 0.71, "peluang_tangan": 1.0, "kemiringan_derajat": 0.9, "kuku_terdeteksi": 4, "kuku_terpotong": 0, "skor_koin": 1.0, "jenis_foto": "four_fingers"},
    "checks": {"blur": {"pass": true, "score": 0.71}, "tilt": {"pass": true, "angle_deg": 0.9}, "coin": {"pass": true},
               "hand": {"pass": true, "prob": 1.0}, "nails": {"pass": true, "detected": 4, "cut": 0}}
  },
  "coin": {"found": true, "center_px": [812.4, 633.0], "radius_px": 58.2, "diameter_px": 116.4, "score": 1.0,
           "type": "500", "diameter_mm": 27.0, "alternatives": [{"type": "500", "diameter_mm": 27.2, "note": "seri TE2016"}], "source": "auto"},
  "scale_px_per_mm": 4.311,
  "nail": {"width_px": 80.0, "width_mm": 18.56, "suggestion": {"size": null, "note": "Tabel konversi pemilik belum diisi; tidak ditebak."}},
  "warnings": ["Jenis koin ambigu (selisih diameter kurang dari 1 mm dengan jenis lain); hasil ukur harus dicek admin.", "Hasil ukur selalu perlu dicek admin."],
  "elapsed_ms": 640,
  "api_version": "2.0",
  "photo_type": "four_fingers"
}
```

### Aturan
- `quality.pass = false`: tampilkan `quality.reasons` apa adanya ke customer (setiap item berisi alasan dan saran perbaikan dalam bahasa Indonesia).
- `nail.suggestion.size` selalu `null` sampai tabel konversi pemilik terisi; **jangan menebak**.
- Koordinat `coin.center_px`, `radius_px`, `diameter_px` memakai **piksel gambar asli** (bukan gambar yang dikecilkan), sama dengan satuan `nail_width_px`.
- `scale_px_per_mm = coin.diameter_px / coin.diameter_mm`; tersedia hanya bila jenis koin (`coin`) dikirim dan diameter koin diketahui. Diameter resmi: Rp50 20,00; Rp100 23,00; Rp200 25,00; Rp500 27,00 (TE2003; TE2016 27,20); Rp1000 24,10 mm.
- `coin.alternatives`: jenis koin lain dengan selisih diameter < 1 mm (perlu cek admin), ditambah seri TE2016 untuk Rp500.
- `nail.width_mm = nail_width_px / scale_px_per_mm` (null bila skala tidak ada). Hasil ukur selalu dicek admin.
- `coin_diameter_px` (jalur admin) menggantikan hasil deteksi (`coin.source: "manual"`) dan melonggarkan syarat koin terdeteksi otomatis.

### Urutan pemeriksaan dan pemeriksaan yang dilewati
Pemeriksaan berhenti di tahap pertama yang gagal:
1. **Ketajaman.** Foto buram langsung ditolak dan pemeriksaan **tidak dilanjutkan**. `quality.codes = ["BLURRY"]`, `reasons` memuat pesan unggah ulang, dan item `tilt`, `coin`, `hand`, `nails` pada `quality.checks` berisi `{"pass": null, "skipped": true}`.
2. **Foto tangan** (pengklasifikasi tangan vs benda). Bukan foto tangan: `["NOT_A_HAND"]`, `checks.hand.pass = false`, sisanya dilewati.
3. Baru setelah itu: kemiringan, koin, dan kuku (jumlah kuku selalu dilaporkan di `checks.nails.detected`, termasuk bila jenis foto tidak cocok).

Pesan untuk foto buram: "Foto buram, sehingga pemeriksaan tidak dilanjutkan. Silakan upload foto ulang. Foto berikutnya tidak boleh miring, blur, atau buram; kuku harus terlihat dan tidak terpotong; dan harus ada koin patokan."

### Aturan kelayakan foto (`quality.pass`)
Foto lulus hanya bila semuanya terpenuhi:
1. Tajam (skor ketajaman >= 0,35) dan tidak miring (<= 15 derajat).
2. Foto tangan (peluang tangan >= 0,7).
3. Koin patokan terlihat di dalam foto (tanpa koin: ditolak).
4. Kuku terdeteksi dan **tidak ada kuku yang terpotong tepi foto**.
5. `thumb`: tepat satu kuku (jempol) terlihat; `four_fingers`: minimal empat jari dengan kuku terlihat jelas. Foto empat jari yang dikirim sebagai `thumb` ditolak (`THUMB_TOO_MANY`) dan tetap melaporkan jumlah kuku yang terdeteksi (4), bukan 1.

| Kode (`quality.codes`) | Arti |
|---|---|
| `BLURRY` | foto buram; pemeriksaan tidak dilanjutkan, customer diminta upload ulang |
| `TILTED` | foto miring |
| `NO_REFERENCE` | koin patokan tidak terlihat |
| `NOT_A_HAND` | bukan foto tangan (benda lain); pemeriksaan tidak dilanjutkan |
| `NAILS_NOT_VISIBLE` | tangan terdeteksi, tetapi kuku tidak terlihat |
| `NAIL_CUT_OFF` | ada kuku terpotong tepi foto |
| `THUMB_NOT_VISIBLE` | jempol atau kuku jempol tidak terlihat jelas |
| `THUMB_TOO_MANY` | foto jempol memperlihatkan lebih dari satu jari (tampak seperti foto empat jari) |
| `FOUR_FINGERS_INCOMPLETE` | kurang dari empat jari/kuku terlihat |

### Error
| HTTP | Kondisi | Isi |
|---|---|---|
| 401 | `X-API-Key` salah (bila server memakai API key) | `{"detail": "..."}` |
| 413 | gambar melebihi 12 MB | `{"detail": "..."}` |
| 422 | field wajib kosong, nilai tidak valid, format bukan JPEG/PNG/WebP, atau gambar rusak/kosong | format validasi FastAPI: `{"detail": [{"loc": [...], "msg": "...", "type": "..."}]}` |
| 500 | kegagalan tak terduga | `{"detail": "..."}` |

## Saran penanganan di back-end (Express)
- Layanan error, timeout, atau 5xx: set status konsultasi **"menunggu cek manual"** dan lanjutkan (rencana cadangan Project Plan).
- Kirim `photo_type` sesuai slot unggahan customer (jempol atau empat jari).

## Riwayat versi
- **v2.1:** pemeriksaan berhenti dini (buram, lalu bukan tangan) dengan `checks.*.skipped`; deteksi tangan memakai pengklasifikasi yang dilatih dari dataset open source (`checks.hand.prob`, `metrik.peluang_tangan`); pesan jumlah kuku terdeteksi pada penolakan jenis foto.
- v2.0: mengikuti kontrak Hima dan FS (`POST /v1/analyze`, field `image`, `coin`, `nail_width_px`, `coin_diameter_px`; respons `ok`, `quality`, `coin`, `scale_px_per_mm`, `nail`, `warnings`, `elapsed_ms`); dua jenis foto (`photo_type`); `/validate-photo` dihapus.
- v1.x: kontrak awal tim AI (`/validate-photo`), dicabut.
