// Uji halaman web: memuat halaman dari server, memilih jenis foto dan berkas, kirim, lalu cek tampilan hasil.
// Pakai: node tests/web/test_page.mjs http://localhost:8000 data/raw/FOTO_012.jpg [foto_benda.jpg] [foto_buram.jpg]
import { JSDOM } from "jsdom";
import fs from "node:fs";

const base = process.argv[2] || "http://localhost:8000";
const photo = process.argv[3] || "data/raw/FOTO_012.jpg";
const objPath = process.argv[4];
const blurPath = process.argv[5];
let failed = 0;
const check = (name, ok) => { console.log((ok ? "PASS " : "FAIL ") + name); if (!ok) failed++; };

async function run(fileBytes, name, type, photoType) {
  const dom = await JSDOM.fromURL(base + "/", {
    runScripts: "dangerously", resources: "usable", pretendToBeVisual: true,
    beforeParse(w) {
      w.fetch = (u, o) => fetch(new URL(u, base).href, o);   // fetch & FormData bawaan Node
      w.FormData = FormData; w.File = File;
      w.URL.createObjectURL = () => "blob:test";
    },
  });
  await new Promise((r) => dom.window.addEventListener("load", r));
  const d = dom.window.document;
  if (photoType) d.querySelector(`input[name=photo_type][value=${photoType}]`).checked = true;
  const input = d.getElementById("file");
  if (fileBytes) {
    Object.defineProperty(input, "files", { value: [new File([fileBytes], name, { type })], configurable: true });
    input.dispatchEvent(new dom.window.Event("change"));
  }
  d.getElementById("form").dispatchEvent(new dom.window.Event("submit", { cancelable: true }));
  for (let i = 0; i < 100; i++) {
    await new Promise((r) => setTimeout(r, 100));
    if (!d.getElementById("result").classList.contains("hidden") || !d.getElementById("error").classList.contains("hidden")) break;
  }
  return d;
}

let d = await run(null);
check("dua pilihan jenis foto tersedia", d.querySelectorAll("input[name=photo_type]").length === 2);
check("tanpa foto: pesan error tampil", d.getElementById("error").textContent.includes("Pilih foto"));

d = await run(fs.readFileSync(photo), "foto.jpg", "image/jpeg", "four_fingers");
check("foto valid: kartu hasil tampil", !d.getElementById("result").classList.contains("hidden"));
check("foto valid: status lulus", d.getElementById("verdict").textContent === "Foto lulus");
check("foto valid: 5 baris pemeriksaan", d.querySelectorAll("#checks li").length === 5);
check("foto valid: semua pemeriksaan Lulus", [...d.querySelectorAll("#checks li span:last-child")].every((s) => s.textContent.startsWith("Lulus")));
check("foto valid: JSON mentah terisi", d.getElementById("raw").textContent.includes("scale_px_per_mm"));

d = await run(fs.readFileSync(photo), "foto.jpg", "image/jpeg", "thumb");
check("jenis foto salah (empat jari dikirim sebagai jempol): ditolak", d.getElementById("verdict").textContent === "Foto ditolak");
check("jenis foto salah: alasan tampil", d.getElementById("reasons").textContent.length > 10);

if (objPath && fs.existsSync(objPath)) {
  d = await run(fs.readFileSync(objPath), "benda.jpg", "image/jpeg", "thumb");
  check("foto benda: ditolak", d.getElementById("verdict").textContent === "Foto ditolak");
  check("foto benda: alasan bukan tangan", d.getElementById("reasons").textContent.toLowerCase().includes("bukan foto tangan"));
}

if (blurPath && fs.existsSync(blurPath)) {
  d = await run(fs.readFileSync(blurPath), "buram.jpg", "image/jpeg", "four_fingers");
  check("foto buram: ditolak", d.getElementById("verdict").textContent === "Foto ditolak");
  check("foto buram: minta unggah ulang", d.getElementById("reasons").textContent.toLowerCase().includes("upload foto ulang"));
  const st = [...d.querySelectorAll("#checks li span:last-child")].map((x) => x.textContent);
  check("foto buram: pemeriksaan lain tidak dilanjutkan", st.filter((x) => x === "Tidak diperiksa").length === 4);
}

d = await run(Buffer.from("bukan gambar"), "a.jpg", "image/jpeg", "thumb");
check("file rusak: pesan error tampil", d.getElementById("error").textContent.length > 5);
check("file rusak: kartu hasil tersembunyi", d.getElementById("result").classList.contains("hidden"));

d = await run(Buffer.from("%PDF"), "a.pdf", "application/pdf", "thumb");
check("tipe salah: pesan format", d.getElementById("error").textContent.includes("JPEG"));

console.log(failed ? `\n${failed} GAGAL` : "\nSEMUA LULUS");
process.exit(failed ? 1 : 0);
