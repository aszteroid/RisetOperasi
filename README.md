# Optimasi Pemilihan Paket Internet Berdasarkan Harga dan Kecepatan Unduh Menggunakan Metode Simplex dan Branch and Bound

## Menjalankan
    pip install -r requirements.txt
    streamlit run app.py                                          # aplikasi web
    python simplex_methode.py cleaned_offers.csv 1000000 hasil.png  # versi konsol
    python validasi_paper.py                                      # hanya replikasi paper acuan

## Dataset
`cleaned_offers.csv`: 28 penawaran paket internet di Richmond (x1..x28), harga reguler dalam USD dan
Rupiah (kurs Rp 18.380/USD, 8 Des 2026) serta kecepatan unduh (Mbps). Dipakai oleh aplikasi dan versi konsol.

## Struktur file
- `simplex_methode.py` : simpleks tabel (pecahan eksak), Branch and Bound, sensitivitas, versi konsol
- `kendala_bbfl.py`    : pipeline penyaringan dominan -> simpleks -> B&B -> sensitivitas -> validasi solver
- `validasi_paper.py`  : penyajian model dan validasi mengikuti paper acuan
- `app.py`             : aplikasi Streamlit

## Kaitan dengan paper acuan
**Budianti dkk. (2020), J. Ris. & Ap. Mat. 4(2):108-114**
- Model disajikan 4 langkah seperti Section 4.2: variabel, fungsi tujuan, batasan, hasil.
- Tabel input (Gambar 1) dan Solution list Basic/NONBasic (Gambar 2) dibuat dari tabel simpleks.
- Validasi 1: model paper diselesaikan ulang dengan solver program ini; hasil X1=96, X2=96, X3=48,
  Z=3.840.000 sama dengan paper. Catatan: angka itu hanya tercapai dengan kendala "=" (input QM),
  bukan ">=" seperti tertulis di teks paper (hasilnya Z=4.800.000).

**Genda (2021), IEICE Commun. Express 10(6):331-336**
- Validasi 2: evaluasi kinerja seperti Section 3: metode usulan (Branch and Bound) dibandingkan dengan
  benchmark optimal (enumerasi + SciPy milp) dan baseline cepat (greedy rasio Mbps/harga, padanan KSP)
  pada 1.000 skenario anggaran acak. Ukuran: % solusi optimal, gap terhadap optimal, waktu per keputusan,
  dan rasio ketidakoptimalan kumulatif P(k) (Persamaan 1 paper).

## Halaman "Coba Sendiri"
`pages/2_Coba_Sendiri.py` (muncul otomatis di menu samping saat `streamlit run app.py`): pengguna memasukkan
paket riil (nama, harga, kecepatan) dan anggaran, lalu diproses dengan pipeline yang sama
(seleksi dominan -> simpleks -> Branch and Bound -> sensitivitas). Halaman utama (`app.py`) tetap untuk analisis dataset.
