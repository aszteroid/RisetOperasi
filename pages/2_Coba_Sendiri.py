"""
Halaman 2 - Coba Sendiri: pengguna memasukkan data paket internet riil (bukan dataset)
lalu dioptimasi dengan pipeline yang sama (seleksi dominan -> simpleks -> Branch and Bound).
Jalankan lewat:  streamlit run app.py   (halaman ini muncul otomatis di menu samping)
"""
import io
import os
import sys
import tempfile
from fractions import Fraction as F

import matplotlib

matplotlib.use("Agg")
import pandas as pd
import streamlit as st

# pastikan modul di folder induk bisa diimpor ketika dijalankan dari pages/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import kendala_bbfl as kb  # noqa: E402
import validasi_paper as vp  # noqa: E402
from simplex_methode import buat_visualisasi, fmt  # noqa: E402

st.set_page_config(page_title="Coba Sendiri - Optimasi Paket Internet", layout="wide")
st.title("Coba Sendiri: Bandingkan Paket Internet dengan Data Anda")
st.caption("Masukkan paket yang ingin dibandingkan (misalnya A, B, C) dan anggaran bulanan. "
           "Model dan solver sama dengan halaman utama: simpleks + Branch and Bound, "
           "tetapi datanya dari Anda, bukan dari dataset.")

MAKS_PAKET = 60

CONTOH = pd.DataFrame({
    "Nama paket": ["Paket A", "Paket B", "Paket C"],
    "Harga (Rp/bulan)": [350_000, 500_000, 750_000],
    "Unduh (Mbps)": [50.0, 100.0, 200.0],
})

# ---------------------------------------------------------------- SIDEBAR
with st.sidebar:
    st.header("Anggaran")
    anggaran = st.number_input("Anggaran per bulan (Rp)", min_value=0, value=600_000, step=50_000)
    st.markdown(
        "**Model:** pilih *paling banyak satu* paket yang memaksimalkan kecepatan unduh "
        "dengan harga tidak melebihi anggaran.\n\n"
        "Maks Z = Σ d_j x_j\n\nSyarat: Σ p_j x_j ≤ B, Σ x_j ≤ 1, x_j biner")
    if st.button("Kembalikan ke contoh A/B/C"):
        st.session_state.pop("editor_paket", None)
        st.session_state["reset_contoh"] = st.session_state.get("reset_contoh", 0) + 1
        st.rerun()

# ---------------------------------------------------------------- INPUT
st.subheader("1. Data paket")
st.write("Tambah baris dengan klik baris kosong di bawah tabel. Hapus baris dengan memilihnya lalu tekan Delete.")
df_in = st.data_editor(
    CONTOH,
    key=f"editor_paket_{st.session_state.get('reset_contoh', 0)}",
    num_rows="dynamic",
    hide_index=True,
    column_config={
        "Nama paket": st.column_config.TextColumn("Nama paket", max_chars=40),
        "Harga (Rp/bulan)": st.column_config.NumberColumn("Harga (Rp/bulan)", min_value=1, step=1000, format="%d"),
        "Unduh (Mbps)": st.column_config.NumberColumn("Unduh (Mbps)", min_value=0.0, step=1.0, format="%g"),
    },
)


def bangun_tawaran(df):
    """Validasi tabel input -> (daftar penawaran format pipeline, daftar pesan kesalahan)."""
    galat, tawaran, nama_terpakai = [], [], set()
    for i, r in enumerate(df.itertuples(index=False), start=1):
        nama, harga, mbps = r[0], r[1], r[2]
        kosong_nama = nama is None or (isinstance(nama, float) and pd.isna(nama)) or str(nama).strip() == ""
        if kosong_nama and pd.isna(harga) and pd.isna(mbps):
            continue  # baris kosong diabaikan
        if pd.isna(harga) or pd.isna(mbps):
            galat.append(f"Baris {i}: harga dan kecepatan harus diisi.")
            continue
        if harga <= 0 or mbps <= 0:
            galat.append(f"Baris {i}: harga dan kecepatan harus lebih dari 0.")
            continue
        nama = f"Paket {i}" if kosong_nama else str(nama).strip()
        if nama.lower() in nama_terpakai:
            galat.append(f"Baris {i}: nama '{nama}' dipakai dua kali, gunakan nama yang berbeda.")
            continue
        nama_terpakai.add(nama.lower())
        tawaran.append({"var": f"x{len(tawaran) + 1}", "isp": nama, "usd": None, "idr": int(round(harga)),
                        "mbps": F(str(float(mbps))), "up": None, "tech": None, "kontrak": None,
                        "etf": None, "cap": None})
    if len(tawaran) < 2 and not galat:
        galat.append("Isi minimal 2 paket yang valid untuk dibandingkan.")
    if len(tawaran) > MAKS_PAKET:
        galat.append(f"Maksimal {MAKS_PAKET} paket.")
    return tawaran, galat


tawaran, galat = bangun_tawaran(df_in)
for g in galat:
    st.error(g)
if galat:
    st.stop()

# anggaran uji untuk sensitivitas: sekitar anggaran pengguna + batas harga paket
harga_semua = [t["idr"] for t in tawaran]
uji = {int(anggaran * f) for f in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)} | {min(harga_semua), max(harga_semua)}
uji = sorted(b for b in uji if b > 0)

h = kb.jalankan(tawaran, {}, int(anggaran), anggaran_uji=uji)

# ---------------------------------------------------------------- HASIL
st.subheader("2. Hasil")
if h["pesan"]:
    st.warning(h["pesan"] + f" Harga paket termurah: Rp {min(harga_semua):,}.")
else:
    t = h["terpilih"]
    st.success(f"Paket terbaik untuk anggaran Rp {int(anggaran):,}: **{t['isp']}**")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Harga / bulan", f"Rp {t['idr']:,}")
    m2.metric("Unduh", f"{fmt(t['mbps'])} Mbps")
    m3.metric("Sisa anggaran", f"Rp {int(anggaran) - t['idr']:,}")
    m4.metric("Rp per Mbps", f"{t['idr'] / float(t['mbps']):,.0f}")
    if h["gap"] > 0:
        st.info(f"Relaksasi LP memberi solusi pecahan (Z = {fmt(h['Z'], 2)} Mbps) karena paket tidak bisa dibeli "
                f"sebagian. Branch and Bound memberi keputusan nyata Z = {fmt(h['Zb'])} Mbps "
                f"(selisih {fmt(h['gap'], 2)} Mbps).")
    else:
        st.info("Solusi relaksasi LP sudah bulat, jadi tidak perlu percabangan lanjutan.")

# tabel perbandingan semua paket
dominator = {}
for a in h["lolos"]:
    for b in h["lolos"]:
        if a is not b and b["idr"] <= a["idr"] and b["mbps"] >= a["mbps"] and (b["idr"] < a["idr"] or b["mbps"] > a["mbps"]):
            dominator.setdefault(a["var"], b["isp"])
terpilih_var = h.get("terpilih", {}).get("var")
baris = []
for t in sorted(h["semua"], key=lambda q: q["idr"]):
    if t["var"] == terpilih_var:
        ket = "Terpilih"
    elif t["var"] in dominator:
        ket = f"Didominasi {dominator[t['var']]} (lebih murah/sama dan lebih cepat)"
    elif t["idr"] > int(anggaran):
        ket = "Melebihi anggaran"
    else:
        ket = "Terjangkau, tetapi kalah cepat dari yang terpilih"
    baris.append({"Paket": t["isp"], "Harga (Rp/bulan)": t["idr"], "Unduh (Mbps)": float(t["mbps"]),
                  "Mbps per Rp100rb": round(float(t["mbps"]) / t["idr"] * 100_000, 2),
                  "Terjangkau": t["idr"] <= int(anggaran), "Keterangan": ket})
tabel = pd.DataFrame(baris)
st.dataframe(tabel, hide_index=True)
st.download_button("Unduh tabel (CSV)", tabel.to_csv(index=False).encode("utf-8"),
                   file_name="perbandingan_paket.csv", mime="text/csv")

# ---------------------------------------------------------------- DETAIL PROSES
st.subheader("3. Detail proses")
tab_model, tab_simpleks, tab_bb, tab_sens, tab_grafik = st.tabs(
    ["Formulasi model", "Simpleks (node akar)", "Branch and Bound", "Sensitivitas anggaran", "Grafik"])

with tab_model:
    st.code(vp.formulasi(h["paket"], h["B"], len(h["semua"]) - len(h["paket"])), language=None)
    st.write("Tabel input model")
    st.dataframe(pd.DataFrame(vp.tabel_input(h["paket"], h["B"])), hide_index=True)
    c1, c2 = st.columns(2)
    c1.write("Solution list relaksasi LP")
    c1.dataframe(pd.DataFrame(vp.solution_list(h["paket"], h["B"])), hide_index=True)
    if h["pilih"]:
        c2.write("Solution list keputusan akhir")
        c2.dataframe(pd.DataFrame(vp.solution_list_biner(h["paket"], h["B"], h["pilih"])), hide_index=True)

with tab_simpleks:
    st.code(h["log_simpleks"], language=None)

with tab_bb:
    st.code(h["log_bb"], language=None)

with tab_sens:
    st.write("Paket optimal untuk beberapa nilai anggaran di sekitar anggaran Anda.")
    nama_var = {t["var"]: t["isp"] for t in h["semua"]}
    st.dataframe(pd.DataFrame([{
        "Anggaran (Rp)": s["anggaran_idr"],
        "Paket optimal": nama_var.get(s["var"], "-") if s["var"] else "Tidak ada yang terjangkau",
        "Unduh (Mbps)": float(s["mbps"]) if s["var"] else None} for s in h["sens"]]), hide_index=True)

with tab_grafik:
    try:
        with tempfile.TemporaryDirectory() as d:
            gp = os.path.join(d, "grafik.png")
            buat_visualisasi(h["lolos"], h["dom"], h["sens"], int(anggaran), h["pilih"], gp)
            st.image(gp)
    except Exception as e:  # grafik hanya pelengkap
        st.info(f"Grafik tidak dapat dibuat: {e}")
