"""
Aplikasi Streamlit - Optimasi Pemilihan Paket Internet (Simpleks + Branch and Bound)
Jalankan:  streamlit run app.py   (atau: python app.py)
"""
import io
import os
import tempfile

import sys

# Jika dijalankan dengan "python app.py", jalankan ulang lewat Streamlit secara otomatis
if __name__ == "__main__":
    from streamlit import runtime
    if not runtime.exists():
        import subprocess
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", __file__, *sys.argv[1:]]))

import matplotlib

matplotlib.use("Agg")
import pandas as pd
from fractions import Fraction as F
import streamlit as st

import kendala_bbfl as kb
import validasi_paper as vp
from simplex_methode import buat_visualisasi, fmt

st.set_page_config(page_title="Optimasi Paket Internet", layout="wide")
st.title("Optimasi Pemilihan Paket Internet Berdasarkan Harga dan Kecepatan Unduh "
         "Menggunakan Metode Simplex dan Branch and Bound")
st.caption("Riset Operasi | Acuan: Budianti dkk. (2020), J. Ris. & Ap. Mat. 4(2); Genda (2021), IEICE Commun. Express 10(6)")


@st.cache_data(show_spinner="Menjalankan evaluasi kinerja...")
def evaluasi_cache(_paket, _lolos, kunci, N):
    return vp.evaluasi_kinerja(_paket, _lolos, N=N)


@st.cache_data(show_spinner="Membaca dataset...")
def muat(sumber):
    """Baca cleaned_offers.csv: decision_variable, isp, regular_price_usd/idr_month, download_mbps."""
    df = pd.read_csv(io.BytesIO(sumber) if isinstance(sumber, bytes) else sumber)
    perlu = {"decision_variable", "isp", "regular_price_idr_month", "download_mbps"}
    if not perlu.issubset(df.columns):
        raise ValueError(f"Kolom wajib tidak lengkap: {', '.join(sorted(perlu - set(df.columns)))}")
    return df


# ---------------------------------------------------------------- SIDEBAR: DATA
with st.sidebar:
    st.header("1. Data")
    up = st.file_uploader("Dataset (format cleaned_offers.csv)", type="csv")
    path = st.text_input("...atau path file CSV", value="cleaned_offers.csv")
    sumber = up.getvalue() if up else (path if os.path.exists(path) else None)

if sumber is None:
    st.info("Letakkan cleaned_offers.csv di folder yang sama, atau upload lewat sidebar.")
    st.stop()

try:
    df = muat(sumber)
except Exception as e:
    st.error(f"Gagal membaca dataset: {e}")
    st.stop()

tawaran = [{"var": r.decision_variable, "isp": r.isp,
            "usd": F(str(r.regular_price_usd_month)) if "regular_price_usd_month" in df.columns else None,
            "idr": int(r.regular_price_idr_month), "mbps": F(str(r.download_mbps)),
            "up": None, "tech": None, "kontrak": None, "etf": None, "cap": None}
           for r in df.itertuples(index=False)]
kota = ", ".join(df["city"].dropna().unique()) if "city" in df.columns else "-"
kurs = int(df["usd_idr_rate"].iloc[0]) if "usd_idr_rate" in df.columns else None
with st.sidebar:
    st.write(f"{len(tawaran)} penawaran | kota: {kota}")
    if kurs:
        tgl = df["exchange_rate_date"].iloc[0] if "exchange_rate_date" in df.columns else ""
        st.write(f"Kurs dataset: Rp {kurs:,} per USD {f'({tgl})' if tgl else ''}")
    st.header("2. Anggaran")
    anggaran = st.number_input("Anggaran per bulan (Rp)", min_value=0, value=1_000_000, step=50_000)

syarat = {}
h = kb.jalankan(tawaran, syarat, int(anggaran))

# ---------------------------------------------------------------- TAB
tab_hasil, tab_model, tab_seleksi, tab_simpleks, tab_bb, tab_sens, tab_valid, tab_paper = st.tabs(
    ["Hasil", "Formulasi model", "Seleksi paket", "Simpleks (node akar)", "Branch and Bound", "Sensitivitas",
     "Validasi solver", "Validasi paper acuan"])

with tab_model:
    if h["paket"]:
        st.caption("Penyajian mengikuti langkah penyelesaian Section 4.2 Budianti dkk. (2020).")
        st.code(vp.formulasi(h["paket"], h["B"], len(h["semua"]) - len(h["paket"])), language=None)
        st.subheader("Tabel input model (seperti Gambar 1 paper acuan)")
        st.dataframe(pd.DataFrame(vp.tabel_input(h["paket"], h["B"])), hide_index=True)
        st.subheader("4. Hasil penyelesaian")
        k1, k2 = st.columns(2)
        k1.write("Solution list relaksasi LP (seperti Gambar 2 paper acuan)")
        k1.dataframe(pd.DataFrame(vp.solution_list(h["paket"], h["B"])), hide_index=True)
        if h["pilih"]:
            k2.write("Solution list keputusan akhir (setelah Branch and Bound)")
            k2.dataframe(pd.DataFrame(vp.solution_list_biner(h["paket"], h["B"], h["pilih"])), hide_index=True)
    else:
        st.info(h["pesan"])

with tab_hasil:
    n_total, n_lolos, n_kandidat = len(h["semua"]), len(h["lolos"]), len(h["paket"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Total penawaran", n_total)
    c2.metric("Paket dominan", n_lolos - n_kandidat)
    c3.metric("Kandidat non-dominan", n_kandidat)

    if h["pesan"]:
        st.warning(h["pesan"])
    else:
        t = h["terpilih"]
        st.success(f"Paket optimal: **{t['var']}** ({t['isp']})")
        m1, m2, m3 = st.columns(3)
        m1.metric("Harga / bulan", f"Rp {t['idr']:,}")
        m2.metric("Unduh", f"{fmt(t['mbps'])} Mbps")
        m3.metric("Sisa anggaran", f"Rp {int(anggaran) - t['idr']:,}")
        st.write(f"Z relaksasi LP = **{fmt(h['Z'], 2)}** Mbps | Z biner = **{fmt(h['Zb'])}** Mbps | "
                 f"integrality gap = **{fmt(h['gap'], 2)}** Mbps | node B&B = **{h['jumlah_node']}**")
        st.write(f"Shadow price anggaran = {fmt(h['shadow'][0])} Mbps per ribu Rupiah.")
        with tempfile.TemporaryDirectory() as d:
            gp = os.path.join(d, "grafik.png")
            buat_visualisasi(h["lolos"], h["dom"], h["sens"], int(anggaran), h["pilih"], gp)
            st.image(gp)

with tab_seleksi:
    st.write("Paket dominan (lebih mahal tetapi tidak lebih cepat) ditetapkan x_j = 0; sisanya menjadi kandidat.")
    tabel = pd.DataFrame([{
        "Var": t["var"], "ISP": t["isp"], "Harga (Rp/bulan)": t["idr"], "Unduh (Mbps)": float(t["mbps"]),
        "Status": t["status"]} for t in h["semua"]])
    st.dataframe(tabel, hide_index=True)

with tab_simpleks:
    if "log_simpleks" in h:
        st.code(h["log_simpleks"], language=None)
        st.write("Solusi relaksasi:", ", ".join(f"{p['var']} = {fmt(v)}" for p, v in zip(h["paket"], h["x"]) if v > 0) or "-")
    else:
        st.info(h["pesan"])

with tab_bb:
    if "log_bb" in h:
        st.code(h["log_bb"], language=None)
    else:
        st.info(h["pesan"])

with tab_sens:
    if "sens" in h:
        st.dataframe(pd.DataFrame([{
            "Anggaran (Rp)": s["anggaran_idr"],
            "Z relaksasi": None if s["zr"] is None else round(float(s["zr"]), 2),
            "Paket biner": s["var"], "Unduh (Mbps)": float(s["mbps"]) if s["var"] else None}
            for s in h["sens"]]), hide_index=True)
    else:
        st.info(h["pesan"])

with tab_valid:
    if "validasi" in h:
        for b in h["validasi"]:
            st.write("- " + b)
    else:
        st.info(h["pesan"])

with tab_paper:
    st.subheader("Validasi 1: replikasi model Budianti dkk. (2020)")
    st.write("Model paper acuan diselesaikan ulang dengan solver simpleks program ini. "
             "Jika hasilnya sama dengan yang dilaporkan paper, solver dinyatakan valid.")
    st.code(vp.laporan_replikasi(), language=None)

    st.subheader("Validasi 2: evaluasi kinerja (mengikuti Section 3 Genda, 2021)")
    st.write("Branch and Bound dibandingkan dengan benchmark optimal (enumerasi + SciPy milp) dan baseline "
             "cepat (greedy rasio Mbps/harga) pada N skenario anggaran acak. Ukurannya selisih terhadap "
             "solusi optimal dan waktu komputasi per keputusan.")
    if h["paket"]:
        N = st.select_slider("Jumlah skenario N", [100, 250, 500, 1000], value=500)
        lolos = [{"var": t["var"], "p": F(t["idr"], 1000), "mbps": t["mbps"]} for t in h["lolos"]]
        kunci = (tuple((p["var"], p["p"], p["mbps"]) for p in lolos),)
        ev = evaluasi_cache(h["paket"], lolos, kunci, N)
        st.dataframe(pd.DataFrame([{
            "Metode": r["metode"], "Solusi optimal (%)": round(r["cocok_pct"], 1),
            "Gap rata-rata (%)": round(r["gap_rata"], 3), "Gap maks (%)": round(r["gap_maks"], 2),
            "Waktu rata-rata (ms)": round(r["ms_rata"], 3), "Waktu maks (ms)": round(r["ms_maks"], 2)}
            for r in ev["ringkas"]]), hide_index=True)
        st.code(vp.laporan_kinerja(ev).split("\n\n")[-1], language=None)
        with tempfile.TemporaryDirectory() as d:
            gp = os.path.join(d, "evaluasi.png")
            vp.grafik_kinerja(ev, gp)
            st.image(gp)
    else:
        st.info(h["pesan"])