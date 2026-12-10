"""
Kendala nyata untuk model pemilihan paket internet (kolom bbfl_* pada dataset mentah).

Model (satu rumah tangga memilih paling banyak satu paket):
    Maksimumkan  Z = sum(d_j * x_j)
    Kendala      sum(p_j * x_j) <= B                  (anggaran)
                 sum(x_j)       <= 1                  (satu paket)
                 sum(a_kj * x_j) <= 0   untuk tiap kendala nyata k
                 x_j >= 0, x_j biner pada keputusan akhir

    a_kj = 1 jika paket j MELANGGAR syarat k, 0 jika memenuhi. Karena x_j >= 0 dan a_kj >= 0,
    kendala ini memaksa x_j = 0 untuk paket yang melanggar (baik pada relaksasi LP maupun pada
    solusi biner). Jadi kendala dipasang dengan membuang kolom x_j tersebut (variable fixing)
    sebelum penyaringan dominan, simpleks, dan Branch and Bound.

Kendala yang tersedia (semua opsional):
    1. Upload minimal            : up_j >= U_min               (kolom bbfl_up*)
    2. Tanpa kontrak             : contract_j = tidak ada      (kolom bbfl_contract*)
    3. Tanpa biaya penghentian   : etf_j = tidak ada           (kolom bbfl_etf*)
    4. Data cap                  : cap_j >= C_min, atau hanya unlimited (kolom bbfl_data_cap*)
    5. Teknologi                 : tech_j termasuk himpunan yang diizinkan (kolom bbfl_technology*)
"""
import io
import math
import re
from contextlib import redirect_stdout
from fractions import Fraction as F

import pandas as pd

from simplex_methode import ANGGARAN_UJI, branch_and_bound, fmt, harga_ribu, relaksasi_lp, saring_dominan

JUMLAH_TIER = 9
INF = float("inf")


# ---------------------------------------------------------------- PARSER NILAI
def _teks(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return str(v).strip().lower()


def angka(v):
    s = _teks(v).replace(",", "").replace("$", "")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group()) if m else None


def parse_kecepatan(v):
    """Kecepatan dalam Mbps (mengenali satuan Gbps dan Kbps)."""
    x = angka(v)
    if x is None:
        return None
    s = _teks(v)
    if "gbps" in s or "gb/s" in s:
        return x * 1000
    if "kbps" in s:
        return x / 1000
    return x


_TIDAK = {"no", "none", "n", "false", "no contract", "no etf", "month-to-month", "month to month", "monthly", "-"}
_YA = {"yes", "y", "true"}


def parse_ada(v):
    """True = ada (kontrak/ETF), False = tidak ada, None = kosong/tidak diketahui."""
    s = _teks(v)
    if s in ("", "nan", "n/a", "na"):
        return None
    if s in _TIDAK:
        return False
    if s in _YA:
        return True
    x = angka(s)
    if x is not None:
        return x > 0
    return True


_UNLIMITED = {"unlimited", "no", "none", "no cap", "no data cap", "n", "false"}


def parse_cap_gb(v):
    """Data cap dalam GB; float('inf') = tanpa batas; None = kosong/tidak diketahui."""
    s = _teks(v)
    if s in ("", "nan", "n/a", "na"):
        return None
    if s in _UNLIMITED or "unlimited" in s:
        return INF
    x = angka(s)
    if x is None:
        return None
    if "tb" in s:
        return x * 1000
    if "mb" in s and "gb" not in s:
        return x / 1000
    return x


# ---------------------------------------------------------------- DATA
def _kolom_dibutuhkan():
    nama = {"city", "isp"}
    for k in range(1, JUMLAH_TIER + 1):
        for f in ("price", "post_intro_price", "down", "up", "technology", "contract", "etf", "data_cap"):
            nama.add(f"bbfl_{f}{k}")
    return nama


def baca_mentah(sumber):
    """Baca dataset mentah (path atau file-like). Semua nilai dibaca sebagai teks."""
    perlu = _kolom_dibutuhkan()
    df = pd.read_csv(sumber, usecols=lambda c: c in perlu, dtype=str)
    if "bbfl_price1" not in df.columns or "isp" not in df.columns:
        raise ValueError("Kolom bbfl_price1 / isp tidak ditemukan. Pastikan ini dataset mentah dengan kolom bbfl_*.")
    return df


def daftar_kota(df):
    return sorted(df["city"].dropna().unique()) if "city" in df.columns else []


def nilai_unik(df, field, n=30):
    """Nilai mentah unik suatu field bbfl (untuk memeriksa format data)."""
    awalan = f"bbfl_{field}"
    kolom = [c for c in df.columns if c.startswith(awalan) and c[len(awalan):].isdigit()]
    if not kolom:
        return pd.Series(dtype=int)
    return df[kolom].stack(future_stack=True).fillna("(kosong)").value_counts().head(n)


def _tier(df, k):
    def g(f):
        nama = f"bbfl_{f}{k}"
        return df[nama] if nama in df.columns else pd.Series([None] * len(df), index=df.index, dtype=object)
    return pd.DataFrame({
        "isp": df["isp"], "harga_awal": g("price"), "harga_post": g("post_intro_price"),
        "down": g("down"), "up": g("up"), "tech": g("technology"),
        "kontrak": g("contract"), "etf": g("etf"), "cap": g("data_cap"),
    })


def ekstrak_penawaran(df, kota=None, kurs=16000, harga_mode="reguler"):
    """Ubah format lebar (tier 1..9) menjadi daftar penawaran unik.
    harga_mode: 'reguler' = bbfl_post_intro_price (cadangan: bbfl_price); 'awal' = bbfl_price."""
    if kota and "city" in df.columns:
        df = df[df["city"] == kota]
    panjang = pd.concat([_tier(df, k) for k in range(1, JUMLAH_TIER + 1)], ignore_index=True)
    awal = panjang["harga_awal"].map(angka)
    post = panjang["harga_post"].map(angka)
    harga = awal if harga_mode == "awal" else post.where(post.notna(), awal)
    out = pd.DataFrame({
        "isp": panjang["isp"].fillna("-").str.strip(),
        "usd": harga,
        "mbps": panjang["down"].map(parse_kecepatan),
        "up": panjang["up"].map(parse_kecepatan),
        "tech": panjang["tech"].map(lambda v: str(v).strip() if _teks(v) else None),
        "kontrak": panjang["kontrak"].map(parse_ada),
        "etf": panjang["etf"].map(parse_ada),
        "cap": panjang["cap"].map(parse_cap_gb),
    })
    out = out[out["usd"].notna() & (out["usd"] > 0) & out["mbps"].notna() & (out["mbps"] > 0)]
    out = out.drop_duplicates().sort_values(["isp", "usd", "mbps"]).reset_index(drop=True)

    tawaran = []
    for i, r in enumerate(out.itertuples(index=False), start=1):
        usd = F(str(round(float(r.usd), 2)))
        tawaran.append({
            "var": f"x{i}", "isp": r.isp, "usd": usd, "idr": int(round(float(usd) * kurs)),
            "mbps": F(str(float(r.mbps))), "up": None if r.up is None or pd.isna(r.up) else F(str(float(r.up))),
            "tech": r.tech if isinstance(r.tech, str) and r.tech else None,
            "kontrak": r.kontrak if isinstance(r.kontrak, bool) else None,
            "etf": r.etf if isinstance(r.etf, bool) else None,
            "cap": None if r.cap is None or (isinstance(r.cap, float) and math.isnan(r.cap)) else r.cap,
        })
    return tawaran


# ---------------------------------------------------------------- KENDALA
def alasan_gugur(t, s):
    """Mengembalikan alasan jika paket t melanggar syarat s (a_kj = 1), atau None jika lolos."""
    kosong_lolos = s.get("kosong_lolos", True)
    min_up = s.get("min_up") or 0
    if min_up > 0 and (t["up"] is None or float(t["up"]) < min_up):
        return f"upload < {min_up:g} Mbps" if t["up"] is not None else "upload tidak diketahui"
    if s.get("tanpa_kontrak") and (t["kontrak"] is True or (t["kontrak"] is None and not kosong_lolos)):
        return "ada kontrak"
    if s.get("tanpa_etf") and (t["etf"] is True or (t["etf"] is None and not kosong_lolos)):
        return "ada biaya penghentian (ETF)"
    if s.get("hanya_unlimited") or (s.get("min_cap_gb") or 0) > 0:
        cap = t["cap"]
        if cap is None:
            if not kosong_lolos:
                return "data cap tidak diketahui"
        elif s.get("hanya_unlimited") and cap != INF:
            return f"data cap {cap:g} GB (bukan unlimited)"
        elif cap < (s.get("min_cap_gb") or 0):
            return f"data cap {cap:g} GB < {s['min_cap_gb']:g} GB"
    izin = {x.lower() for x in (s.get("teknologi") or [])}
    if izin and (t["tech"] is None or t["tech"].lower() not in izin):
        return f"teknologi {t['tech'] or 'tidak diketahui'} tidak diizinkan"
    return None


# ---------------------------------------------------------------- PIPELINE
def jalankan(tawaran, syarat, anggaran_idr, anggaran_uji=None):
    """Seleksi kendala -> filter dominan -> simpleks (node akar) -> Branch and Bound
    -> sensitivitas anggaran -> validasi. Memakai fungsi simpleks_methode.py apa adanya."""
    B = F(anggaran_idr, 1000)
    semua = [dict(t) for t in tawaran]
    for t in semua:
        t["alasan"] = alasan_gugur(t, syarat)
    lolos = [t for t in semua if t["alasan"] is None]
    dom = saring_dominan(lolos) if lolos else []
    for t, d in zip(lolos, dom):
        t["status"] = "Dominan" if d else "Non-dominan (kandidat)"
    for t in semua:
        if t["alasan"] is not None:
            t["status"] = f"Gugur: {t['alasan']}"
    paket = sorted(
        [{"var": t["var"], "isp": t["isp"], "p": harga_ribu(t), "mbps": t["mbps"], "idr": t["idr"],
          "up": t["up"], "tech": t["tech"]} for t, d in zip(lolos, dom) if not d],
        key=lambda q: q["p"])

    hasil = {"B": B, "anggaran_idr": anggaran_idr, "semua": semua, "lolos": lolos, "dom": dom,
             "paket": paket, "pilih": None, "pesan": None}
    if not paket:
        hasil["pesan"] = "Tidak ada paket yang memenuhi semua kendala. Longgarkan syaratnya."
        return hasil

    buf = io.StringIO()
    with redirect_stdout(buf):
        x, Z, shadow, riwayat, kepala = relaksasi_lp(paket, B, cetak=True, judul="RELAKSASI LP (NODE AKAR)")
    hasil.update(log_simpleks=buf.getvalue(), x=x, Z=Z, shadow=shadow)

    buf = io.StringIO()
    with redirect_stdout(buf):
        pilih, Zb, node = branch_and_bound(paket, B, cetak=True)
    hasil.update(log_bb=buf.getvalue(), pilih=pilih, Zb=Zb, jumlah_node=node)
    if pilih is None:
        hasil["pesan"] = "Tidak ada paket yang terjangkau dengan anggaran tersebut."
    else:
        hasil["terpilih"] = next(p for p in paket if p["var"] == pilih)
        hasil["gap"] = Z - Zb

    # sensitivitas anggaran
    daftar = sorted(set(list(anggaran_uji or ANGGARAN_UJI) + [anggaran_idr]))
    sens = []
    for b_idr in daftar:
        bb = F(b_idr, 1000)
        if bb < min(p["p"] for p in paket):
            sens.append({"anggaran_idr": b_idr, "var": None, "mbps": F(0), "zr": None})
            continue
        _, zr, _, _, _ = relaksasi_lp(paket, bb)
        pv, zb, _ = branch_and_bound(paket, bb)
        sens.append({"anggaran_idr": b_idr, "var": pv, "mbps": zb, "zr": zr})
    hasil["sens"] = sens
    hasil["validasi"] = validasi(paket, B, Z, pilih, Zb)
    return hasil


def validasi(paket, B, Z, pilih, Zb):
    baris = []
    terjangkau = [p for p in paket if p["p"] <= B]
    if not terjangkau:
        return ["Tidak ada paket terjangkau; validasi dilewati."]
    enum = max(terjangkau, key=lambda p: p["mbps"])
    baris.append(f"Enumerasi (terjangkau & tercepat): {enum['var']}, {fmt(enum['mbps'])} Mbps")
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, linprog, milp
        c = [-float(p["mbps"]) for p in paket]
        A = [[float(p["p"]) for p in paket], [1.0] * len(paket)]
        b = [float(B), 1.0]
        r = linprog(c, A_ub=A, b_ub=b, bounds=[(0, None)] * len(paket), method="highs")
        baris.append(f"SciPy linprog: Z = {-r.fun:.4f} | simpleks sama: {'YA' if abs(-r.fun - float(Z)) < 1e-6 else 'TIDAK'}")
        mi = milp(c, constraints=LinearConstraint(np.array(A), -np.inf, np.array(b)),
                  integrality=np.ones(len(paket)), bounds=Bounds(0, 1))
        baris.append(f"SciPy milp: Z = {-mi.fun:.4f} | Branch and Bound sama: "
                     f"{'YA' if abs(-mi.fun - float(Zb)) < 1e-6 and abs(float(enum['mbps']) - float(Zb)) < 1e-6 else 'TIDAK'}")
    except ImportError:
        baris.append("scipy tidak terpasang; validasi hanya dengan enumerasi.")
    return baris
