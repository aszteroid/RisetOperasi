"""
OPTIMASI PEMILIHAN PAKET INTERNET BERDASARKAN HARGA DAN KECEPATAN UNDUH
MENGGUNAKAN METODE SIMPLEX DAN BRANCH AND BOUND
Riset Operasi - Informatika FATISDA UNS

Data  : cleaned_offers.csv (28 penawaran paket internet di Richmond, kolom
        decision_variable x1..x28, regular_price_idr_month, download_mbps).

Model (satu rumah tangga memilih paling banyak satu paket):
    Maksimumkan  Z = sum(d_j * x_j)             d_j = kecepatan unduh paket j (Mbps)
    Kendala      sum(p_j * x_j) <= B            p_j = harga paket j (ribu Rupiah/bulan), B = anggaran
                 sum(x_j)       <= 1            satu paket saja
                 x_j >= 0, x_j biner pada keputusan akhir (0 atau 1)

Penyelesaian:
    1. Penyaringan paket dominan (harga lebih mahal dan kecepatan tidak lebih tinggi).
    2. Relaksasi LP diselesaikan dengan metode simpleks tabel (pecahan eksak, Fraction).
    3. Jika solusi pecahan, dilakukan Branch and Bound sampai solusi biner.
    4. Validasi dengan SciPy (linprog untuk relaksasi, milp untuk biner) dan enumerasi.
    5. Validasi paper acuan (validasi_paper.py): replikasi model Budianti dkk. (2020) dan
       evaluasi kinerja ala Genda (2021) pada 1.000 skenario anggaran acak.

Cara menjalankan (CSV di folder yang sama, atau berikan path dan anggaran dalam Rupiah):
    python simplex_methode.py
    python simplex_methode.py cleaned_offers.csv 1000000
    python simplex_methode.py cleaned_offers.csv 1000000 hasil.png
"""
import csv
import os
import sys
from fractions import Fraction as F

CSV_DEFAULT = "cleaned_offers.csv"
GRAFIK_DEFAULT = "visualisasi_paket_internet.png"
ANGGARAN_DEFAULT = 1_000_000                      # B : anggaran bulanan (asumsi), Rupiah
ANGGARAN_UJI = [400_000, 500_000, 700_000, 900_000, 1_000_000, 1_100_000, 1_200_000, 2_000_000, 2_600_000]


def fmt(x, nd=None):
    """Tampilkan Fraction sebagai bilangan bulat atau desimal ringkas (7 angka penting)."""
    x = F(x)
    if x.denominator == 1:
        return str(x.numerator)
    s = f"{float(x):.{nd}f}" if nd is not None else f"{float(x):.7g}"
    if nd is not None:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


# ---------------------------------------------------------------- DATA
def baca_penawaran(path):
    tawaran = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tawaran.append({
                "var": r["decision_variable"], "isp": r["isp"],
                "usd": F(r["regular_price_usd_month"]),
                "idr": int(r["regular_price_idr_month"]),
                "mbps": F(r["download_mbps"]),
            })
    return tawaran


def harga_ribu(t):
    """p_j dalam ribu Rupiah per bulan (nilai eksak)."""
    return F(t["idr"], 1000)


def saring_dominan(tawaran):
    """Paket i dominan (tidak akan dipilih) jika ada paket j yang lebih murah/sama dan
    lebih cepat/sama, dengan minimal satu sisi yang benar-benar lebih baik."""
    hasil = []
    for i in tawaran:
        dominan = any(
            j is not i and j["idr"] <= i["idr"] and j["mbps"] >= i["mbps"]
            and (j["idr"] < i["idr"] or j["mbps"] > i["mbps"]) for j in tawaran)
        hasil.append(dominan)
    return hasil


# ---------------------------------------------------------------- SIMPLEKS
def simpleks(c, A, b, nama, cetak=False, judul=""):
    """Simpleks tabel (maksimisasi, kendala <=, b >= 0).
    Kolom kunci = koefisien baris Z paling negatif, baris kunci = rasio positif terkecil."""
    m, n = len(A), len(c)
    T = [[F(v) for v in A[i]] + [F(int(i == k)) for k in range(m)] + [F(b[i])] for i in range(m)]
    z = [F(-v) for v in c] + [F(0)] * m + [F(0)]
    basis = [n + i for i in range(m)]
    kepala = nama + [f"s{i+1}" for i in range(m)]
    riwayat, it = [], 0

    def tampil(label, kolom=None, baris=None):
        print(f"\n=== {label} ===")
        print(f"{'Basis':<6}" + "".join(f"{h:>13}" for h in kepala) + f"{'NK':>13}{'Rasio':>12}")
        for i in range(m):
            rasio = fmt(T[i][-1] / T[i][kolom]) if kolom is not None and T[i][kolom] > 0 else ""
            print(f"{kepala[basis[i]]:<6}" + "".join(f"{fmt(v):>13}" for v in T[i][:-1]) + f"{fmt(T[i][-1]):>13}{rasio:>12}")
        print(f"{'Z':<6}" + "".join(f"{fmt(v):>13}" for v in z[:-1]) + f"{fmt(z[-1]):>13}")
        if kolom is not None:
            print(f"Kolom kunci: {kepala[kolom]} | Baris kunci: {kepala[basis[baris]]} | Angka kunci: {fmt(T[baris][kolom])}")

    if cetak and judul:
        print(f"\n##### {judul} #####")
    while True:
        e = min(range(n + m), key=lambda j: z[j])
        if z[e] >= 0:
            if cetak:
                tampil(f"TABEL OPTIMAL (Iterasi {it})")
            riwayat.append(([r[:] for r in T], z[:], basis[:], None, None))
            break
        rasio = [(T[i][-1] / T[i][e], i) for i in range(m) if T[i][e] > 0]
        r = min(rasio)[1]
        if cetak:
            tampil(f"ITERASI {it}", e, r)
        riwayat.append(([row[:] for row in T], z[:], basis[:], e, r))
        p = T[r][e]
        T[r] = [v / p for v in T[r]]
        for i in range(m):
            if i != r and T[i][e] != 0:
                f = T[i][e]
                T[i] = [a - f * bb for a, bb in zip(T[i], T[r])]
        f = z[e]
        z = [a - f * bb for a, bb in zip(z, T[r])]
        basis[r] = e
        it += 1
    x = {kepala[basis[i]]: T[i][-1] for i in range(m)}
    nilai = [x.get(nm, F(0)) for nm in nama]
    shadow = [z[n + i] for i in range(m)]
    return nilai, z[-1], shadow, riwayat, kepala


def relaksasi_lp(paket, B, cetak=False, judul=""):
    """paket: daftar dict (var, harga ribu, mbps). Mengembalikan (x, Z, shadow, riwayat, kepala)."""
    nama = [p["var"] for p in paket]
    c = [p["mbps"] for p in paket]
    A = [[p["p"] for p in paket], [F(1)] * len(paket)]
    return simpleks(c, A, [F(B), F(1)], nama, cetak, judul)


# ---------------------------------------------------------------- BRANCH AND BOUND
def branch_and_bound(paket, B, cetak=False):
    """Depth-first B&B. Cabang x_j = 1 (hanya paket j, jika terjangkau) dan x_j = 0 (paket j dibuang)."""
    terbaik = {"Z": F(-1), "var": None}
    cacah = [0]

    def node(daftar, label, kedalaman):
        cacah[0] += 1
        nomor = cacah[0] - 1
        pad = "  " * kedalaman
        if not daftar:
            if cetak:
                print(f"{pad}N{nomor} [{label}] tidak ada paket tersisa -> tidak layak")
            return
        x, Z, _, _, _ = relaksasi_lp(daftar, B)
        pecahan = [(v, p) for v, p in zip(x, daftar) if 0 < v < 1]
        if cetak:
            isi = ", ".join(f"{p['var']}={fmt(v)}" for v, p in zip(x, daftar) if v > 0)
            print(f"{pad}N{nomor} [{label}] LP: {isi or 'kosong'} | Z = {fmt(Z)}")
        if Z <= terbaik["Z"]:
            if cetak:
                print(f"{pad}   -> dipangkas (Z <= terbaik {fmt(terbaik['Z'])})")
            return
        if not pecahan:                                           # solusi biner
            terbaik["Z"], terbaik["var"] = Z, [p["var"] for v, p in zip(x, daftar) if v == 1][0]
            if cetak:
                print(f"{pad}   -> solusi biner, kandidat terbaik: {terbaik['var']} (Z = {fmt(Z)})")
            return
        v, pj = max(pecahan, key=lambda t: t[0])                  # variabel pecahan terbesar
        # cabang x_j = 1
        if pj["p"] <= B:
            cacah[0] += 1
            n1 = cacah[0] - 1
            if cetak:
                print(f"{pad}  N{n1} [{pj['var']}=1] paket tunggal terjangkau | Z = {fmt(pj['mbps'])}")
            if pj["mbps"] > terbaik["Z"]:
                terbaik["Z"], terbaik["var"] = pj["mbps"], pj["var"]
                if cetak:
                    print(f"{pad}     -> solusi biner, kandidat terbaik: {pj['var']} (Z = {fmt(pj['mbps'])})")
        else:
            cacah[0] += 1
            if cetak:
                print(f"{pad}  N{cacah[0]-1} [{pj['var']}=1] harga {fmt(pj['p'])} > anggaran {fmt(B)} -> tidak layak")
        # cabang x_j = 0
        node([q for q in daftar if q is not pj], f"{pj['var']}=0", kedalaman + 1)

    node(paket, "akar", 0)
    return terbaik["var"], terbaik["Z"], cacah[0]


def buat_visualisasi(tawaran, dominan, sensitivitas, anggaran_idr, pilihan, output_path):
    try:
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FuncFormatter
    except ImportError as error:
        raise RuntimeError("Visualisasi memerlukan matplotlib.") from error

    fig, (paket_ax, anggaran_ax) = plt.subplots(1, 2, figsize=(14, 6))
    harga_juta = [t["idr"] / 1_000_000 for t in tawaran]
    kecepatan = [float(t["mbps"]) for t in tawaran]

    for is_dominan, label, warna, marker in (
        (True, "Paket didominasi", "#aab2bd", "x"),
        (False, "Kandidat non-dominan", "#0072B2", "o"),
    ):
        indices = [i for i, status in enumerate(dominan) if status == is_dominan]
        paket_ax.scatter(
            [harga_juta[i] for i in indices],
            [kecepatan[i] for i in indices],
            label=label,
            color=warna,
            marker=marker,
            alpha=0.7,
            s=55,
        )

    for i, t in enumerate(tawaran):
        if not dominan[i]:
            paket_ax.annotate(
                t["var"],
                (harga_juta[i], kecepatan[i]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
            )
        if t["var"] == pilihan:
            paket_ax.scatter(
                [harga_juta[i]],
                [kecepatan[i]],
                marker="*",
                color="#D55E00",
                edgecolors="black",
                s=230,
                label=f"Terpilih pada anggaran Rp {anggaran_idr:,.0f}",
                zorder=4,
            )

    paket_ax.set_title("Harga dan kecepatan setiap paket")
    paket_ax.set_xlabel("Harga per bulan (juta Rupiah)")
    paket_ax.set_ylabel("Kecepatan unduh (Mbps)")
    paket_ax.grid(True, alpha=0.25)
    paket_ax.legend(fontsize=8)

    anggaran_juta = [item["anggaran_idr"] / 1_000_000 for item in sensitivitas]
    kecepatan_optimal = [float(item["mbps"]) for item in sensitivitas]
    anggaran_ax.step(
        anggaran_juta,
        kecepatan_optimal,
        where="post",
        color="#009E73",
        linewidth=2,
    )
    anggaran_ax.scatter(
        anggaran_juta,
        kecepatan_optimal,
        color="#009E73",
        s=42,
        zorder=3,
    )
    anggaran_ax.axvline(
        anggaran_idr / 1_000_000,
        color="#D55E00",
        linestyle="--",
        label=f"Anggaran dipilih: Rp {anggaran_idr:,.0f}",
    )
    for item in sensitivitas:
        if item["var"] is not None:
            anggaran_ax.annotate(
                item["var"],
                (item["anggaran_idr"] / 1_000_000, float(item["mbps"])),
                xytext=(4, 5),
                textcoords="offset points",
                fontsize=8,
            )
    anggaran_ax.set_title("Kecepatan maksimum berdasarkan anggaran")
    anggaran_ax.set_xlabel("Anggaran per bulan (juta Rupiah)")
    anggaran_ax.set_ylabel("Kecepatan unduh maksimum (Mbps)")
    anggaran_ax.grid(True, alpha=0.25)
    anggaran_ax.legend(fontsize=8)

    paket_ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"Rp {value:.1f} jt"))
    anggaran_ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"Rp {value:.1f} jt"))
    fig.suptitle("Optimasi Pemilihan Satu Paket Internet Berdasarkan Anggaran")
    fig.text(
        0.5,
        0.01,
        "Pilihan pada grafik adalah paket biner; garis kanan merangkum skenario anggaran.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- MAIN
def main():
    path = sys.argv[1] if len(sys.argv) > 1 else CSV_DEFAULT
    anggaran_idr = int(sys.argv[2]) if len(sys.argv) > 2 else ANGGARAN_DEFAULT
    grafik_path = sys.argv[3] if len(sys.argv) > 3 else GRAFIK_DEFAULT
    if not os.path.exists(path):
        sys.exit(f"File dataset tidak ditemukan: {path}\nLetakkan {CSV_DEFAULT} di folder yang sama atau berikan path sebagai argumen.")
    B = F(anggaran_idr, 1000)

    tawaran = baca_penawaran(path)
    dom = saring_dominan(tawaran)
    print(f"DATA: {len(tawaran)} penawaran dari {path}")
    print(f"{'Var':<5}{'ISP':<13}{'Harga (Rp)':>12}{'Unduh (Mbps)':>14}  Status")
    for t, d in zip(tawaran, dom):
        print(f"{t['var']:<5}{t['isp']:<13}{t['idr']:>12,}{fmt(t['mbps']):>14}  {'dominan' if d else 'non-dominan'}")
    paket = [{"var": t["var"], "isp": t["isp"], "p": harga_ribu(t), "mbps": t["mbps"], "idr": t["idr"]}
             for t, d in zip(tawaran, dom) if not d]
    paket.sort(key=lambda q: q["p"])
    print(f"\nPaket non-dominan: {len(paket)} -> " + ", ".join(p["var"] for p in paket))
    print(f"Anggaran B = Rp {anggaran_idr:,} per bulan  (= {fmt(B)} ribu Rupiah)")

    # --- formulasi model (langkah 1-3, mengikuti Section 4.2 Budianti dkk., 2020)
    import validasi_paper as vp
    print("\n=== FORMULASI MODEL ===")
    print(vp.formulasi(paket, B, len(tawaran) - len(paket)))
    print("\n=== TABEL INPUT MODEL (seperti Gambar 1 paper acuan) ===")
    for r in vp.tabel_input(paket, B):
        print("  " + " | ".join(f"{k}: {v}" for k, v in r.items() if v != ""))

    # --- relaksasi LP dengan simpleks
    x, Z, shadow, riwayat, kepala = relaksasi_lp(paket, B, cetak=True, judul="RELAKSASI LP (NODE AKAR)")
    print("\n=== SOLUSI RELAKSASI LP ===")
    for p, v in zip(paket, x):
        print(f"  {p['var']} = {fmt(v)}")
    print(f"  Z relaksasi = {fmt(Z)} Mbps")
    print(f"  Shadow price anggaran = {fmt(shadow[0])} Mbps per ribu Rupiah; kendala satu paket = {fmt(shadow[1])} Mbps")
    print("\n=== SOLUTION LIST RELAKSASI LP (seperti Gambar 2 paper acuan) ===")
    for r in vp.solution_list(paket, B):
        print(f"  {r['Variable']:<22}{r['Status']:>10}{r['Value']:>14}")

    # --- Branch and Bound
    print("\n=== BRANCH AND BOUND ===")
    pilih, Zbiner, jumlah_node = branch_and_bound(paket, B, cetak=True)
    if pilih is None:
        print("Tidak ada paket yang terjangkau dengan anggaran tersebut.")
        return
    terpilih = next(p for p in paket if p["var"] == pilih)
    print("\n=== SOLUSI OPTIMAL (BINER) ===")
    print(f"  {pilih} = 1 (ISP {terpilih['isp']}, Rp {terpilih['idr']:,}/bulan, {fmt(terpilih['mbps'])} Mbps)")
    print(f"  Z maksimum = {fmt(Zbiner)} Mbps | jumlah node B&B = {jumlah_node}")
    print(f"  Selisih relaksasi dan biner (integrality gap) = {fmt(Z - Zbiner)} Mbps")

    # --- peta keputusan terhadap anggaran
    print("\n=== ANALISIS SENSITIVITAS TERHADAP ANGGARAN ===")
    print(f"{'Anggaran (Rp)':>14}{'Z relaksasi':>13}{'Paket biner':>13}{'Unduh (Mbps)':>14}")
    sensitivitas = []
    for b_idr in ANGGARAN_UJI:
        bb = F(b_idr, 1000)
        if bb < min(p["p"] for p in paket):
            print(f"{b_idr:>14,}{'-':>13}{'-':>13}{'-':>14}")
            sensitivitas.append(
                {"anggaran_idr": b_idr, "var": None, "mbps": F(0)}
            )
            continue
        _, zr, _, _, _ = relaksasi_lp(paket, bb)
        pv, zb, _ = branch_and_bound(paket, bb)
        print(f"{b_idr:>14,}{fmt(zr, 2):>13}{pv:>13}{fmt(zb):>14}")
        sensitivitas.append(
            {"anggaran_idr": b_idr, "var": pv, "mbps": zb}
        )

    # --- validasi
    print("\n=== VALIDASI ===")
    enum = max((p for p in paket if p["p"] <= B), key=lambda p: p["mbps"])
    print(f"  Enumerasi (paket terjangkau dengan unduh tertinggi): {enum['var']}, {fmt(enum['mbps'])} Mbps")
    try:
        import numpy as np
        from scipy.optimize import linprog, milp, LinearConstraint, Bounds
        c = [-float(p["mbps"]) for p in paket]
        A = [[float(p["p"]) for p in paket], [1.0] * len(paket)]
        b = [float(B), 1.0]
        r = linprog(c, A_ub=A, b_ub=b, bounds=[(0, None)] * len(paket), method="highs")
        print(f"  SciPy linprog (relaksasi): Z = {-r.fun:.4f} | shadow price anggaran = {-r.ineqlin.marginals[0]:.4f}")
        print("  Simpleks sama dengan linprog:", "YA" if abs(-r.fun - float(Z)) < 1e-6 else "TIDAK")
        mi = milp(c, constraints=LinearConstraint(np.array(A), -np.inf, np.array(b)),
                  integrality=np.ones(len(paket)), bounds=Bounds(0, 1))
        pilih_milp = paket[int(np.argmax(mi.x))]["var"]
        print(f"  SciPy milp (biner): {pilih_milp}, Z = {-mi.fun:.4f}")
        print("  Branch and Bound sama dengan milp dan enumerasi:",
              "YA" if pilih_milp == pilih == enum["var"] and abs(-mi.fun - float(Zbiner)) < 1e-6 else "TIDAK")
    except ImportError:
        print("  scipy tidak terpasang; validasi hanya dengan enumerasi.")
    total_harga = sum(p["p"] for p in paket if p["var"] == pilih)
    print(f"  Harga paket terpilih {fmt(total_harga)} <= anggaran {fmt(B)} (ribu Rupiah): {'YA' if total_harga <= B else 'TIDAK'}")
    print("\n=== SOLUTION LIST KEPUTUSAN AKHIR (setelah Branch and Bound) ===")
    for r in vp.solution_list_biner(paket, B, pilih):
        print(f"  {r['Variable']:<34}{r['Status']:>9}{r['Value']:>12}")

    # --- validasi paper acuan
    print("\n=== VALIDASI 1: REPLIKASI PAPER ACUAN (Budianti dkk., 2020) ===")
    print(vp.laporan_replikasi())
    print("\n=== VALIDASI 2: EVALUASI KINERJA (mengikuti Genda, 2021) ===")
    semua = [{"var": t["var"], "p": harga_ribu(t), "mbps": t["mbps"]} for t in tawaran]
    ev = vp.evaluasi_kinerja(paket, semua, N=1000)
    print(vp.laporan_kinerja(ev))
    grafik_eval = os.path.splitext(grafik_path)[0] + "_evaluasi.png"
    vp.grafik_kinerja(ev, grafik_eval)

    buat_visualisasi(tawaran, dom, sensitivitas, anggaran_idr, pilih, grafik_path)
    print(f"\n  Grafik optimasi: {grafik_path}")
    print(f"  Grafik evaluasi kinerja: {grafik_eval}")


if __name__ == "__main__":
    main()