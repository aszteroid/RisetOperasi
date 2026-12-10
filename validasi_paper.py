"""
OPTIMASI PEMILIHAN PAKET INTERNET BERDASARKAN HARGA DAN KECEPATAN UNDUH
MENGGUNAKAN METODE SIMPLEX DAN BRANCH AND BOUND

Modul penyajian dan validasi yang mengikuti dua paper acuan:

[A] Budianti dkk. (2020), "Penggunaan Metode Simpleks untuk Memaksimalkan Target Sales
    pada Penjualan Paket Internet", J. Ris. & Ap. Mat. 4(2), 108-114.
    - Penyajian model 4 langkah: (1) variabel, (2) fungsi tujuan, (3) batasan, (4) hasil.
    - Tabel input model (seperti Gambar 1, QM for Windows) dan Solution list (Gambar 2).
    - VALIDASI 1: model paper direplikasi dengan solver simpleks program ini; hasilnya harus
      sama dengan yang dilaporkan paper (X1 = 96, X2 = 96, X3 = 48, Z = 3.840.000).

[B] Genda (2021), "Network Bandwidth Reservation Method Combining Machine Learning and
    Linear Programming", IEICE Commun. Express 10(6), 331-336.
    - VALIDASI 2: evaluasi kinerja seperti Section 3 paper: metode usulan dibandingkan dengan
      benchmark solusi optimal (di sini: enumerasi lengkap + SciPy milp/HiGHS) dan baseline
      cepat (di sini: greedy rasio Mbps/harga, padanan metode KSP). Ukuran: selisih terhadap
      optimal (%) dan waktu komputasi, pada N skenario anggaran acak (paper: N = 1.000 TS).
      Rasio ketidakoptimalan kumulatif P(k) mengikuti Persamaan (1) paper.
"""
import random
import time
from fractions import Fraction as F

from simplex_methode import branch_and_bound, fmt, relaksasi_lp, simpleks


# ================================================================ PENYAJIAN ALA PAPER [A]
def formulasi(paket, B, jumlah_dominan=0):
    """Teks langkah 1-3 (variabel, fungsi tujuan, batasan) seperti Section 4.2 paper [A]."""
    L = ["1. Menentukan variabel",
         "   x_j = 1 jika paket j dipilih, x_j = 0 jika tidak dipilih:"]
    for p in paket:
        L.append(f"   {p['var']:<4} = paket {p['isp']}, Rp {p['idr']:,}/bulan, {fmt(p['mbps'])} Mbps")
    if jumlah_dominan:
        L.append(f"   ({jumlah_dominan} paket lain didominasi (lebih mahal tetapi tidak lebih cepat), sehingga nilainya ditetapkan x_j = 0)")
    L += ["", "2. Menentukan fungsi tujuan (memaksimalkan kecepatan unduh, Mbps)",
          "   Maks Z = " + " + ".join(f"{fmt(p['mbps'])}{p['var']}" for p in paket), "",
          "3. Menentukan batasan",
          "   - Batasan anggaran (harga dalam ribu Rupiah per bulan):",
          "     " + " + ".join(f"{fmt(p['p'])}{p['var']}" for p in paket) + f" <= {fmt(B)}",
          "   - Batasan satu paket:",
          "     " + " + ".join(p["var"] for p in paket) + " <= 1",
          "   - Batasan nonnegatif dan biner: x_j >= 0, x_j bernilai 0 atau 1 pada keputusan akhir"]
    return "\n".join(L)


def tabel_input(paket, B):
    """Tabel input model seperti Gambar 1 paper [A] (tampilan QM for Windows)."""
    kol = [p["var"] for p in paket]
    baris = [
        ("Maximize", [p["mbps"] for p in paket], "", "",
         "Max " + " + ".join(f"{fmt(p['mbps'])}{p['var']}" for p in paket)),
        ("Constraint 1 (anggaran)", [p["p"] for p in paket], "<=", B,
         " + ".join(f"{fmt(p['p'])}{p['var']}" for p in paket) + f" <= {fmt(B)}"),
        ("Constraint 2 (satu paket)", [F(1)] * len(paket), "<=", F(1),
         " + ".join(kol) + " <= 1"),
    ]
    return [dict({"Baris": n}, **{k: fmt(v) for k, v in zip(kol, nilai)},
                 **{"Tanda": t, "RHS": fmt(r) if r != "" else "", "Equation form": e})
            for n, nilai, t, r, e in baris]


def solution_list(paket, B):
    """Solution list seperti Gambar 2 paper [A]: status Basic/NONBasic dari tabel simpleks optimal."""
    x, Z, _, riwayat, kepala = relaksasi_lp(paket, B)
    T, _, basis, _, _ = riwayat[-1]
    nilai = {kepala[b]: T[i][-1] for i, b in enumerate(basis)}
    label = {"s1": "slack 1 (anggaran)", "s2": "slack 2 (satu paket)"}
    rows = [{"Variable": label.get(h, h), "Status": "Basic" if h in nilai else "NONBasic",
             "Value": fmt(nilai.get(h, 0))} for h in kepala]
    rows.append({"Variable": "Optimal Value (Z)", "Status": "", "Value": fmt(Z)})
    return rows


def solution_list_biner(paket, B, pilih):
    """Solution list keputusan akhir (setelah Branch and Bound)."""
    rows, total = [], F(0)
    for p in paket:
        v = 1 if p["var"] == pilih else 0
        total += p["p"] * v
        rows.append({"Variable": p["var"], "Status": "Dipilih" if v else "-", "Value": str(v)})
    z = next((p["mbps"] for p in paket if p["var"] == pilih), F(0))
    rows += [{"Variable": "slack 1 (sisa anggaran, ribu Rp)", "Status": "", "Value": fmt(B - total)},
             {"Variable": "slack 2 (satu paket)", "Status": "", "Value": str(0 if pilih else 1)},
             {"Variable": "Optimal Value (Z)", "Status": "", "Value": fmt(z)}]
    return rows


# ================================================================ VALIDASI 1: REPLIKASI PAPER [A]
DILAPORKAN_A = {"X1": 96, "X2": 96, "X3": 48, "Z": 3_840_000}
JUMLAH_SALES_A = {"X1": ("Sales Senior", 6), "X2": ("Sales Junior", 8), "X3": ("Sales Magang", 8)}


def replikasi_budianti():
    """Selesaikan ulang model paper [A] dengan simpleks program ini.

    Maks Z = 20000 X1 + 15000 X2 + 10000 X3
      X1 + X2 + X3 <= 240 ;  -X1 + X2 <= 0
      versi QM (Gambar 1 paper) : -X1 + 2X3 = 0 ; -X2 + 2X3 = 0
      versi teks (Section 4.2)  : X1 >= 2X3      ; X2 >= 2X3
    Kendala '=' dengan RHS 0 ditulis sebagai dua kendala '<=' (a.x <= 0 dan -a.x <= 0),
    sehingga simpleks bentuk baku (kendala <=, b >= 0) dapat dipakai tanpa variabel artifisial.
    """
    c, nama = [20000, 15000, 10000], ["X1", "X2", "X3"]
    k1, k2, k3, k4 = [1, 1, 1], [-1, 1, 0], [-1, 0, 2], [0, -1, 2]
    neg = lambda r: [-v for v in r]
    hasil = {}
    for versi, A, b in (("QM (=)", [k1, k2, k3, neg(k3), k4, neg(k4)], [240, 0, 0, 0, 0, 0]),
                        ("Teks (>=)", [k1, k2, k3, k4], [240, 0, 0, 0])):
        t0 = time.perf_counter()
        x, Z, _, riwayat, _ = simpleks(c, A, b, nama)
        hasil[versi] = {"x": dict(zip(nama, x)), "Z": Z, "iterasi": len(riwayat) - 1,
                        "ms": (time.perf_counter() - t0) * 1000}
    qm = hasil["QM (=)"]
    qm["cocok"] = all(qm["x"][k] == v for k, v in DILAPORKAN_A.items() if k != "Z") and qm["Z"] == DILAPORKAN_A["Z"]
    try:
        from scipy.optimize import linprog
        r = linprog([-v for v in c], A_ub=[k1, k2], b_ub=[240, 0], A_eq=[k3, k4], b_eq=[0, 0], method="highs")
        qm["scipy_Z"] = -r.fun
    except ImportError:
        qm["scipy_Z"] = None
    return hasil


def laporan_replikasi(h=None):
    h = h or replikasi_budianti()
    qm, tk = h["QM (=)"], h["Teks (>=)"]
    L = ["Model paper [A]: Maks Z = 20000X1 + 15000X2 + 10000X3",
         "  X1 + X2 + X3 <= 240 ; -X1 + X2 <= 0 ; -X1 + 2X3 = 0 ; -X2 + 2X3 = 0", "",
         f"{'Variabel':<10}{'Paper':>12}{'Program ini':>14}{'Sama':>7}"]
    for k in ("X1", "X2", "X3"):
        L.append(f"{k:<10}{DILAPORKAN_A[k]:>12,}{fmt(qm['x'][k]):>14}{'YA' if qm['x'][k] == DILAPORKAN_A[k] else 'TIDAK':>7}")
    L.append(f"{'Z':<10}{DILAPORKAN_A['Z']:>12,}{int(qm['Z']):>14,}{'YA' if qm['Z'] == DILAPORKAN_A['Z'] else 'TIDAK':>7}")
    L.append(f"Iterasi simpleks: {qm['iterasi']} | waktu: {qm['ms']:.3f} ms")
    if qm.get("scipy_Z") is not None:
        L.append(f"Pembanding SciPy linprog (HiGHS): Z = {qm['scipy_Z']:,.0f}")
    L.append("Target per orang: " + ", ".join(
        f"{n} {fmt(qm['x'][k])}/{j} = {fmt(qm['x'][k] / j)}" for k, (n, j) in JUMLAH_SALES_A.items()))
    L += ["", f"KESIMPULAN VALIDASI 1: {'LULUS' if qm['cocok'] else 'GAGAL'} - solver simpleks program ini "
              f"{'menghasilkan' if qm['cocok'] else 'tidak menghasilkan'} solusi yang sama dengan paper.", "",
          "Catatan: jika kendala ditulis X1 >= 2X3 dan X2 >= 2X3 (seperti teks Section 4.2 paper),",
          f"hasilnya X1 = {fmt(tk['x']['X1'])}, X2 = {fmt(tk['x']['X2'])}, X3 = {fmt(tk['x']['X3'])}, "
          f"Z = {int(tk['Z']):,}. Angka 3.840.000 di paper hanya",
          "tercapai dengan kendala '=' seperti yang diinput di QM for Windows (Gambar 1 paper)."]
    return "\n".join(L)


# ================================================================ VALIDASI 2: EVALUASI KINERJA ALA PAPER [B]
def _greedy(lolos, B):
    """Baseline cepat: paket terjangkau dengan rasio Mbps/harga terbesar (padanan KSP di paper [B])."""
    t = [p for p in lolos if p["p"] <= B]
    return max(t, key=lambda p: p["mbps"] / p["p"]) if t else None


def _enumerasi(lolos, B):
    """Benchmark optimal: periksa semua paket (bukan hanya non-dominan)."""
    t = [p for p in lolos if p["p"] <= B]
    return max(t, key=lambda p: p["mbps"]) if t else None


def evaluasi_kinerja(paket, lolos, N=1000, seed=2021):
    """paket: kandidat non-dominan (masukan simpleks + B&B); lolos: semua paket yang lolos kendala,
    dengan kunci var, p (ribu Rp), mbps. Anggaran acak seragam antara harga termurah dan 1,1 x termahal."""
    rng = random.Random(seed)
    lo, hi = min(int(p["p"] * 1000) for p in lolos), int(max(p["p"] for p in lolos) * 1100)
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        c = np.array([-float(p["mbps"]) for p in lolos])
        A = np.array([[float(p["p"]) for p in lolos], [1.0] * len(lolos)])
    except ImportError:
        np = None
    metode = ("Branch and Bound (usulan)", "Greedy rasio (baseline)", "SciPy milp (benchmark)")
    hasil = {m: {"z": [], "ms": []} for m in metode}
    optimal = []
    for _ in range(N):
        b_idr = rng.randint(lo, hi)
        B = F(b_idr, 1000)
        e = _enumerasi(lolos, B)
        optimal.append(e["mbps"] if e else F(0))

        t0 = time.perf_counter()
        pv, zb, _ = branch_and_bound(paket, B)
        hasil[metode[0]]["ms"].append((time.perf_counter() - t0) * 1000)
        hasil[metode[0]]["z"].append(zb if pv else F(0))

        t0 = time.perf_counter()
        g = _greedy(lolos, B)
        hasil[metode[1]]["ms"].append((time.perf_counter() - t0) * 1000)
        hasil[metode[1]]["z"].append(g["mbps"] if g else F(0))

        if np is not None:
            t0 = time.perf_counter()
            r = milp(c, constraints=LinearConstraint(A, -np.inf, np.array([float(B), 1.0])),
                     integrality=np.ones(len(lolos)), bounds=Bounds(0, 1))
            hasil[metode[2]]["ms"].append((time.perf_counter() - t0) * 1000)
            hasil[metode[2]]["z"].append(F(str(round(-r.fun, 6))) if r.success else F(0))
    if np is None:
        del hasil[metode[2]]

    ringkas = []
    for m, d in hasil.items():
        cocok = [abs(float(z - o)) < 1e-6 for z, o in zip(d["z"], optimal)]
        gap = [float((o - z) / o) * 100 if o > 0 else 0.0 for z, o in zip(d["z"], optimal)]
        kum, s = [], 0          # P(k) = 1 - (jumlah skenario optimal s.d. k) / k   (Pers. 1 paper [B])
        for k, ok in enumerate(cocok, start=1):
            s += ok
            kum.append(1 - s / k)
        ringkas.append({"metode": m, "cocok_pct": 100 * sum(cocok) / N, "gap_rata": sum(gap) / N,
                        "gap_maks": max(gap), "ms_rata": sum(d["ms"]) / N, "ms_maks": max(d["ms"]), "Pk": kum})
    return {"N": N, "seed": seed, "rentang": (lo, hi), "ringkas": ringkas}


def laporan_kinerja(ev):
    lo, hi = ev["rentang"]
    L = [f"N = {ev['N']:,} skenario anggaran acak (seed {ev['seed']}), Rp {lo:,} s.d. Rp {hi:,}",
         "Benchmark optimal = enumerasi seluruh paket yang lolos kendala.", "",
         f"{'Metode':<27}{'Optimal':>9}{'Gap rata2':>11}{'Gap maks':>10}{'Waktu rata2':>13}{'Waktu maks':>12}"]
    for r in ev["ringkas"]:
        L.append(f"{r['metode']:<27}{r['cocok_pct']:>8.1f}%{r['gap_rata']:>10.3f}%{r['gap_maks']:>9.2f}%"
                 f"{r['ms_rata']:>10.3f} ms{r['ms_maks']:>9.2f} ms")
    bb = ev["ringkas"][0]
    lulus = bb["gap_maks"] < 1e-9
    L += ["", f"KESIMPULAN VALIDASI 2: {'LULUS' if lulus else 'PERLU DICEK'} - Branch and Bound mencapai solusi "
              f"optimal pada {bb['cocok_pct']:.1f}% skenario (paper [B] mensyaratkan selisih < 1%),",
          f"dengan waktu rata-rata {bb['ms_rata']:.3f} ms per keputusan (paper [B]: respons instan, < 1 s)."]
    return "\n".join(L)


def grafik_kinerja(ev, output_path):
    """Grafik seperti Fig. 3(b) dan 3(c) paper [B]."""
    import matplotlib.pyplot as plt
    warna = {"Branch and Bound (usulan)": "#C0392B", "Greedy rasio (baseline)": "#2E86C1",
             "SciPy milp (benchmark)": "#7F8C8D"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8))
    gaya = {"Branch and Bound (usulan)": ("--", 2.6, 3), "SciPy milp (benchmark)": (":", 1.6, 2)}
    for r in ev["ringkas"]:
        ls, lw, z = gaya.get(r["metode"], ("-", 1.8, 1))
        a.plot(range(1, ev["N"] + 1), r["Pk"], label=r["metode"], color=warna.get(r["metode"]),
               linestyle=ls, linewidth=lw, zorder=z)
    a.set_title("(a) Rasio ketidakoptimalan kumulatif P(k)")
    a.set_xlabel("Urutan skenario anggaran, k")
    a.set_ylabel("P(k)")
    a.grid(True, alpha=0.3)
    a.legend(fontsize=8)
    nama = [r["metode"].split(" (")[0] for r in ev["ringkas"]]
    b.bar(nama, [r["ms_rata"] for r in ev["ringkas"]],
          color=[warna.get(r["metode"]) for r in ev["ringkas"]])
    b.set_yscale("log")
    b.set_title("(b) Waktu komputasi rata-rata per keputusan")
    b.set_ylabel("Waktu [ms] (skala log)")
    b.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Evaluasi kinerja (mengikuti Section 3 Genda, 2021)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    print(laporan_replikasi())
