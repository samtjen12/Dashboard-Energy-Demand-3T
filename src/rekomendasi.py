"""Aturan rekomendasi energi per wilayah.

Semua angka berasal dari prediksi 2026 (rata-rata tiga model) dan perhitungan
kapasitas/baterai pada notebook WP5. Perkiraan PLTS bersifat indikatif.
"""
CADANGAN = 0.30          # cadangan kapasitas pembangkit
PR_PLTS = 0.75           # performance ratio PLTS
KAB_TERTINGGAL = {'Papua': 22, 'Nusa Tenggara Timur': 13, 'Papua Barat': 8, 'Maluku': 6}


def angka(x, n=1):
    return f'{x:,.{n}f}'.replace(',', 'X').replace('.', ',').replace('X', '.')


def plts_mwp(gwh, porsi, radiasi):
    """Kapasitas PLTS (MWp) untuk memasok `porsi` dari kebutuhan energi tahunan.
    Produksi 1 MWp per tahun = radiasi (kWh/m2/hari) x 365 x PR (MWh)."""
    return gwh * 1000 * porsi / (radiasi * 365 * PR_PLTS)


def rekomendasi_provinsi(r) -> list[str]:
    """r: satu baris tabel profil provinsi."""
    out = []
    naik = r.GWh_2026 - r.GWh_2025
    out.append(f'**Pembangkit.** Siapkan kapasitas sekitar **{angka(r.kapasitas_MW)} MW** untuk 2026, '
               f'yaitu beban puncak {angka(r.beban_puncak_MW)} MW ditambah cadangan 30%. '
               f'Kebutuhan energi naik {angka(naik)} GWh dari 2025.')
    if r.hemat_baterai_pct == r.hemat_baterai_pct:  # bukan NaN
        teks = (f'**Baterai.** Dengan baterai {angka(r.baterai_MW)} MW / {angka(r.baterai_MWh, 0)} MWh, '
                f'pembangkit cukup **{angka(r.pembangkit_dengan_baterai_MW)} MW** '
                f'(hemat {angka(r.hemat_baterai_pct)}%).')
        if r.hemat_baterai_pct >= 38:
            teks += (f' Penghematannya besar karena faktor beban rendah ({angka(r.faktor_beban_pct)}%): '
                     'beban malam jauh di atas rata-rata harian.')
        out.append(teks)
    pv = plts_mwp(r.GWh_2026, 0.20, r.radiasi)
    teks = (f'**PLTS.** Radiasi matahari rata-rata {angka(r.radiasi, 2)} kWh/m²/hari. '
            f'Untuk memasok 20% kebutuhan energi diperlukan PLTS sekitar **{angka(pv, 0)} MWp**')
    teks += ', dan PLTS sebaiknya dipasangkan dengan baterai agar listrik siang bisa dipakai saat puncak malam.' if r.radiasi >= 5.0 else '.'
    out.append(teks)
    if r.rasio_elektrifikasi < 99:
        out.append(f'**Elektrifikasi.** Rasio elektrifikasi 2025 baru {angka(r.rasio_elektrifikasi)}%. '
                   'Jika program penyambungan rumah tangga baru dipercepat, kebutuhan bisa melebihi prediksi ini, '
                   'jadi cadangan kapasitas perlu dijaga.')
    else:
        out.append(f'**Elektrifikasi.** Rasio elektrifikasi 2025 sudah {angka(r.rasio_elektrifikasi)}%, '
                   'sehingga pertumbuhan lebih banyak datang dari kenaikan konsumsi per pelanggan.')
    return out
