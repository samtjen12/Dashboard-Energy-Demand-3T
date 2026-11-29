# Peta Kebutuhan Energi Listrik 2026 – Wilayah 3T Indonesia

Dashboard ini menyajikan hasil penelitian MBKM **"Prediksi Kebutuhan Energi Listrik Wilayah 3T Indonesia Menggunakan Ridge Regression, Random Forest, dan XGBoost dengan Explainable AI (SHAP)"** dalam bentuk peta. Untuk setiap provinsi (dan kabupaten di NTT) pengguna dapat melihat prediksi kebutuhan energi tahun 2026 beserta rekomendasi kapasitas pembangkit, baterai, dan PLTS.

Samuel Tjen (00000083345) · Sistem Informasi, Universitas Multimedia Nusantara · 2026
Pembimbing: Ahmad Faza, S.Kom., M.T.I. · Bagian dari paket kerja WP5 penelitian *microgrid* panel surya wilayah 3T

**Buka dashboard: https://energi-3t-wp5.streamlit.app**

![Peta provinsi](docs/screenshots/peta_provinsi.png)

## Halaman

| Halaman | Isi |
| --- | --- |
| Peta provinsi | Bawaan **Fokus 3T**: peta empat provinsi 3T, total kebutuhan dan kapasitas 3T, serta perbandingan kapasitas dengan dan tanpa baterai. Pilihan **Semua provinsi** menampilkan 32 wilayah provinsi (warna bisa diganti: prediksi energi, pertumbuhan, kapasitas, penghematan baterai, rasio elektrifikasi, radiasi matahari). Klik provinsi untuk melihat prediksi 2026, beban puncak, rekomendasi pembangkit, baterai, PLTS, dan elektrifikasi, serta tren 2014–2026. |
| Kabupaten NTT | Peta kabupaten di Nusa Tenggara Timur dengan prediksi energi dan kapasitas per kabupaten, ditandai wilayah yang memuat kabupaten tertinggal. |
| Simulasi skenario | Ubah rasio elektrifikasi, pertumbuhan pelanggan, cadangan, faktor beban, dan target porsi PLTS; prediksi dihitung ulang langsung oleh tiga model. |
| Tentang data dan model | Akurasi model, faktor yang paling berpengaruh, sumber data, cara menghitung, dan keterbatasan. |

![Rekomendasi](docs/screenshots/rekomendasi_provinsi.png)

## Hasil utama

- Kebutuhan energi empat provinsi 3T (Maluku, NTT, Papua, Papua Barat) tahun 2026 diprediksi **4.795 GWh (+6,8%)**, dengan kapasitas pembangkit **1.298 MW** (cadangan 30%).
- Dengan baterai, kapasitas pembangkit di provinsi 3T dapat dihemat **30–43%**.
- Akurasi uji 2021–2025 (MAPE): XGBoost 3,03% untuk semua provinsi; Ridge Regression 1,96% untuk provinsi 3T. Ketiga model setara secara statistik, sehingga prediksi memakai rata-ratanya.

## Menjalankan secara lokal

```bash
git clone https://github.com/samtjen12/Dashboard-Energy-Demand-3T.git
cd Dashboard-Energy-Demand-3T
pip install -r requirements.txt
streamlit run app.py
```

## Struktur repositori

```
app.py                      # aplikasi Streamlit
src/model.py                # rekayasa fitur dan model final (sama dengan notebook)
src/rekomendasi.py          # aturan rekomendasi pembangkit, baterai, PLTS
data/dataset_WP5_model.csv  # dataset 32 provinsi x 2014–2025
data/hasil/                 # hasil notebook: prediksi, kapasitas & baterai, kabupaten NTT, SHAP, uji statistik
data/peta/                  # batas wilayah provinsi dan kabupaten NTT (GeoJSON, disederhanakan)
notebooks/                  # notebook pemodelan lengkap WP5
```

## Cara menghitung

- Prediksi 2026 = rata-rata pertumbuhan dari Ridge Regression, Random Forest, dan XGBoost (hyperparameter hasil Grid Search) × energi 2025.
- Beban puncak (MW) = GWh × 1000 / (faktor beban × 8760). Kapasitas disarankan = beban puncak + cadangan 30%.
- Baterai: pembangkit mengikuti beban rata-rata harian tertinggi, baterai menutup selisih saat puncak (efisiensi 90%), dari pola beban harian sintetis.
- PLTS: 1 MWp menghasilkan radiasi (kWh/m²/hari) × 365 × 0,75 MWh per tahun; radiasi dari NASA POWER rata-rata 2016–2025.

## Sumber data dan keterbatasan

Statistik PLN 2014–2025, BPS, NASA POWER, Perpres No. 63 Tahun 2020. Batas wilayah dari GeoJSON provinsi Indonesia (ans-4175/peta-indonesia-geojson) dan GADM melalui rifani/geojson-political-indonesia.

Data tahunan hanya sekitar 10 titik per provinsi, pola beban harian bersifat sintetis, dan data kabupaten hanya tersedia untuk NTT. Angka baterai dan PLTS adalah perkiraan awal untuk perencanaan.
