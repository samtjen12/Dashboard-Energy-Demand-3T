# Dashboard Prediksi Kebutuhan Energi Listrik Wilayah 3T Indonesia

Dashboard ini adalah tahap **Deployment** (CRISP-DM) dari penelitian MBKM:

> **Prediksi Kebutuhan Energi Listrik Wilayah 3T Indonesia Menggunakan Ridge Regression, Random Forest, dan XGBoost dengan Explainable AI (SHAP)**
> Samuel Tjen (00000083345) · Sistem Informasi, Universitas Multimedia Nusantara · 2026
> Pembimbing: Ahmad Faza, S.Kom., M.T.I. · Bagian dari paket kerja WP5 penelitian *microgrid* panel surya wilayah 3T

![Ringkasan](docs/screenshots/ringkasan.png)

## Isi dashboard

| Halaman | Isi |
| --- | --- |
| Ringkasan | Akurasi terbaik, kebutuhan energi dan kapasitas 3T 2026, alur CRISP-DM |
| Eksplorasi Data | Tren indikator per provinsi, rasio elektrifikasi, sebaran pertumbuhan, korelasi fitur |
| Evaluasi Model | MAPE/MAE/RMSE default vs Grid Search, MAPE per tahun, aktual vs prediksi per provinsi, uji signifikansi, uji PDRB & cuaca |
| Explainable AI (SHAP) | Kepentingan fitur tiga model, sebaran SHAP, penjelasan satu prediksi |
| Prediksi 2026 & Kapasitas | Prediksi GWh 2026, beban puncak, kapasitas dengan cadangan yang bisa diatur, penghematan dengan baterai |
| Kabupaten NTT | Prediksi 2026 per kelompok kabupaten NTT dan kapasitas *microgrid* |
| Simulator Prediksi | Ubah nilai fitur dan lihat prediksi 2026 dari ketiga model secara langsung |

## Hasil utama

| Model | MAPE 32 provinsi | MAPE provinsi 3T |
| --- | --- | --- |
| Naive (pembanding) | 3,88% | 2,37% |
| Ridge Regression | 3,09% | **1,96%** |
| Random Forest | 3,09% | 2,23% |
| XGBoost | **3,03%** | 2,27% |

Ketiga model lebih akurat dari Naive dan setara secara statistik (Friedman p = 0,031; tidak ada pasangan yang berbeda signifikan setelah koreksi Bonferroni). Kebutuhan energi empat provinsi 3T tahun 2026 diprediksi **4.795 GWh (+6,8%)** dengan kapasitas pembangkit **1.298 MW** (cadangan 30%).

## Menjalankan secara lokal

```bash
git clone https://github.com/samtjen12/Dashboard-Energy-Demand-3T.git
cd Dashboard-Energy-Demand-3T
pip install -r requirements.txt
streamlit run app.py
```

Dashboard terbuka di `http://localhost:8501`.

## Struktur repositori

```
app.py                       # dashboard Streamlit
src/model.py                 # persiapan fitur, model final, rumus beban puncak
data/dataset_WP5_model.csv   # dataset 32 provinsi x 2014–2025
data/hasil/                  # hasil notebook: prediksi rolling-origin, SHAP, uji statistik,
                             # prediksi 2026, kapasitas & baterai, kabupaten NTT
notebooks/WP5_Modelling_Lengkap.ipynb   # notebook pemodelan lengkap
docs/screenshots/            # tangkapan layar dashboard
```

Model di halaman Simulator dilatih ulang saat aplikasi dibuka, memakai hyperparameter terbaik hasil Grid Search (Ridge α = 100; Random Forest 500 pohon, kedalaman 3; XGBoost 200 pohon, kedalaman 2, *learning rate* 0,01). Hasilnya sama dengan prediksi di notebook.

## Metode singkat

- **Data**: Statistik PLN 2014–2025, BPS, NASA POWER, Perpres No. 63 Tahun 2020. Provinsi 3T = provinsi dengan minimal 5 kabupaten tertinggal: Papua, Nusa Tenggara Timur, Papua Barat, Maluku.
- **Target**: pertumbuhan kWh terjual per tahun; **8 fitur lag-1** (pertumbuhan tahun lalu, pertumbuhan pelanggan, kesenjangan elektrifikasi, porsi rumah tangga, porsi industri, log kWh per pelanggan RT, kVA per pelanggan, penanda 3T).
- **Validasi**: *rolling-origin* dengan tahun uji 2021–2025; Grid Search bersarang dengan GroupKFold per provinsi.
- **Evaluasi**: MAPE (utama), MAE, RMSE; uji Wilcoxon dan Friedman dengan koreksi Bonferroni; SHAP.
- **Kapasitas**: beban puncak (MW) = GWh × 1000 / (faktor beban × 8760); kapasitas = beban puncak × 1,3.

## Keterbatasan

Data tahunan (sekitar 10 titik per provinsi); perubahan basis data PLN; pola beban harian sintetis sehingga ukuran baterai merupakan perkiraan awal; data listrik per kabupaten hanya tersedia untuk NTT.

| Evaluasi model | Simulator |
| --- | --- |
| ![Evaluasi](docs/screenshots/evaluasi.png) | ![Simulator](docs/screenshots/simulator.png) |
