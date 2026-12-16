# ⚡ Dasbor Analitik Inventaris & Rekomendasi Restok — Toko Listrik Bina Harja (A26-CS300)

## 1. Deskripsi Singkat Proyek
Aplikasi ini adalah dasbor analitik inventaris, pemantauan penjualan, dan sistem rekomendasi restok 7–14 hari berbasis Machine Learning untuk **Toko Listrik Bina Harja** (Tim Capstone **A26-CS300**).

Fitur utama aplikasi:
- **Ringkasan KPI Penjualan & Stok:** Omzet kotor/bersih, laba kotor, margin, unit terjual, kejadian stok habis, stok awal hari, prediksi penjualan 7–14 hari, dan rekomendasi order optimal.
- **6 Tab Analisis Interaktif:** Prioritas Restok, Produk Terlaris & Bergerak Lambat, Tren Harian & Lonjakan Kategori, Risiko Stok Habis & Evaluasi Akurasi Model, Pencarian & Ekspor CSV, serta Pengaturan Sumber Data & Ekspor JSON.
- **Integrasi Database Cloud (Neon PostgreSQL):** Membaca stok terkini dan transaksi kasir secara *live* dari database POS (digabungkan secara *hybrid* dengan data historis CSV), menjalankan inferensi model ML secara otomatis, serta menyinkronkan rekomendasi restok ke tabel `restock_recommendations` agar tampil di Web App POS.
- **Mode Fallback Lokal:** Jika kredensial database tidak diisi, dasbor otomatis berjalan menggunakan dataset lokal di folder `data/`.

**Tautan Aplikasi Live:** https://bina-harja.streamlit.app

---

## 2. Struktur Repositori
- `app.py` — Aplikasi utama Streamlit.
- `utils/` — Modul konektor data (`data_loader.py`), inferensi ML (`inference_engine.py`), kalkulasi metrik & prioritas restok (`metrics_engine.py`), visualisasi Plotly (`charts.py`), dan pemformatan (`formatting.py`).
- `notebooks/` — Notebook pelatihan model Machine Learning (`Tugas_7_Data_Splitting_Bina_Harja.ipynb`, `Ver2_Tugas_8_Menambah_fitur_tambahan.ipynb`, `Ver3_Tugas_9_Pengembangan_Model_Prediksi.ipynb`, `ver3_Tugas_10_Evaluasi_Model_Prediksi.ipynb`, `Tugas_11_Perbandingan_Hasil_Model_Prediksi.ipynb`, dan `Tugas_12_Validasi_Akhir.ipynb`).
- `models/` — Artefak model ML terlatih (`restock_model_7d.joblib` dan `restock_model_14d.joblib`).
- `data/` — Dataset historis bersih (`bina_harja_cleaned.csv`) dan data evaluasi uji (`test_predictions.parquet`).
- `.streamlit/secrets.toml.example` & `.env.example` — Template konfigurasi kredensial database.
- `requirements.txt` — Daftar dependensi Python proyek.

---

## 3. Petunjuk Setup Environment

### Prasyarat
- Python **3.11** atau **3.12**
- `pip` dan `git`

### Langkah Instalasi
1. **Clone repositori** (atau ekstrak file ZIP):
   ```bash
   git clone https://github.com/msidiqf/dashboard-toko-bina-harja
   cd dashboard-toko-bina-harja
   ```
2. **Buat dan aktifkan *virtual environment*:**
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
   - **Windows (Command Prompt / PowerShell):**
     ```bash
     python -m venv .venv
     .venv\Scripts\activate
     ```
3. **Instal seluruh dependensi:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Konfigurasi Environment / Kredensial Database (Opsional untuk Mode Live Neon):**
   - Salin `.streamlit/secrets.toml.example` menjadi `.streamlit/secrets.toml` (atau salin `.env.example` menjadi `.env`).
   - Isi nilai `DATABASE_URL` dengan string koneksi PostgreSQL Neon milik tim.
   - *(Jika dilewati, aplikasi tetap dapat dijalankan penuh menggunakan data lokal di folder `data/`.)*

---
## 4. Tautan & Cara Memuat Model Machine Learning
Model prediksi permintaan 7 hari dan 14 hari sudah disertakan langsung di dalam repositori ini dan dapat diunduh melalui tautan berikut:

- **Model Prediksi 7 Hari (`restock_model_7d.joblib`):** [Unduh restock_model_7d.joblib](https://github.com/msidiqf/dashboard-toko-bina-harja/raw/main/models/restock_model_7d.joblib)
- **Model Prediksi 14 Hari (`restock_model_14d.joblib`):** [Unduh restock_model_14d.joblib](https://github.com/msidiqf/dashboard-toko-bina-harja/raw/main/models/restock_model_14d.joblib)
- **Kode Pelatihan Model:** `notebooks/Tugas_7_Data_Splitting_Bina_Harja.ipynb`, `notebooks/Ver2_Tugas_8_Menambah_fitur_tambahan.ipynb`, `notebooks/Ver3_Tugas_9_Pengembangan_Model_Prediksi.ipynb`, `notebooks/ver3_Tugas_10_Evaluasi_Model_Prediksi.ipynb`, `notebooks/Tugas_11_Perbandingan_Hasil_Model_Prediksi.ipynb`, dan `notebooks/Tugas_12_Validasi_Akhir.ipynb`

### Cara Memuat (*Load*) & Menjalankan Inferensi Model
```python
import pandas as pd
from utils.inference_engine import load_joblib_artifact, run_live_inference

# 1. Memuat artefak model secara langsung
model_7d, feature_cols, sku_categories, meta = load_joblib_artifact("models/restock_model_7d.joblib")

# 2. Menjalankan inferensi 7 hari & 14 hari dari data historis
df_hist = pd.read_csv("data/bina_harja_cleaned.csv", parse_dates=["transaction_date"])
df_pred = run_live_inference(
    df_hist,
    "models/restock_model_7d.joblib",
    "models/restock_model_14d.joblib",
)
print(df_pred.head())
```

---

## 5. Cara Menjalankan Aplikasi

### Menjalankan Secara Lokal (macOS / Linux / Windows)
Pastikan *virtual environment* aktif, lalu jalankan:
```bash
streamlit run app.py
```
Buka browser pada alamat **`http://localhost:8501`**.

### Menjalankan Cepat di Windows
Klik dua kali file **`jalankan_dashboard.bat`** untuk menginstal dependensi dan membuka dasbor secara otomatis.

### Mengakses Versi Cloud (Streamlit Community Cloud)
Buka langsung tautan: **https://bina-harja.streamlit.app**