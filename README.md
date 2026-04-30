# 🧪 UTS AI & Machine Learning: Analisis Kinerja Sensor Cadmium
**Nama:** Rayhan Agnan Kusuma  
**NRP:** 5027241102

Proyek ini bertujuan untuk memodelkan akurasi sensor kimia untuk deteksi Cadmium (2-1000 ppm) menggunakan teknik Machine Learning dengan koreksi baseline KCL dan regresi logaritmik.

## 📁 Struktur Folder
Folder telah dirapikan sesuai dengan poin-poin instruksi UTS:

1.  **`1_pengolahan/`**: Berisi hasil preprocessing, koreksi baseline KCL, dan ekstraksi fitur teroptimasi.
2.  **`2_pemodelan/`**: Berisi model Machine Learning yang telah dilatih (`sensor_model.pkl`).
3.  **`3_luaran_dan_evaluasi/`**: Berisi laporan akhir, grafik visualisasi, dan metrik akurasi.
4.  **`Alat Sensor CD Groundturth/`**: Dataset mentah *Cyclic Voltammetry*.
5.  **`arsip_eksperimen/`**: Kumpulan script awal dan eksperimen sebelum optimasi.

## 🚀 Alur Eksekusi (Workflow)
Jalankan script sesuai urutan nomor untuk mereproduksi hasil:

### Step 1: Hitung Baseline
Menghasilkan profil rata-rata larutan KCL untuk membersihkan noise sensor.
```bash
python 01_hitung_baseline.py
```

### Step 2: Pengolahan & Fitur
Melakukan smoothing (Savitzky-Golay), koreksi baseline, dan ekstraksi fitur (Peak Current/Voltage, AUC).
```bash
python 02_pengolahan_dan_fitur.py
```

### Step 3: Pemodelan
Melatih model Random Forest Regressor menggunakan target skala logaritmik untuk akurasi optimal.
```bash
python 03_pemodelan.py
```

### Step 4: Evaluasi & Visualisasi
Menghasilkan grafik Predicted vs Actual, Calibration Curve, dan distribusi error.
```bash
python 04_evaluasi_dan_visualisasi.py
```

## 📊 Ringkasan Hasil
- **Metode**: Random Forest + Log-Target Regression.
- **R-Squared (Log Scale)**: 0.950.
- **5-Fold Cross-Validation $R^2$**: **0.971**.
- **MAE**: 32.06 ppm.

---
*Laporan detail dapat ditemukan di: [Laporan_UTS_Rayhan.md](./Laporan_UTS_Rayhan.md)*
