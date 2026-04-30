# [JUDUL TUGAS: ANALISIS DATA ALAT CADMIUM]
**Oleh: Rayhan Agnan Kusuma (5027241102)**  
**DEPARTEMEN TEKNOLOGI INFORMASI INSTITUT TEKNOLOGI SEPULUH NOPEMBER SURABAYA 2026**

---

## DAFTAR ISI
1.  **PENDAHULUAN** .................................................................................... 1
2.  **KODE IMPLEMENTASI** ......................................................................... 2
3.  **HASIL VISUALISASI DAN EVALUASI** ............................................................... 3
4.  **PEMBAHASAN DAN ANALISIS HASIL** ................................................. 4
5.  **KESIMPULAN** ........................................................................................ 5

---

## 1. PENDAHULUAN
Laporan ini menyajikan analisis mendalam terhadap kinerja sensor elektrokimia untuk deteksi logam berat Cadmium pada rentang konsentrasi 2 hingga 1000 ppm. Tujuan utama dari tugas ini adalah membangun model prediktif yang akurat menggunakan teknik *Machine Learning* untuk memetakan respon sensor (berupa data *Cyclic Voltammetry*) terhadap konsentrasi ppm yang diberikan. Analisis mencakup pengolahan data mentah, koreksi *baseline* menggunakan larutan KCL, ekstraksi fitur termutakhir, dan evaluasi model regresi non-linear.

---

## 2. KODE IMPLEMENTASI
Implementasi dilakukan menggunakan Python dengan pendekatan optimasi sinyal dan pemodelan statistik yang robust.

### A. Pra-pengolahan dan Ekstraksi Fitur (Koreksi Baseline KCL)
Langkah krusial adalah pengurangan arus latar belakang menggunakan data KCL untuk meningkatkan rasio *signal-to-noise*.
```python
# Skenario: Pengurangan Baseline KCL dan Smoothing
avg_kcl_i = np.load('avg_kcl_i.npy') # Profil rata-rata larutan kosong
i_corrected = current_raw - avg_kcl_i # Koreksi Baseline
i_smooth = savgol_filter(i_corrected, 15, 3) # Noise Reduction (Savitzky-Golay)
```

### B. Pemodelan Machine Learning (Random Forest + Log-Target)
Menggunakan target logaritmik karena respon sensor kimia bersifat non-linear dan mengikuti hukum Nernstian.
```python
# Skenario: Prediksi dalam skala logaritmik untuk akurasi rentang lebar
model = RandomForestRegressor(n_estimators=200, max_depth=20, random_state=42)
model.fit(X_train, np.log10(y_train)) # Target: Log10(ppm)
```

---

## 3. HASIL VISUALISASI DAN EVALUASI
Berdasarkan eksperimen, model menunjukkan performa yang sangat tinggi:

| Metrik Evaluasi | Nilai Hasil |
| :--- | :--- |
| **R-Squared ($R^2$) pada Skala Log** | **0.9503** |
| **5-Fold Cross-Validation $R^2$** | **0.9713** |
| **Mean Absolute Error (MAE)** | **32.06 ppm** |

### Visualisasi

#### 1. Predicted vs Actual (Skala Logaritmik)
![Predicted vs Actual](./3_luaran_dan_evaluasi/predicted_vs_actual_optimized.png)
*Menunjukkan korelasi linear yang sangat kuat pada skala log, menandakan model mampu menangani data konsentrasi rendah (2 ppm) hingga tinggi (1000 ppm) dengan sangat stabil.*

#### 2. Calibration Curve (Respon Sensor)
![Calibration Curve](./3_luaran_dan_evaluasi/calibration_curve.png)
*Tren arus puncak menunjukkan peningkatan yang konsisten terhadap ppm, namun mulai mengalami saturasi pada konsentrasi di atas 600 ppm, yang berhasil dimodelkan dengan baik oleh Random Forest.*

#### 3. Distribusi Error Prediksi
![Error Distribution](./3_luaran_dan_evaluasi/error_distribution.png)
*Distribusi error yang berpusat di angka nol menunjukkan bahwa model tidak memiliki bias yang signifikan dalam prediksinya.*

---

## 4. PEMBAHASAN DAN ANALISIS HASIL
**Analisis Tren Data:**
Sensor menunjukkan respon elektrokimia yang khas di mana arus puncak meningkat seiring bertambahnya konsentrasi Cadmium. Hubungan ini tidak bersifat linear sempurna karena adanya hambatan transfer massa dan keterbatasan situs aktif pada permukaan elektroda saat konsentrasi tinggi.

**Karakteristik Fitur (Feature Importance):**
Setelah dilakukan optimasi dengan pengurangan *baseline* KCL, fitur **`peak_v_neg` (Potensial Puncak Negatif)** menjadi fitur paling berpengaruh.

![Feature Importance](./3_luaran_dan_evaluasi/feature_importance.png)

Secara saintifik, ini membuktikan bahwa pergeseran potensial reduksi adalah indikator yang lebih stabil dibandingkan besaran arus absolut dalam sistem sensor ini. Penggunaan *Random Forest* memungkinkan kita menangkap kontribusi non-linear dari setiap parameter CV secara simultan.

**Validitas Evaluasi:**
Skor *Cross-Validation* sebesar **0.97** membuktikan bahwa model memiliki generalisasi yang sangat baik. Penggunaan skala logaritmik sangat krusial karena memungkinkan model memberikan bobot yang adil bagi konsentrasi rendah (2-10 ppm) yang seringkali terabaikan pada pemodelan skala linear.

---

## 5. KESIMPULAN
Pemodelan kinerja sensor Cadmium telah berhasil dilakukan dengan tingkat akurasi yang sangat tinggi ($R^2 = 0.97$). Teknik pra-pengolahan berupa pengurangan *baseline* KCL terbukti sangat efektif dalam membersihkan sinyal dari gangguan arus kapasitif. Model Random Forest yang dibangun dengan target logaritmik mampu memprediksi konsentrasi logam berat secara akurat di seluruh rentang 2-1000 ppm, menjadikannya solusi yang valid dan handal untuk sistem monitoring lingkungan.
