import pandas as pd
import numpy as np
import os
from scipy.signal import savgol_filter
from scipy.integrate import trapezoid

base_dir = r"c:\Users\rayha\OneDrive\Documents\SEMESTER 4\4. Kecerdasan Artifisial dan Machine Learning (C)\UTS AI C\Alat Sensor CD Groundturth"
ppms = [2, 4, 6, 8, 10, 20, 40, 60, 80, 100, 200, 400, 600, 800, 1000]

# Load baseline
avg_kcl_i = np.load('1_pengolahan/avg_kcl_i.npy')

data_rows = []

for ppm in ppms:
    ppm_dir = os.path.join(base_dir, str(ppm))
    if not os.path.exists(ppm_dir):
        continue
    
    files = [f for f in os.listdir(ppm_dir) if f.endswith('.xlsx')]
    print(f"Processing {len(files)} files in {ppm} ppm with baseline correction...")
    
    for file in files:
        file_path = os.path.join(ppm_dir, file)
        try:
            df = pd.read_excel(file_path, header=None)
            
            if df.shape[1] < 20:
                v_col = df.iloc[2:, -2]
                i_col = df.iloc[2:, -1]
            else:
                v_col = df.iloc[2:, 18]
                i_col = df.iloc[2:, 19]
                
            v = pd.to_numeric(v_col, errors='coerce').dropna().values
            i = pd.to_numeric(i_col, errors='coerce').dropna().values
            
            if len(v) < 180 or len(i) < 180: # Ensure enough points for baseline subtraction
                continue
            
            # Baseline Correction
            i_corrected = i[:180] - avg_kcl_i
            v_corrected = v[:180]
                
            # Smoothing
            i_smooth = savgol_filter(i_corrected, 15, 3)
            
            # Features
            peak_i_pos = np.max(i_smooth)
            peak_i_neg = np.min(i_smooth)
            peak_v_pos = v_corrected[np.argmax(i_smooth)]
            peak_v_neg = v_corrected[np.argmin(i_smooth)]
            auc = trapezoid(np.abs(i_smooth), v_corrected)
            
            data_rows.append({
                'ppm': ppm,
                'filename': file,
                'peak_i_pos': peak_i_pos,
                'peak_i_neg': peak_i_neg,
                'peak_v_pos': peak_v_pos,
                'peak_v_neg': peak_v_neg,
                'auc': auc,
                'mean_i': np.mean(i_smooth),
                'std_i': np.std(i_smooth)
            })
        except Exception as e:
            pass

features_df = pd.DataFrame(data_rows)
output_path = "1_pengolahan/features_optimized.csv"
features_df.to_csv(output_path, index=False)
print(f"Optimized feature extraction complete. Total samples: {len(features_df)}")
