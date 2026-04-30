import pandas as pd
import numpy as np
import os
from scipy.signal import savgol_filter
from scipy.integrate import trapezoid

base_dir = r"c:\Users\rayha\OneDrive\Documents\SEMESTER 4\4. Kecerdasan Artifisial dan Machine Learning (C)\UTS AI C\Alat Sensor CD Groundturth"
ppms = [2, 4, 6, 8, 10, 20, 40, 60, 80, 100, 200, 400, 600, 800, 1000]

data_rows = []

for ppm in ppms:
    ppm_dir = os.path.join(base_dir, str(ppm))
    if not os.path.exists(ppm_dir):
        continue
    
    files = [f for f in os.listdir(ppm_dir) if f.endswith('.xlsx')]
    print(f"Processing {len(files)} files in {ppm} ppm...")
    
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
            
            if len(v) < 10 or len(i) < 10:
                continue
                
            window = min(15, len(i) // 2 * 2 - 1)
            if window > 3:
                i_smooth = savgol_filter(i, window, 3)
            else:
                i_smooth = i
            
            peak_i_pos = np.max(i_smooth)
            peak_i_neg = np.min(i_smooth)
            peak_v_pos = v[np.argmax(i_smooth)]
            peak_v_neg = v[np.argmin(i_smooth)]
            auc = trapezoid(np.abs(i_smooth), v)
            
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
            print(f"Error in {file}: {e}")

features_df = pd.DataFrame(data_rows)
output_path = r"c:\Users\rayha\OneDrive\Documents\SEMESTER 4\4. Kecerdasan Artifisial dan Machine Learning (C)\UTS AI C\features.csv"
features_df.to_csv(output_path, index=False)
print(f"Feature extraction complete. Total samples: {len(features_df)}")
