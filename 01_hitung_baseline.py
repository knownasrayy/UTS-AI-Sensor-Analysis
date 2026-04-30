import pandas as pd
import numpy as np
import os

base_dir = r"c:\Users\rayha\OneDrive\Documents\SEMESTER 4\4. Kecerdasan Artifisial dan Machine Learning (C)\UTS AI C\Alat Sensor CD Groundturth"
kcl_dir = os.path.join(base_dir, "KCL")

files = [f for f in os.listdir(kcl_dir) if f.endswith('.xlsx')]
print(f"Processing {len(files)} KCL files for baseline...")

all_kcl_i = []

for file in files:
    file_path = os.path.join(kcl_dir, file)
    try:
        df = pd.read_excel(file_path, header=None)
        # Scan 10 is columns 18, 19
        i = pd.to_numeric(df.iloc[2:, 19], errors='coerce').dropna().values
        if len(i) > 150: # Expecting around 181 rows
            all_kcl_i.append(i[:180]) # Truncate to a fixed length for averaging
    except:
        continue

avg_kcl_i = np.mean(all_kcl_i, axis=0)
np.save('1_pengolahan/avg_kcl_i.npy', avg_kcl_i)
print(f"Baseline (KCL) profile saved. Shape: {avg_kcl_i.shape}")
