import pandas as pd
import numpy as np
import os

file_path = r"c:\Users\rayha\OneDrive\Documents\SEMESTER 4\4. Kecerdasan Artifisial dan Machine Learning (C)\UTS AI C\Alat Sensor CD Groundturth\2\Cad_2ppm_1.xlsx"

df = pd.read_excel(file_path, header=None)
print("Shape:", df.shape)
print("Row 0:", df.iloc[0, :].tolist())
print("Row 1:", df.iloc[1, :].tolist())
print("Row 2:", df.iloc[2, :].tolist())

# Try to get column 18 and 19
v_col = df.iloc[2:, 18]
i_col = df.iloc[2:, 19]

print("V column sample:", v_col.head().tolist())
print("I column sample:", i_col.head().tolist())

v = pd.to_numeric(v_col, errors='coerce')
i = pd.to_numeric(i_col, errors='coerce')

print("Numeric V non-null:", v.notnull().sum())
print("Numeric I non-null:", i.notnull().sum())
