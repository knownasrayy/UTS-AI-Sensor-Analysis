import pandas as pd
import os

file_path = r"c:\Users\rayha\OneDrive\Documents\SEMESTER 4\4. Kecerdasan Artifisial dan Machine Learning (C)\UTS AI C\Alat Sensor CD Groundturth\2\Cad_2ppm_1.xlsx"

try:
    df = pd.read_excel(file_path, header=None)
    # The header is actually on row 0 or 1. Let's see.
    print(df.iloc[:10, :4]) # Show first 10 rows of first 2 scans
except Exception as e:
    print(f"Error: {e}")
