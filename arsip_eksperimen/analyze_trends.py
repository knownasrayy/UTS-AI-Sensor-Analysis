import pandas as pd

df = pd.read_csv('features.csv')
trends = df.groupby('ppm')[['peak_i_pos', 'peak_i_neg', 'auc', 'std_i', 'mean_i']].mean().reset_index()
print("Trends across ppm:")
print(trends)
