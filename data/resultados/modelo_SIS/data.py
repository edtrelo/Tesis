import pandas as pd

df = pd.read_csv("test_results_smle.csv")

groupped_df = df.groupby(by = ["S", "M"])[["β", "σ"]].mean()

print(groupped_df)

params = [2.55504e-6, 1e-6]