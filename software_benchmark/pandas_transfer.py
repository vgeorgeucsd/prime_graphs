import pandas as pd
from sklearn.metrics import adjusted_rand_score

def load(path):
    return pd.read_csv(path)[["gene", "baseline_cluster", "prime_cluster"]]

a = load("pandas15_prime_vs_baselines.csv")
b = load("pandas20_prime_vs_baselines.csv")

m = a.merge(b, on="gene", suffixes=("_15", "_20"))

print("Baseline ARI:",
      adjusted_rand_score(m.baseline_cluster_15, m.baseline_cluster_20))

print("Prime ARI:",
      adjusted_rand_score(m.prime_cluster_15, m.prime_cluster_20))

