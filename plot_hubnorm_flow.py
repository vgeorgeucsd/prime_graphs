import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse

def main(summary_csv, out_png):
    df = pd.read_csv(summary_csv)

    df_long = df.melt(
        id_vars=["disease","method"],
        value_vars=["mean_top1_mass","hubnorm_mean_top1_mass"],
        var_name="metric",
        value_name="value"
    )

    df_long["metric"] = df_long["metric"].map({
        "mean_top1_mass": "Raw",
        "hubnorm_mean_top1_mass": "Hub-normalized"
    })

    plt.figure(figsize=(9,5))
    sns.barplot(
        data=df_long,
        x="method",
        y="value",
        hue="metric",
        errorbar="se"
    )

    plt.ylabel("Mean top-1 flow mass")
    plt.xlabel("")
    plt.title("Program flow coherence with and without hub normalization")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    print(f"Saved: {out_png}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary_csv", required=True)
    ap.add_argument("--out_png", required=True)
    args = ap.parse_args()
    main(args.summary_csv, args.out_png)

