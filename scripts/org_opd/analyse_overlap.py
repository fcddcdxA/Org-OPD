import pandas as pd

df = pd.read_csv(
    "diagnostics/org_probe/step1119_summary.tokens.csv"
)

n = len(df)
k = max(1, int(n * 0.2))

rank_ids = set(
    df.nlargest(k, "rank_distance").index
)

kl_ids = set(
    df.nlargest(k, "local_kl").index
)

overlap = len(rank_ids & kl_ids) / k

print("Top-20% overlap:", overlap)

print(
    df.groupby(
        pd.cut(
            df["teacher_entropy"],
            bins=[0, 0.1, 0.5, 1.0, float("inf")],
            include_lowest=True,
        ),
        observed=True,
    )[
        [
            "rank_distance",
            "local_kl",
            "org_kl",
            "gradient_ratio",
            "gradient_cosine",
            "onehot_rho",
        ]
    ].median()
)