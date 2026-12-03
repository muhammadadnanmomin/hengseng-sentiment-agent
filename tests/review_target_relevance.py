from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "processed" / "naver_target_relevance.csv"

def main():
    df = pd.read_csv(INPUT_FILE)

    print("\nTARGET RELEVANCE AUDIT")
    print("=" * 65)

    print("\nOVERLAP SUMMARY")
    print("-" * 65)

    print("Total posts:", len(df))
    print("Financially relevant:", int(df["is_financially_relevant"].sum()))
    print("Target stock mentions:", int(df["is_target_asset_relevant"].sum()))

    overlap = df[
        df["is_financially_relevant"]
        & df["is_target_asset_relevant"]
    ]

    print("Both financially relevant and target-mentioned:", len(overlap))

    print("\nTARGET MATCHES BY STOCK")
    print("-" * 65)

    for stock, group in df.groupby("stockName"):
        matched = group[group["is_target_asset_relevant"]]

        print(f"\n{stock}: {len(matched)} matches")

        for _, row in matched.head(8).iterrows():
            print("\nMatched terms:", row["matched_target_terms"])
            print("Financially relevant:", row["is_financially_relevant"])
            print("Text:", row["post_text"][:300])

    print("\nAUDIT COMPLETE")

if __name__ == "__main__":
    main()