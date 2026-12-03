
from pathlib import Path

import pandas as pd
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

def main():
    sentiment = pd.read_csv(DATA / "naver_social_sentiment.csv")
    relevance = pd.read_csv(DATA / "naver_target_relevance.csv")

    # 1. Post volume by stock
    volume = (
        sentiment.groupby("stockName")
        .size()
        .reset_index(name="posts")
        .sort_values("posts", ascending=False)
    )

    fig1 = px.bar(
        volume,
        x="stockName",
        y="posts",
        title="Korean Stock Discussion Volume",
        labels={
            "stockName": "Stock",
            "posts": "Number of Posts",
        },
        text="posts",
    )
    fig1.write_html(DATA / "korean_post_volume.html")

    # 2. Sentiment distribution by stock
    distribution = (
        sentiment.groupby(["stockName", "sentiment_label"])
        .size()
        .reset_index(name="posts")
    )

    fig2 = px.bar(
        distribution,
        x="stockName",
        y="posts",
        color="sentiment_label",
        barmode="stack",
        title="Korean Stock Sentiment Distribution",
        labels={
            "stockName": "Stock",
            "posts": "Number of Posts",
            "sentiment_label": "Sentiment",
        },
    )
    fig2.write_html(DATA / "korean_sentiment_distribution.html")

    # 3. Financial relevance by stock
    relevance_summary = (
        relevance.groupby("stockName")
        .agg(
            total_posts=("stockName", "size"),
            financial_posts=("is_financially_relevant", "sum"),
        )
        .reset_index()
    )

    relevance_summary["other_posts"] = (
        relevance_summary["total_posts"]
        - relevance_summary["financial_posts"]
    )

    relevance_long = relevance_summary.melt(
        id_vars="stockName",
        value_vars=["financial_posts", "other_posts"],
        var_name="post_type",
        value_name="posts",
    )

    fig3 = px.bar(
        relevance_long,
        x="stockName",
        y="posts",
        color="post_type",
        barmode="stack",
        title="Financially Relevant vs Other Posts",
        labels={
            "stockName": "Stock",
            "posts": "Number of Posts",
            "post_type": "Post Type",
        },
    )
    fig3.write_html(DATA / "korean_relevance_distribution.html")

    print("\nKOREAN SENTIMENT CHARTS CREATED")
    print("=" * 55)
    print("1. korean_post_volume.html")
    print("2. korean_sentiment_distribution.html")
    print("3. korean_relevance_distribution.html")

    print("\nPOST VOLUME")
    print(volume.to_string(index=False))

    print("\nRELEVANCE SUMMARY")
    print(relevance_summary.to_string(index=False))


if __name__ == "__main__":
    main()
