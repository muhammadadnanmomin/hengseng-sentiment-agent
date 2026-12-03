from pathlib import Path

import pandas as pd
import plotly.graph_objects as go


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "processed" / "ticker_market_snapshot.csv"
OUTPUT_DIR = ROOT / "reports" / "rankings"

EXCHANGES = {
    "HKEX": "Hong Kong",
    "KRX": "South Korea",
}


def load_snapshot():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Snapshot not found: {DATA_FILE}\n"
            "Run ticker_market_snapshot.py first."
        )

    df = pd.read_csv(DATA_FILE)

    required = [
        "ticker",
        "asset_name",
        "exchange",
        "daily_change_pct",
        "social_mentions",
        "social_sentiment_score",
        "social_sentiment_label",
        "news_article_count",
        "news_sentiment_score",
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    return df


def prepare_rankings(exchange_df):
    # Rank only assets for which social mention data exists.
    mentions = exchange_df.dropna(subset=["social_mentions"]).copy()
    mentions = mentions.sort_values(
        "social_mentions", ascending=False
    ).reset_index(drop=True)
    mentions.insert(0, "rank", range(1, len(mentions) + 1))

    # Do not treat missing sentiment as neutral.
    sentiment = exchange_df.dropna(
        subset=["social_sentiment_score"]
    ).copy()
    sentiment = sentiment.sort_values(
        "social_sentiment_score", ascending=False
    ).reset_index(drop=True)
    sentiment.insert(0, "rank", range(1, len(sentiment) + 1))

    # Daily price movement: highest gain to lowest return.
    price = exchange_df.dropna(subset=["daily_change_pct"]).copy()
    price = price.sort_values(
        "daily_change_pct", ascending=False
    ).reset_index(drop=True)
    price.insert(0, "rank", range(1, len(price) + 1))

    # News sentiment is a separate ranking, not mixed with social sentiment.
    news = exchange_df.dropna(
        subset=["news_sentiment_score"]
    ).copy()
    news = news.sort_values(
        "news_sentiment_score", ascending=False
    ).reset_index(drop=True)
    news.insert(0, "rank", range(1, len(news) + 1))

    return mentions, sentiment, price, news


def save_rankings(exchange_code, rankings):
    names = [
        "mentions",
        "social_sentiment",
        "daily_price_change",
        "news_sentiment",
    ]

    for name, df in zip(names, rankings):
        output_file = OUTPUT_DIR / f"{exchange_code.lower()}_{name}_ranking.csv"
        df.to_csv(output_file, index=False)


def make_bar_chart(df, value_column, title, value_label, color):
    if df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No usable data available for this ranking",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"size": 16},
        )
    else:
        chart_df = df.sort_values(value_column, ascending=True)

        fig = go.Figure(
            go.Bar(
                x=chart_df[value_column],
                y=chart_df["ticker"],
                orientation="h",
                text=chart_df[value_column].round(4),
                textposition="auto",
                marker={"color": color},
                hovertemplate=(
                    "%{y}<br>"
                    + value_label
                    + ": %{x:.4f}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title=value_label,
        yaxis_title="Ticker",
        template="plotly_white",
        height=380,
        margin={"l": 100, "r": 30, "t": 65, "b": 55},
    )

    return fig


def make_report(exchange_code, exchange_name, rankings, exchange_df):
    mentions, sentiment, price, news = rankings

    mention_chart = make_bar_chart(
        mentions,
        "social_mentions",
        "Explicit target mentions",
        "Mentions",
        "#3977B8",
    )

    sentiment_chart = make_bar_chart(
        sentiment,
        "social_sentiment_score",
        "Social sentiment score",
        "Sentiment score",
        "#26966F",
    )

    price_chart = make_bar_chart(
        price,
        "daily_change_pct",
        "Daily price movement",
        "Daily change (%)",
        "#8064A2",
    )

    news_chart = make_bar_chart(
        news,
        "news_sentiment_score",
        "News sentiment score (separate from social)",
        "News sentiment score",
        "#D18B36",
    )

    as_of = exchange_df["price_as_of"].dropna().max()

    def table_html(df, columns):
        if df.empty:
            return "<p>No usable observations available.</p>"

        available_columns = [c for c in columns if c in df.columns]

        return df[available_columns].to_html(
            index=False,
            border=0,
            classes="ranking-table",
            float_format=lambda value: f"{value:.4f}",
        )

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>{exchange_name} Market Ranking Report</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                max-width: 1150px;
                margin: 35px auto;
                padding: 0 20px;
                color: #222;
                background: #fafafa;
            }}
            h1, h2 {{
                color: #17324d;
            }}
            .note {{
                background: #eef3f8;
                padding: 14px;
                border-radius: 6px;
                line-height: 1.6;
            }}
            .ranking-table {{
                border-collapse: collapse;
                width: 100%;
                background: white;
                margin-bottom: 30px;
            }}
            .ranking-table th, .ranking-table td {{
                border-bottom: 1px solid #ddd;
                padding: 10px;
                text-align: left;
            }}
            .ranking-table th {{
                background: #e9eef4;
            }}
            .section {{
                margin-top: 35px;
            }}
            .footer {{
                margin-top: 35px;
                color: #666;
                font-size: 13px;
            }}
        </style>
    </head>
    <body>
        <h1>{exchange_name} Market Ranking Report</h1>
        <p>Exchange: {exchange_code} | Price data as of: {as_of}</p>

        <div class="note">
            <strong>Data interpretation:</strong>
            Mention rankings use explicit target mentions where available.
            Social sentiment and news sentiment are ranked separately.
            Missing sentiment is excluded rather than treated as neutral.
            Daily price movement is historical market data, not a forecast.
        </div>

        <div class="section">
            <h2>1. Social mention ranking</h2>
            {table_html(mentions, ['rank', 'ticker', 'asset_name', 'social_mentions', 'social_source'])}
            {mention_chart.to_html(full_html=False, include_plotlyjs='cdn')}
        </div>

        <div class="section">
            <h2>2. Social sentiment ranking</h2>
            {table_html(sentiment, ['rank', 'ticker', 'asset_name', 'social_sentiment_score', 'social_sentiment_label'])}
            {sentiment_chart.to_html(full_html=False, include_plotlyjs=False)}
        </div>

        <div class="section">
            <h2>3. Daily price movement ranking</h2>
            {table_html(price, ['rank', 'ticker', 'asset_name', 'daily_change_pct', 'price_direction'])}
            {price_chart.to_html(full_html=False, include_plotlyjs=False)}
        </div>

        <div class="section">
            <h2>4. News sentiment ranking</h2>
            {table_html(news, ['rank', 'ticker', 'asset_name', 'news_article_count', 'news_sentiment_score', 'news_sentiment_label'])}
            {news_chart.to_html(full_html=False, include_plotlyjs=False)}
        </div>

        <div class="footer">
            Experimental research output. Sentiment scores are heuristic
            estimates and are not validated trading signals.
            Support/resistance proxies are historical 20-session extremes.
        </div>
    </body>
    </html>
    """

    output_file = OUTPUT_DIR / f"{exchange_name.lower().replace(' ', '_')}_ranking_report.html"
    output_file.write_text(html, encoding="utf-8")

    print(f"Saved report: {output_file}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    snapshot = load_snapshot()

    print("=" * 75)
    print("EXCHANGE RANKING REPORT GENERATOR")
    print("=" * 75)

    for exchange_code, exchange_name in EXCHANGES.items():
        exchange_df = snapshot[
            snapshot["exchange"] == exchange_code
        ].copy()

        if exchange_df.empty:
            print(f"\nNo records found for {exchange_name}.")
            continue

        rankings = prepare_rankings(exchange_df)

        save_rankings(exchange_code, rankings)
        make_report(
            exchange_code,
            exchange_name,
            rankings,
            exchange_df,
        )

        print(f"\n{exchange_name}")
        print("-" * 75)

        print("\nTOP SOCIAL MENTIONS")
        if rankings[0].empty:
            print("No mention data available.")
        else:
            print(
                rankings[0][["ticker", "social_mentions"]]
                .to_string(index=False)
            )

        print("\nSOCIAL SENTIMENT")
        if rankings[1].empty:
            print("No usable social sentiment data available.")
        else:
            print(
                rankings[1][
                    ["ticker", "social_sentiment_score", "social_sentiment_label"]
                ].to_string(index=False)
            )

        print("\nDAILY PRICE MOVEMENT")
        print(
            rankings[2][
                ["ticker", "daily_change_pct", "price_direction"]
            ].to_string(index=False)
        )

        print("\nNEWS SENTIMENT")
        if rankings[3].empty:
            print("No usable news sentiment data available.")
        else:
            print(
                rankings[3][
                    ["ticker", "news_sentiment_score", "news_sentiment_label"]
                ].to_string(index=False)
            )

    print("\nAll exchange ranking reports generated.")


if __name__ == "__main__":
    main()
