
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()

headlines = [
    "Tencent cuts its target price by 9%.",
    "Tencent retains its Outperform rating.",
    "Tencent reports strong revenue growth.",
    "Tencent earnings and cash flow remain under pressure.",
    "Tencent AI usage reaches a new record.",
    "Rising AI costs reduce operating profit."
]

print("\nFINANCIAL SENTIMENT TEST")
print("=" * 55)

for headline in headlines:
    result = analyzer.polarity_scores(headline)

    print("\nHeadline:", headline)
    print("Compound:", round(result["compound"], 4))
