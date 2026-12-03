
from src.analysis.korean_sentiment import analyze_sentiment


TEST_CASES = [
    {
        "text": "주가가 급등하고 실적도 개선됐다",
        "expected": "Positive",
    },
    {
        "text": "실적 악화와 주가 급락으로 손실이 커졌다",
        "expected": "Negative",
    },
    {
        "text": "아무리 호재가 있어도 주가가 하락한다",
        "expected": "Negative",
    },
    {
        "text": "주가가 상승하지 않았다",
        "expected": "Negative",
    },
    {
        "text": "회사의 실적이 개선되지 않았다",
        "expected": "Negative",
    },
    {
        "text": "주가는 보합세를 유지하고 있다",
        "expected": "Neutral",
    },
    {
        "text": "주가가 오르지도 내리지도 않았다",
        "expected": "Neutral",
    },
    {
        "text": "주가가 반등했지만 실적은 부진하다",
        "expected": "Mixed",
    },
    {
        "text": "침몰하는 기업이라 투자하기 싫다",
        "expected": "Negative",
    },
    {
        "text": "주가가 계속 빠지고 떨어진다",
        "expected": "Negative",
    },
]


def main():

    print("\nKOREAN SENTIMENT VALIDATION")
    print("=" * 65)

    correct = 0

    for index, case in enumerate(TEST_CASES, start=1):

        result = analyze_sentiment(case["text"])

        actual = result["sentiment_label"]
        expected = case["expected"]

        passed = actual == expected

        if passed:
            correct += 1

        print(f"\nTest {index}")
        print("Text:", case["text"])
        print("Expected:", expected)
        print("Predicted:", actual)
        print("Score:", result["sentiment_score"])
        print("Result:", "PASS" if passed else "FAIL")

    accuracy = correct / len(TEST_CASES) * 100

    print("\nVALIDATION SUMMARY")
    print("-" * 65)
    print("Total tests:", len(TEST_CASES))
    print("Correct:", correct)
    print("Incorrect:", len(TEST_CASES) - correct)
    print(f"Accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    main()
