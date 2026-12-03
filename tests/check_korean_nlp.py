
import importlib.util
import sys

print("\nKOREAN NLP ENVIRONMENT CHECK")
print("=" * 55)

packages = [
    "transformers",
    "torch",
    "sentencepiece",
    "kiwipiepy",
    "konlpy",
]

for package in packages:
    available = importlib.util.find_spec(package) is not None

    print(
        f"{package:<20}",
        "AVAILABLE" if available else "NOT INSTALLED"
    )

print("\nPYTHON VERSION")
print(sys.version)

print("\nENVIRONMENT CHECK COMPLETE")
