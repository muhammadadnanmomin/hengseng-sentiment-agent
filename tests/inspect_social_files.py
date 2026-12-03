
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def main():

    print("\nSOCIAL DATA INVENTORY")
    print("=" * 60)

    if not RAW_DIR.exists():
        print("Raw data directory does not exist.")
        return

    files = sorted(RAW_DIR.glob("*.json"))

    for file in files:

        print(f"\nFILE: {file.name}")

        try:
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, list):
                print("Records:", len(data))

                if data:
                    print("First record fields:")

                    if isinstance(data[0], dict):
                        print(list(data[0].keys()))

            elif isinstance(data, dict):
                print("Top-level fields:", list(data.keys()))

                for key, value in data.items():
                    if isinstance(value, list):
                        print(f"{key}: {len(value)} records")

        except Exception as error:
            print("Could not inspect:", error)


if __name__ == "__main__":
    main()
