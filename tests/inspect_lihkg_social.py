
import pandas as pd

FILE = "data/processed/lihkg_social_clean.csv"

df = pd.read_csv(FILE)

print("=" * 60)
print("LIHKG SOCIAL DATA REVIEW")
print("=" * 60)

print("\n1. POST TYPE DISTRIBUTION")
print(df["post_type"].value_counts().to_string())

print("\n2. EXPLICIT ALIBABA MENTIONS")
print(df["explicit_target_mention"].value_counts().to_string())

print("\n3. ENGAGEMENT SUMMARY")
print(df[["likes", "dislikes", "total_engagement"]].sum().to_string())

print("\n4. POSTS WITH EXPLICIT ALIBABA MENTIONS")
for _, row in df[df["explicit_target_mention"] == True].iterrows():
    print("\nAuthor:", row["author"])
    print("Post type:", row["post_type"])
    print("Likes:", row["likes"])
    print("Text:", str(row["text"])[:300])

print("\n5. GENERAL DISCUSSION (NO EXPLICIT ALIBABA KEYWORD)")
for _, row in df[df["explicit_target_mention"] == False].iterrows():
    print("\nAuthor:", row["author"])
    print("Text:", str(row["text"])[:200])

print("\n6. DATA LIMITATIONS")
print("Unique threads:", df["thread_id"].nunique())
print("Missing follower counts:", df["follower_count"].isna().sum())
print("Missing views:", df["views"].isna().sum())
print("Missing reposts:", df["reposts"].isna().sum())

print("\nReview complete.")
