# Author: Lamar (team member)
# 1.4
# Text Preprocessing
# ============================================================
def preprocess_text(text):
    if not isinstance(text, str): return ""
    text = html.unescape(text)                 # Convert HTML entities
    text = re.sub(r"<[^>]+>", " ", text)       # remove HTML tags
    text = re.sub(r"[^\x00-\x7F]+", " ", text) # remove emoji
    text = text.lower()                          # lowercase
    text = re.sub(r"\s+", " ", text).strip()    # normalize whitespace
    return text

# Apply preprocessing to each review
df["clean_text"] = df["review_text"].apply(preprocess_text)

# Remove rows that became empty after cleaning
df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

print(f"After cleaning: {len(df):,} rows ready")

# 1.5
# Split Data and Save CSV Files
# ============================================================

# Step 1: Separate test set (15%)
train_val_df, test_df = train_test_split(
    df[["clean_text", "label"]],
    test_size=0.15,
    stratify=df["label"],  # Preserve class distribution
    random_state=42
)

# Step 2: Split the remaining data into training (70%) and validation (15% of total)
# 15% of total ≈ 17.6% of train_val_df
train_df, val_df = train_test_split(
    train_val_df,
    test_size=0.176,
    stratify=train_val_df["label"],
    random_state=42
)

# Save Cleaned Datasets
train_df.reset_index(drop=True).to_csv("train_clean.csv", index=False)
val_df.reset_index(drop=True).to_csv("val_clean.csv",   index=False)
test_df.reset_index(drop=True).to_csv("test_clean.csv",  index=False)

# Verification Summary
total = len(df)
print(f"Total  : {total:,} (100%)")
print(f"Train  : {len(train_df):,} ({len(train_df)/total*100:.0f}%)")
print(f"Val    : {len(val_df):,}  ({len(val_df)/total*100:.0f}%)")
print(f"Test   : {len(test_df):,}  ({len(test_df)/total*100:.0f}%)")
print("✅ train_clean.csv | val_clean.csv | test_clean.csv are ready!")

