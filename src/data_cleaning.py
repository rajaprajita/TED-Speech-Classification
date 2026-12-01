
import pandas as pd
import re
from pathlib import Path

# Step 1: Locate project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Step 2: Define file paths
INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "ted_speech_starter_dataset.csv"

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "ted_speeches_cleaned.csv"

# Step 3: Load dataset
df = pd.read_csv(INPUT_PATH)

print("Original Dataset Shape:", df.shape)

# Step 4: Check missing values
print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# Step 5: Remove rows with missing transcript or category
df = df.dropna(subset=["transcript", "category"])

# Step 6: Remove duplicate speeches
df = df.drop_duplicates(subset=["transcript"])

# Step 7: Clean transcript text
def clean_text(text):

    # Convert text to lowercase
    text = text.lower()

    # Remove extra spaces and line breaks
    text = re.sub(r"\s+", " ", text)

    # Remove spaces from beginning and end
    text = text.strip()

    return text

# Step 8: Create cleaned transcript column
df["cleaned_transcript"] = df["transcript"].apply(clean_text)

# Step 9: Check missing values after cleaning
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# Step 10: Display cleaned dataset information
print("\nCleaned Dataset Shape:", df.shape)

print("\nFirst 5 Cleaned Transcripts:")
print(df[["title", "cleaned_transcript", "category"]].head())

# Step 11: Save cleaned dataset
df.to_csv(OUTPUT_PATH, index=False)

print("\nCleaned dataset saved successfully!")
print("Saved at:", OUTPUT_PATH)
