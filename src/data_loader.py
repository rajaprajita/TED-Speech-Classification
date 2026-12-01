
import pandas as pd
from pathlib import Path

# Step 1: Get the project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Step 2: Locate the dataset
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "ted_speech_starter_dataset.csv"

# Step 3: Load the CSV dataset
df = pd.read_csv(DATASET_PATH)

# Step 4: Display the first five records
print("\n========== TED SPEECH DATASET ==========")
print("\nFirst 5 Records:")
print(df.head())

# Step 5: Display dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Step 6: Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# Step 7: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 8: Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Step 9: Display category distribution
print("\nCategory Distribution:")
print(df["category"].value_counts())

print("\nDataset loaded successfully!")
