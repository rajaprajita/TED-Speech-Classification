
import pandas as pd
from pathlib import Path


def collect_data():
    """
    Load the TED speech dataset from the raw data directory.
    """

    project_root = Path(__file__).resolve().parent.parent

    dataset_path = (
        project_root
        / "data"
        / "raw"
        / "ted_speech_starter_dataset.csv"
    )

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    df = pd.read_csv(dataset_path)

    print("TED dataset collected successfully!")
    print(f"Total records: {len(df)}")
    print(df.head())

    return df


if __name__ == "__main__":
    collect_data()
