import pandas as pd
from pathlib import Path

folder = Path("collected")
files = list(folder.glob("*_landmarks.csv"))

dataframes = []

for file in files:
    if file.stat().st_size == 0:
        print(f"Skipping empty file: {file.name}")
        continue

    df = pd.read_csv(file)

    if df.empty:
        print(f"Skipping empty dataset: {file.name}")
        continue

    print(f"{file.name}: {len(df)} rows")
    dataframes.append(df)

if not dataframes:
    raise ValueError("No participant data found!")

combined = pd.concat(dataframes, ignore_index=True)

# Backup existing master dataset
master = Path("data/landmarks.csv")

if master.exists():
    backup = Path("data/landmarks_backup.csv")
    counter = 1

    while backup.exists():
        backup = Path(f"data/landmarks_backup_{counter}.csv")
        counter += 1

    master.rename(backup)
    print("Previous dataset backed up to:", backup)

combined.to_csv(master, index=False)

print("\nCombined dataset saved!")
print("Total rows:", len(combined))
print("\nParticipants:")
print(combined["person"].value_counts())
print("\nSigns:")
print(combined["sign"].value_counts())