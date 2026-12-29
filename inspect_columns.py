
import os
import csv

BASE = r"D:\ResCre\ddos-research-credit\ddos-research-credit\data\raw"

datasets = {
    "CICIDS2017": os.path.join(BASE, "cicids2017"),
    "CICIDS2018": os.path.join(BASE, "cicids2018"),
    "CICDDoS2019": os.path.join(BASE, "cicddos2019")
}

for dataset_name, folder in datasets.items():

    print("\n" + "=" * 70)
    print("DATASET:", dataset_name)
    print("=" * 70)

    if not os.path.exists(folder):
        print("Folder not found:", folder)
        continue

    for root, dirs, files in os.walk(folder):
        for filename in files:

            if filename.lower().endswith(".csv"):
                filepath = os.path.join(root, filename)

                try:
                    with open(filepath, "r", encoding="utf-8-sig",
                              errors="replace", newline="") as file:

                        reader = csv.reader(file)
                        columns = next(reader)

                    print("\nFile:", os.path.relpath(filepath, folder))
                    print("Number of columns:", len(columns))

                    for i, column in enumerate(columns, start=1):
                        print(i, repr(column.strip()))

                except Exception as e:
                    print("Error:", filename, e)
