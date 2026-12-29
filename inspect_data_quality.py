
import os
import pandas as pd
import numpy as np

datasets = {
    "CICIDS2017": r"D:\ResCre\MachineLearningCSV",
    "CICIDS2018": r"D:\ResCre\cicids2018",
    "CICDDoS2019_01-12": r"D:\ResCre\CSV-01-12",
    "CICDDoS2019_03-11": r"D:\ResCre\CSV-03-11"
}

output_file = "data_quality_report.txt"

with open(output_file, "w", encoding="utf-8") as report:

    for dataset_name, folder in datasets.items():

        report.write("\n" + "=" * 70 + "\n")
        report.write("DATASET: " + dataset_name + "\n")
        report.write("=" * 70 + "\n")

        for root, dirs, files in os.walk(folder):

            for file in files:

                if not file.lower().endswith(".csv"):
                    continue

                path = os.path.join(root, file)

                report.write("\n\nFILE: " + file + "\n")

                try:
                    df = pd.read_csv(
                        path,
                        nrows=50000,
                        low_memory=False
                    )

                    report.write(
                        "Rows inspected: " + str(len(df)) + "\n"
                    )

                    report.write(
                        "Columns: " + str(len(df.columns)) + "\n"
                    )

                    report.write("\nDATA TYPES:\n")
                    report.write(
                        df.dtypes.to_string() + "\n"
                    )

                    report.write("\nMISSING VALUES:\n")
                    report.write(
                        df.isnull().sum().to_string() + "\n"
                    )

                    numeric_df = df.select_dtypes(
                        include=np.number
                    )

                    report.write("\nINFINITE VALUES:\n")

                    infinite_counts = np.isinf(
                        numeric_df
                    ).sum()

                    report.write(
                        infinite_counts.to_string() + "\n"
                    )

                    if "Label" in df.columns:

                        report.write("\nLABEL DISTRIBUTION:\n")

                        report.write(
                            df["Label"].value_counts(
                                dropna=False
                            ).to_string() + "\n"
                        )

                    report.write("\nDUPLICATE COLUMN NAMES:\n")

                    duplicates = df.columns[
                        df.columns.duplicated()
                    ].tolist()

                    report.write(
                        str(duplicates) + "\n"
                    )

                except Exception as e:

                    report.write(
                        "ERROR: " + str(e) + "\n"
                    )

print("Data quality inspection completed.")
print("Check data_quality_report.txt")
