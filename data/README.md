# Data

Raw CSVs are never committed or zipped. Keep them outside any submission.

| Dataset | Source | Local folder |
|---|---|---|
| CICIDS2017 | UNB IDS 2017, MachineLearningCSV.zip (Download button on the UNB page) | raw/cicids2017/ |
| CSE-CIC-IDS2018 | Public AWS S3 bucket `cse-cic-ids2018`, region `ca-central-1`, no account needed | raw/cicids2018/ |
| CICDDoS2019 | UNB DDoS 2019 CSVs. Already on your laptop as CSV-01-12 and CSV-03-11 | raw/cicddos2019/01-12/ and 03-11/ |

## CSE-CIC-IDS2018: download steps (run on your laptop)

The UNB page gives the command `aws s3 sync --no-sign-request --region <region> s3://cse-cic-ids2018/ <dest>`. The AWS registry confirms the bucket is public and in `ca-central-1`. It does not list the folder names, so list the bucket first.

Never sync the bucket root (`s3://cse-cic-ids2018/`) without choosing a folder. The root holds raw captures and logs, and it is very large.

PowerShell:

```
winget install -e --id Amazon.AWSCLI
aws s3 ls --no-sign-request --region ca-central-1 s3://cse-cic-ids2018/
aws s3 ls --no-sign-request --region ca-central-1 --recursive --human-readable --summarize "s3://cse-cic-ids2018/<folder>/"
aws s3 sync --dryrun --no-sign-request --region ca-central-1 "s3://cse-cic-ids2018/<folder>/" "D:\ResCre\cicids2018"
aws s3 sync --no-sign-request --region ca-central-1 "s3://cse-cic-ids2018/<folder>/" "D:\ResCre\cicids2018"
```

- Replace `<folder>` with the folder name from the first listing. The earlier reply used "Processed Traffic Data for ML Algorithms". Confirm that name in the listing before using it.
- If the listing shows both raw per-machine CSVs and a processed ML folder, use the processed one. Its files already carry labels.
- Check the free space on D: against the summary total before the real sync.
- `sync` skips files already downloaded, so an interrupted download can be restarted with the same command.
- Before the first load, check the 2018 files for repeated header lines inside a file, and for column and label names that differ from 2017.
