# FedShield - `data/` folder guide

## What each folder contains

| Folder | Contents | Created by |
|---|---|---|
| `data/raw/cicids2017/` | The ORIGINAL CICIDS2017 CSV files you download. Never edit them. | You (manual download) |
| `data/sample/` | **Synthetic** test data, e.g. `synthetic_traffic.csv`. | `scripts/generate_sample_data.py` |
| `data/processed/` | Cleaned CICIDS2017 CSV (`*_prepared.csv`), `global_test.csv` (server-side evaluation set) and `dataset_metadata.json` (counts only). | `prepare_dataset.py`, `dataset_manager.py build` |
| `data/clients/college_a/`, `college_b/`, `org_c/` | Each organization's PRIVATE `train.csv` and `test.csv`. | `dataset_manager.py build` |

Generated data files are ignored by Git (see `.gitignore`).

## Synthetic data vs. real data

| | Synthetic (`data/sample/`) | CICIDS2017 (real) |
|---|---|---|
| Origin | Random numbers from rules written for this project | Network traffic captured in a lab testbed with executed attacks |
| Purpose | Test that the software runs end to end | Train and evaluate the actual models |
| Labels | `BENIGN` / `ATTACK` | `BENIGN` plus many attack names (DoS, DDoS, PortScan, ...) |
| Realism | Rough shapes only; NOT real measurements, NOT real cyberattacks | Real captured flows (with the known limitations of any lab dataset) |

**Never report results from synthetic data as real detection performance.** Use it only to check that the pipeline works. Results for your report must come from CICIDS2017.

## 1. Generate synthetic sample data

From the `FedShield` folder (virtual environment active):

```powershell
python scripts\generate_sample_data.py
python scripts\generate_sample_data.py --rows 10000 --attack-percent 25 --seed 7
```

Output: `data\sample\synthetic_traffic.csv` (label values `BENIGN` / `ATTACK`).
The same seed always produces the same file.

## 2. Download CICIDS2017

CICIDS2017 is published by the Canadian Institute for Cybersecurity (University of New Brunswick). Open the official dataset page, **https://www.unb.ca/cic/datasets/ids-2017.html**, and follow its download instructions. The page may ask for some details. Download the **CSV** package (the "MachineLearningCSV" style files: 8 CSV files, one per capture session, about 2.8 million flow records in total). File names may differ slightly; do not rename them.

Please cite the dataset in your report: Sharafaldin, Lashkari and Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018.

Place the CSV files in:

```
FedShield\data\raw\cicids2017\
```

Tip: the Monday file contains only benign traffic. FedShield needs both classes, so use several files.

## 3. Prepare CICIDS2017

```powershell
python scripts\prepare_dataset.py --input data\raw\cicids2017\Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

This reads the file, cleans it, converts labels (`BENIGN` -> 0, every recognised attack -> 1), prints the class distribution before and after cleaning, and saves `data\processed\Friday-WorkingHours-Afternoon-DDos.pcap_ISCX_prepared.csv`.

On a PC with limited RAM (the full set is about 2.8 million rows) add `--max-rows 200000`; the BENIGN/ATTACK ratio is kept.

## 4. Build the three organization datasets

```powershell
python -m backend.dataset_manager build --input data\processed\Friday-WorkingHours-Afternoon-DDos.pcap_ISCX_prepared.csv --source-name cicids2017
python -m backend.dataset_manager build --input data\sample\synthetic_traffic.csv --strategy iid
```

Steps performed, in this order:

1. Clean the full dataset (invalid rows, duplicates).
2. Split into train and test (stratified, fixed seed).
3. Fit ONE preprocessor (feature order + scaler) on the **training** part only and save it in `models\preprocessing\`.
4. Distribute train and test data to College A, College B and Organization C.
5. Save each organization's files in its own folder; save the global test set and counts-only metadata.

### Distribution strategies

* `iid` (also `balanced`): every organization receives the same mix of benign and attack records and a similar number of rows.
* `non_iid` (default): organizations receive different class mixes. With the default shares College A gets few attack records, College B gets most of them and Organization C is in between. This is closer to reality, because organizations face different threats.

All distributions use a fixed seed, so repeating the command gives the same result.

## Why raw client data stays local

Federated learning exists so that organizations can build a shared detector without handing over their network logs. Therefore:

* Each organization's `train.csv` / `test.csv` lives only in its own folder.
* The federated server never receives those rows. It receives only model weights, sample counts and metrics.
* No pooled training file is saved. The only central data file is `global_test.csv`, which is used purely to evaluate the global model.
* The shared preprocessor stores statistics (feature order, means, standard deviations), not records.

**Simulation limitation:** the scaler statistics are computed on the pooled training data inside this one program. A real deployment would need a privacy-preserving way to obtain them. Mention this in your project report.