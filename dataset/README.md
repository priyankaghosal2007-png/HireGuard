# Dataset Setup Instructions

HireGuard uses the **Real or Fake? Fake Job Posting Prediction** dataset (EMSCAD / Kaggle, ~17,880 job postings).

## Option 1: Download from Kaggle
1. Visit the Kaggle dataset page:
   https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
2. Download `fake_job_postings.csv`.
3. Place the file at:
   `dataset/fake_job_postings.csv`

## Option 2: Download via Kaggle CLI
```bash
pip install kaggle
kaggle datasets download -d shivamb/real-or-fake-fake-jobposting-prediction -p dataset --unzip
```

## Verify & Train
Once `dataset/fake_job_postings.csv` is in place, run:
```bash
python train_model.py
```

If the dataset is not present, HireGuard automatically runs in **Demo Mode** (clearly labeled in the UI) using transparent rule-based risk heuristics until the ML model is trained.
