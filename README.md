Dataset: Lending Club 2007-2011 from Kaggle (https://www.kaggle.com/datasets/imsparsh/lending-club-loan-dataset-2007-2011). Put loan.csv in this folder.
Run: pip install -r requirements.txt, then python clean_data.py, then each task file.
I removed "Current" loans and kept only columns known on the application day, to avoid leakage.
Best model: tuned XGBoost (test ROC-AUC 0.705, recall 0.733 with threshold 0.13).