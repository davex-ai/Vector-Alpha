# import joblib
#
# model = joblib.load('vector_alpha_lr_model.pkl')

import os
import kagglehub

os.environ['KAGGLE_USERNAME'] = 'davex101'
os.environ['KAGGLE_KEY'] = 'KGAT_5d2f1a6609a38da989d396a55a2b6e67'

try:
    print("Authenticating...")
    kagglehub.login()

    print("Starting download (this may take a few minutes for 6GB)...")
    # Download the competition files
    path = kagglehub.competition_download('ieee-fraud-detection')

    print("\nSuccess! Files downloaded to:", path)
    print("Files in directory:", os.listdir(path))

except Exception as e:
    print(f"\nAn error occurred: {e}")
