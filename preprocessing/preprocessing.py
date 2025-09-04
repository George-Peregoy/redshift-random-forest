import pandas as pd
import os

def processing():
    """
    Processes the raw stellar classification dataset for machine learning.

    Steps
    -----
    1. Import data.
    2. Drop meta-data features.
    3. Map categorical data ordinally.
    4. Shuffle dataset using fixed random state (77).
    5. Split data into training, validation, and tesing datasets (70 15 15).
    6. Export data.
    """
    
    # import data
    import_path = "../data/raw_data/star_classification.csv"
    os.makedirs(os.path.dirname(import_path), exist_ok=True)
    
    try:
        df = pd.read_csv(import_path)
    except FileNotFoundError:
        print(f"file not found: {import_path}")

    # drop ID features / meta data 
    ID_columns = ["obj_ID", "run_ID", "rerun_ID", "field_ID", "cam_col", "spec_obj_ID", "plate", "MJD", "fiber_ID", "alpha", "delta"]
    df = df.drop(columns=ID_columns)
    
    # map categorical data 
    df["class"] = df["class"].map({"STAR" : 0, "GALAXY" : 1, "QSO" : 2})

    # shuffle data
    df = df.sample(frac= 1, random_state= 77).reset_index(drop=True)

    # split data into training, validation, and testing datasets
    df_train = df[:int(len(df) * 0.7)].copy()
    df_val = df[int(len(df) * 0.7):int(len(df) * 0.85)]
    df_test = df[int(len(df) * 0.85):]

    # export data
    export_dir = "../data/processed_data"
    os.makedirs(export_dir, exist_ok=True)

    df_train.to_csv(f"{export_dir}/training_data.csv", index=False)
    df_val.to_csv(f"{export_dir}/validation_data.csv", index=False)
    df_test.to_csv(f"{export_dir}/testing_data.csv", index=False)
        
if __name__=="__main__":
    processing()