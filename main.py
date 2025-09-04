import numpy as np
import pandas as pd
from model.random_forest_regression import DecisionTree, RandomForest

def main():
    """
    Trains and test DecisionTree and RandomForest.

    Steps
    -----
    1. Import data.
    2. Convert DataFrames to numpy arrays.
    3. Fit decision tree.
    4. Test decision tree.
    5. Fit random forest.
    6. Test random forest.
    """

    # import data
    try:
        df_train = pd.read_csv("data/processed_data/training_data.csv")
        df_val = pd.read_csv("data/processed_data/validation_data.csv")
        df_test = pd.read_csv("data/processed_data/testing_data.csv")

    except FileNotFoundError:
        print(f"Preprocessing must be run before main")
        return

    y_train = df_train["redshift"].to_numpy()
    X_train = df_train.drop(columns=["redshift"]).to_numpy()
    y_val = df_val["redshift"].to_numpy()
    X_val = df_val.drop(columns=["redshift"]).to_numpy()
    y_test = df_test["redshift"].to_numpy()
    X_test = df_test.drop(columns=["redshift"]).to_numpy()

    # DecisionTree
    tree = DecisionTree(max_depth = 8, min_samples_split = 10, min_samples_leaf = 100)
    tree.fit(X_train, y_train)
    
    val_predictions = tree.predict(X_val) 
    test_predictions = tree.predict(X_test)
    
    tree_val_loss = np.sqrt(tree.loss_MSE(val_predictions, y_val))
    tree_test_loss = np.sqrt(tree.loss_MSE(test_predictions, y_test))

    print(f"Decision tree validation RMSE loss: {tree_val_loss:.4f}")
    print(f"Decision tree testing RMSE loss: {tree_test_loss:.4f}")

    # RandomForest
    forest = RandomForest(n_estimators = 5, max_depth = 8, min_samples_split = 10, min_samples_leaf = 100)
    forest.fit(X_train, y_train)

    val_predictions_2 = forest.predict(X_val)
    test_predictions_2 = forest.predict(X_test)

    forest_val_loss = np.sqrt(tree.loss_MSE(val_predictions_2, y_val))
    forest_test_loss = np.sqrt(tree.loss_MSE(test_predictions_2, y_test))

    print(f"Random forest validation RMSE loss: {forest_val_loss:.4f}")
    print(f"Random forest testing RMSE loss: {forest_test_loss:.4f}")
    
if __name__=="__main__":
    main()