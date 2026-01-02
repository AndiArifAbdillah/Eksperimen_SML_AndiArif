import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import dagshub
import matplotlib.pyplot as plt
import os

# INIT DAGSHUB
dagshub.init(repo_owner='AndiArifAbdillah', repo_name='Eksperimen_SML_AndiArif', mlflow=True)

def main():
    mlflow.set_experiment("California_Housing_Andi")
    
    # Load Data 
    from sklearn.datasets import fetch_california_housing
    data = fetch_california_housing(as_frame=True)
    X, y = data.data, data.target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    with mlflow.start_run():
        # ARTIFACT 1: Text Info
        with open("info_data.txt", "w") as f:
            f.write(f"Train Size: {len(X_train)}\nTest Size: {len(X_test)}")
        mlflow.log_artifact("info_data.txt")
        
        # Tuning
        rf = RandomForestRegressor(random_state=42)
        params = {'n_estimators': [10, 20], 'max_depth': [5, 10]}
        grid = GridSearchCV(rf, params, cv=2)
        grid.fit(X_train, y_train)
        
        best = grid.best_estimator_
        mlflow.log_params(grid.best_params_)
        
        preds = best.predict(X_test)
        mlflow.log_metric("mse", mean_squared_error(y_test, preds))
        
        # ARTIFACT 2: Plot
        plt.scatter(y_test, preds, alpha=0.5)
        plt.xlabel("Actual")
        plt.ylabel("Pred")
        plt.savefig("pred_plot.png")
        mlflow.log_artifact("pred_plot.png")
        
        mlflow.sklearn.log_model(best, "model")
        print("Training Selesai. Cek DagsHub.")

if __name__ == "__main__":
    main()
