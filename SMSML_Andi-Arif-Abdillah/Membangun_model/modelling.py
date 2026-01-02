import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import dagshub
import matplotlib.pyplot as plt
import os

# --- KONFIGURASI PENTING ---
# Username harus SAMA PERSIS dengan yang muncul di log "Accessing as ..."
DAGSHUB_USERNAME = 'andiarifabc'  
REPO_NAME = 'Eksperimen_SML_AndiArif'

# INIT DAGSHUB
print(f"Menghubungkan ke DagsHub sebagai: {DAGSHUB_USERNAME}...")
dagshub.init(repo_owner=DAGSHUB_USERNAME, repo_name=REPO_NAME, mlflow=True)

def load_data_robust():
    """Fungsi untuk load data dengan backup plan jika server Sklearn error"""
    try:
        print("Mencoba download dari Scikit-Learn...")
        from sklearn.datasets import fetch_california_housing
        data = fetch_california_housing(as_frame=True)
        return data.data, data.target
    except Exception as e:
        print(f"Gagal download standar: {e}")
        print("Mencoba download dari Backup Google...")
        
        url = "https://download.mlcc.google.com/mledu-datasets/california_housing_train.csv"
        df_temp = pd.read_csv(url)
        
        y = df_temp['median_house_value']
        X = df_temp.drop(columns=['median_house_value'])
        
        mapping = {
            'longitude': 'Longitude',
            'latitude': 'Latitude',
            'housing_median_age': 'HouseAge',
            'total_rooms': 'AveRooms',
            'total_bedrooms': 'AveBedrms',
            'population': 'Population',
            'households': 'AveOccup',
            'median_income': 'MedInc'
        }
        X.rename(columns=mapping, inplace=True)
        
        return X, y

def main():
    # Gunakan try-except untuk handling pembuatan eksperimen
    experiment_name = "California_Housing_Andi"
    try:
        print(f"Mengatur eksperimen: {experiment_name}")
        mlflow.set_experiment(experiment_name)
    except Exception as e:
        print(f"Info: Eksperimen belum ada atau koneksi lambat. Mencoba membuat manual...")
        try:
            mlflow.create_experiment(experiment_name)
            mlflow.set_experiment(experiment_name)
        except:
            print("Gagal set eksperimen spesifik, menggunakan eksperimen Default.")
    
    # Load Data
    X, y = load_data_robust()
    
    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Mulai Tracking ke MLflow...")
    with mlflow.start_run():
        # ARTIFACT 1: Text Info
        with open("info_data.txt", "w") as f:
            f.write(f"Train Size: {len(X_train)}\nTest Size: {len(X_test)}")
        mlflow.log_artifact("info_data.txt")
        
        # Tuning
        print("Sedang melakukan Hyperparameter Tuning...")
        rf = RandomForestRegressor(random_state=42)
        params = {'n_estimators': [10, 20], 'max_depth': [5, 10]}
        grid = GridSearchCV(rf, params, cv=2)
        grid.fit(X_train, y_train)
        
        best = grid.best_estimator_
        mlflow.log_params(grid.best_params_)
        
        preds = best.predict(X_test)
        mse = mean_squared_error(y_test, preds)
        mlflow.log_metric("mse", mse)
        print(f"MSE: {mse}")
        
        # ARTIFACT 2: Plot
        plt.figure()
        plt.scatter(y_test, preds, alpha=0.5)
        plt.xlabel("Actual")
        plt.ylabel("Pred")
        plt.title("Actual vs Prediction")
        plt.savefig("pred_plot.png")
        mlflow.log_artifact("pred_plot.png")
        
        mlflow.sklearn.log_model(best, "model")
        print("\n[SUKSES] Training Selesai! Silakan cek DagsHub Anda.")

if __name__ == "__main__":
    main()