import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
import os

def load_data():
    print("Loading Data...")
    return fetch_california_housing(as_frame=True).frame

def preprocess(df):
    print("Preprocessing...")
    df.dropna(inplace=True)
    X = df.drop(columns=['MedHouseVal'])
    y = df['MedHouseVal']
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    df_clean = pd.concat([X_scaled, y.reset_index(drop=True)], axis=1)
    return df_clean

def save_data(df):
    os.makedirs('namadataset_preprocessing', exist_ok=True)
    df.to_csv('namadataset_preprocessing/clean_data.csv', index=False)
    print("Data saved.")

if __name__ == "__main__":
    df = load_data()
    df_clean = preprocess(df)
    save_data(df_clean)
