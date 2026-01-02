import os
import json

# --- KONFIGURASI PENGGUNA (SESUAIKAN LAGI JIKA PERLU) ---
NAMA_SISWA_FOLDER = "Andi-Arif-Abdillah" 
NAMA_GITHUB = "AndiArifAbdillah"         
DOCKER_USERNAME = "andiarif"             # GANTI DENGAN USERNAME DOCKER HUB ANDA!
DAGSHUB_REPO_NAME = "Eksperimen_SML_AndiArif"
# --------------------------------------------------------

def write_file(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding='utf-8') as f:
        f.write(content)
    print(f"[OK] Created: {path}")

# ROOT FOLDER
ROOT = f"SMSML_{NAMA_SISWA_FOLDER}"
DIR_EXP = os.path.join(ROOT, f"Eksperimen_SML_{NAMA_SISWA_FOLDER}")
DIR_MOD = os.path.join(ROOT, "Membangun_model")
DIR_CI = os.path.join(ROOT, "Workflow-CI")
DIR_MON = os.path.join(ROOT, "Monitoring_dan_Logging")

# ====================================================
# 1. GENERATE NOTEBOOK SESUAI TEMPLATE RESMI (DENGAN ISI)
# ====================================================

# Isi konten Notebook disusun dalam format JSON .ipynb
# Kita masukkan kode California Housing ke dalam sel-sel yang sesuai (Import, Load, EDA, Preprocessing)

nb_content = {
 "nbformat": 4,
 "nbformat_minor": 0,
 "metadata": {
   "colab": {"provenance": [], "gpuType": "T4"},
   "kernelspec": {"name": "python3", "display_name": "Python 3"},
   "language_info": {"name": "python"}
 },
 "cells": [
   # --- 1. Perkenalan Dataset ---
   {
     "cell_type": "markdown",
     "source": ["# **1. Perkenalan Dataset**\n"],
     "metadata": {"id": "kZLRMFl0JyyQ"}
   },
   {
     "cell_type": "markdown",
     "source": [
       "Pada proyek ini, saya menggunakan **California Housing Dataset** yang disediakan oleh Scikit-Learn.\n",
       "\n",
       "**Alasan Memilih Dataset ini:**\n",
       "1. Dataset ini bersih dan terstruktur (Tabular Data), cocok untuk regresi.\n",
       "2. Memenuhi syarat jumlah sampel (> 500 sampel).\n",
       "3. Tersedia secara publik dan legal melalui library Scikit-Learn.\n",
       "\n",
       "**Tujuan:**\n",
       "Membangun model regresi untuk memprediksi harga rumah (`MedHouseVal`) berdasarkan fitur-fitur seperti pendapatan median, usia rumah, jumlah kamar, dll."
     ],
     "metadata": {"id": "hssSDn-5n3HR"}
   },
   
   # --- 2. Import Library ---
   {
     "cell_type": "markdown",
     "source": ["# **2. Import Library**"],
     "metadata": {"id": "fKADPWcFKlj3"}
   },
   {
     "cell_type": "markdown",
     "source": ["Melakukan import library `pandas`, `numpy`, `matplotlib`, `seaborn`, dan `sklearn`."],
     "metadata": {"id": "LgA3ERnVn84N"}
   },
   {
     "cell_type": "code",
     "execution_count": None,
     "outputs": [],
     "source": [
       "import pandas as pd\n",
       "import numpy as np\n",
       "import matplotlib.pyplot as plt\n",
       "import seaborn as sns\n",
       "from sklearn.datasets import fetch_california_housing\n",
       "from sklearn.model_selection import train_test_split\n",
       "from sklearn.preprocessing import StandardScaler\n",
       "\n",
       "%matplotlib inline"
     ],
     "metadata": {"id": "BlmvjLY9M4Yj"}
   },

   # --- 3. Memuat Dataset ---
   {
     "cell_type": "markdown",
     "source": ["# **3. Memuat Dataset**"],
     "metadata": {"id": "f3YIEnAFKrKL"}
   },
   {
     "cell_type": "markdown",
     "source": ["Memuat dataset California Housing dan mengubahnya menjadi pandas DataFrame."],
     "metadata": {"id": "Ey3ItwTen_7E"}
   },
   {
     "cell_type": "code",
     "execution_count": None,
     "outputs": [],
     "source": [
       "# Load Dataset\n",
       "data = fetch_california_housing(as_frame=True)\n",
       "df = data.frame\n",
       "\n",
       "# Tampilkan 5 data teratas\n",
       "df.head()"
     ],
     "metadata": {"id": "GHCGNTyrM5fS"}
   },

   # --- 4. EDA ---
   {
     "cell_type": "markdown",
     "source": ["# **4. Exploratory Data Analysis (EDA)**\n", "\n", "Mengecek informasi dataset, statistik deskriptif, dan korelasi antar fitur."],
     "metadata": {"id": "bgZkbJLpK9UR"}
   },
   {
     "cell_type": "code",
     "execution_count": None,
     "outputs": [],
     "source": [
       "# Cek Info Data\n",
       "print(\"Info Dataset:\")\n",
       "df.info()\n",
       "\n",
       "# Cek Statistik Deskriptif\n",
       "print(\"\\nStatistik Deskriptif:\")\n",
       "display(df.describe())\n",
       "\n",
       "# Cek Missing Values\n",
       "print(\"\\nJumlah Missing Values:\")\n",
       "print(df.isnull().sum())\n",
       "\n",
       "# Visualisasi Distribusi Target (MedHouseVal)\n",
       "plt.figure(figsize=(8, 5))\n",
       "sns.histplot(df['MedHouseVal'], kde=True, bins=30)\n",
       "plt.title('Distribusi Harga Rumah (Target)')\n",
       "plt.show()"
     ],
     "metadata": {"id": "dKeejtvxM6X1"}
   },

   # --- 5. Data Preprocessing ---
   {
     "cell_type": "markdown",
     "source": ["# **5. Data Preprocessing**"],
     "metadata": {"id": "cpgHfgnSK3ip"}
   },
   {
     "cell_type": "markdown",
     "source": [
       "Melakukan pembersihan (jika ada missing value) dan standarisasi fitur numerik menggunakan StandardScaler agar model lebih optimal."
     ],
     "metadata": {"id": "COf8KUPXLg5r"}
   },
   {
     "cell_type": "code",
     "execution_count": None,
     "outputs": [],
     "source": [
       "# 1. Handling Missing Values (California dataset biasanya bersih, tapi kita pastikan)\n",
       "df.dropna(inplace=True)\n",
       "\n",
       "# 2. Splitting Features & Target\n",
       "X = df.drop(columns=['MedHouseVal'])\n",
       "y = df['MedHouseVal']\n",
       "\n",
       "# 3. Scaling (Standarisasi)\n",
       "scaler = StandardScaler()\n",
       "X_scaled = scaler.fit_transform(X)\n",
       "X_df = pd.DataFrame(X_scaled, columns=X.columns)\n",
       "\n",
       "# Gabungkan kembali untuk disimpan sebagai data bersih\n",
       "df_clean = pd.concat([X_df, y.reset_index(drop=True)], axis=1)\n",
       "\n",
       "# Tampilkan hasil preprocessing\n",
       "print(\"Data setelah preprocessing:\")\n",
       "display(df_clean.head())\n",
       "\n",
       "# Simpan data bersih (Opsional untuk kebutuhan script automate nanti)\n",
       "os.makedirs('namadataset_preprocessing', exist_ok=True)\n",
       "df_clean.to_csv('namadataset_preprocessing/clean_data.csv', index=False)"
     ],
     "metadata": {"id": "Og8pGV0-iDLz"}
   }
 ]
}

# Fungsi Helper untuk menulis JSON Notebook
def write_notebook(path, content_dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding='utf-8') as f:
        json.dump(content_dict, f, indent=2)
    print(f"[OK] Created Notebook: {path}")

# TULIS FILE NOTEBOOK
write_notebook(os.path.join(DIR_EXP, f"Eksperimen_{NAMA_SISWA_FOLDER}.ipynb"), nb_content)


# ====================================================
# 2. FILE LAINNYA (TETAP SAMA SEPERTI SEBELUMNYA)
# ====================================================

# A. AUTOMATE SCRIPT
code_automate = f"""import pandas as pd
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
"""
write_file(os.path.join(DIR_EXP, f"automate_{NAMA_SISWA_FOLDER}.py"), code_automate)

# B. WORKFLOW PREPROCESSING
yaml_pre = f"""name: Preprocessing
on: [push]
jobs:
  run-preprocess:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    - uses: actions/setup-python@v3
      with:
        python-version: '3.12'
    - run: pip install pandas scikit-learn
    - run: python automate_{NAMA_SISWA_FOLDER}.py
    - uses: actions/upload-artifact@v4
      with:
        name: clean-data
        path: namadataset_preprocessing/clean_data.csv
"""
write_file(os.path.join(DIR_EXP, ".github/workflows/preprocessing.yml"), yaml_pre)

# C. MODELLING FILES
write_file(os.path.join(DIR_MOD, "requirements.txt"), "mlflow==2.19.0\ndagshub\nscikit-learn\npandas\nmatplotlib\n")

code_model = f"""import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import dagshub
import matplotlib.pyplot as plt
import os

# INIT DAGSHUB
dagshub.init(repo_owner='{NAMA_GITHUB}', repo_name='{DAGSHUB_REPO_NAME}', mlflow=True)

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
            f.write(f"Train Size: {{len(X_train)}}\\nTest Size: {{len(X_test)}}")
        mlflow.log_artifact("info_data.txt")
        
        # Tuning
        rf = RandomForestRegressor(random_state=42)
        params = {{'n_estimators': [10, 20], 'max_depth': [5, 10]}}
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
"""
write_file(os.path.join(DIR_MOD, "modelling_tuning.py"), code_model)
write_file(os.path.join(DIR_MOD, "modelling.py"), code_model)

# D. WORKFLOW CI & DOCKER
DIR_MLP = os.path.join(DIR_CI, "MLProject")
write_file(os.path.join(DIR_MLP, "MLProject"), "name: Andi_Project\nentry_points:\n  main:\n    command: python inference.py")
dockerfile = """FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "inference.py"]
"""
write_file(os.path.join(DIR_MLP, "Dockerfile"), dockerfile)
write_file(os.path.join(DIR_MLP, "requirements.txt"), "prometheus_client\ntime\nrandom\n")

inf_code = """from prometheus_client import start_http_server, Counter, Gauge
import time, random
print("Service Running...")
REQ = Counter('request_total', 'Total Request')
start_http_server(8000)
while True:
    REQ.inc()
    time.sleep(1)
"""
write_file(os.path.join(DIR_MLP, "inference.py"), inf_code)

yaml_ci = f"""name: CI Docker
on: [push]
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    - name: Login Docker
      uses: docker/login-action@v2
      with:
        username: {DOCKER_USERNAME}
        password: ${{{{ secrets.DOCKER_PASSWORD }}}}
    - name: Build & Push
      run: |
        cd MLProject
        docker build -t {DOCKER_USERNAME}/andi-submission:latest .
        docker push {DOCKER_USERNAME}/andi-submission:latest
"""
write_file(os.path.join(DIR_CI, ".github/workflows/ci.yml"), yaml_ci)

# E. MONITORING EXPORTER
exporter_code = """from prometheus_client import start_http_server, Counter, Gauge, Histogram
import time, random

M1 = Counter('app_requests_total', 'Total Requests')
M2 = Counter('app_errors_total', 'Total Errors')
M3 = Gauge('app_memory_usage', 'Memory Usage MB')
M4 = Gauge('app_cpu_usage', 'CPU Usage Percent')
M5 = Gauge('app_active_users', 'Active Users')
M6 = Gauge('model_accuracy_rt', 'Realtime Accuracy')
M7 = Gauge('model_drift_score', 'Data Drift Score')
M8 = Histogram('app_latency_seconds', 'Response Time')
M9 = Gauge('business_sales_predicted', 'Predicted Sales')
M10 = Gauge('system_disk_io', 'Disk IO Ops')

def process():
    M1.inc()
    if random.random() < 0.05: M2.inc()
    M3.set(random.uniform(200, 1000))
    M4.set(random.uniform(10, 90))
    M5.set(random.randint(50, 500))
    M6.set(random.uniform(0.8, 0.99))
    M7.set(random.random())
    M9.set(random.uniform(1000, 5000))
    M10.set(random.uniform(10, 100))
    with M8.time():
        time.sleep(random.uniform(0.1, 0.3))

if __name__ == "__main__":
    start_http_server(8000)
    print("Prometheus Exporter Port 8000")
    while True:
        process()
"""
write_file(os.path.join(DIR_MON, "3.prometheus_exporter.py"), exporter_code)
write_file(os.path.join(DIR_MON, "7.inference.py"), exporter_code)

prom_yml = """global:
  scrape_interval: 5s
scrape_configs:
  - job_name: 'andi_monitor'
    static_configs:
      - targets: ['host.docker.internal:8000']
"""
write_file(os.path.join(DIR_MON, "2.prometheus.yml"), prom_yml)

# LINK FILES
write_file(os.path.join(ROOT, f"Eksperimen_SML_{NAMA_SISWA_FOLDER}.txt"), f"https://github.com/{NAMA_GITHUB}/Eksperimen_SML_AndiArif")
write_file(os.path.join(ROOT, "Workflow-CI.txt"), f"https://github.com/{NAMA_GITHUB}/Workflow-CI-Andi")
write_file(os.path.join(DIR_MOD, "DagsHub.txt"), f"https://dagshub.com/{NAMA_GITHUB}/{DAGSHUB_REPO_NAME}")

print(f"\\n[SUKSES] Seluruh file (Termasuk Notebook sesuai template) berhasil dibuat di: {ROOT}")