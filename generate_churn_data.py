import pandas as pd
import numpy as np

# Setel seed untuk memastikan hasil yang konsisten
np.random.seed(42)

# Jumlah sampel data
n_samples = 1000

# Membuat dataset palsu
data = {
    'gender': np.random.choice(['Male', 'Female'], size=n_samples),
    'SeniorCitizen': np.random.choice([0, 1], size=n_samples),
    'tenure': np.random.randint(1, 73, size=n_samples),  # 1 hingga 72 bulan
    'MonthlyCharges': np.random.uniform(20, 120, size=n_samples),
    'TotalCharges': np.random.uniform(100, 5000, size=n_samples),
    'Churn': np.random.choice([0, 1], size=n_samples)  # 0: Tidak, 1: Ya
}

# Membuat DataFrame dari data yang dihasilkan
df = pd.DataFrame(data)

# Menyimpan dataset sebagai file CSV
df.to_csv('telco_customer_churn.csv', index=False)

# Menampilkan beberapa baris pertama dari dataset
print(df.head())
