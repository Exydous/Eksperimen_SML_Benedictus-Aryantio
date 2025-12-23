import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# --- FUNGSI UTAMA ---
def clean_currency(x):
    """Pembersih simbol $, %, ,"""
    if isinstance(x, str):
        x = x.replace('$', '').replace(',', '').replace('%', '').replace(' ', '')
        if x == '' or x == '-': return np.nan
    return float(x)

def perform_preprocessing(df):
    print("--- [START] Preprocessing ---")

    # 1. Cleaning Format
    cols_to_clean = [
        'Density\n(P/Km2)', 'Agricultural Land( %)', 'Land Area(Km2)', 
        'Armed Forces size', 'Co2-Emissions', 'CPI', 'CPI Change (%)', 
        'GDP', 'Gross primary education enrollment (%)', 
        'Gross tertiary education enrollment (%)', 'Minimum wage', 
        'Population', 'Population: Labor force participation (%)', 
        'Tax revenue (%)', 'Total tax rate', 'Unemployment rate', 
        'Urban_population', 'Life expectancy'
    ]
    for col in cols_to_clean:
        if col in df.columns:
            df[col] = df[col].apply(clean_currency)

    # 2. Imputasi (Missing Values)
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
             df[col] = df[col].fillna(df[col].mode()[0])

    # 3. Encoding (Fitur Tambahan)
    if 'GDP' in df.columns:
        df['Economic_Class'] = pd.qcut(df['GDP'], q=3, labels=['Low', 'Medium', 'High'])
        le = LabelEncoder()
        df['Economic_Class_Encoded'] = le.fit_transform(df['Economic_Class'])

    # 4. Seleksi Fitur (Hanya Angka)
    df_final = df.select_dtypes(include=[np.number]).copy()

    # 5. Scaling
    scaler = MinMaxScaler()
    df_final[df_final.columns] = scaler.fit_transform(df_final[df_final.columns])
    
    print("--- [DONE] Preprocessing Selesai ---")
    return df_final

# --- EKSEKUSI ---
if __name__ == "__main__":
    # Setup Path agar dinamis membaca folder 'namadataset_raw'
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    
    INPUT_FILE = os.path.join(BASE_DIR, '..', 'world-data-2023_raw', 'world-data-2023.csv')
    OUTPUT_FILE = os.path.join(BASE_DIR, 'world-data-2023_preprocessing', 'processed_data.csv')

    try:
        if os.path.exists(INPUT_FILE):
            print(f"Membaca data: {INPUT_FILE}")
            df = pd.read_csv(INPUT_FILE)
            
            df_clean = perform_preprocessing(df)
            
            # Buat folder output jika belum ada
            os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
            df_clean.to_csv(OUTPUT_FILE, index=False)
            print(f"Data tersimpan di: {OUTPUT_FILE}")
        else:
            print(f"Error: File tidak ditemukan di {INPUT_FILE}")
            
    except Exception as e:
        print(f"Error: {e}")