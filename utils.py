import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

@st.cache_data
def muat_data():
    jalur_file = 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
    if not os.path.exists(jalur_file):
        jalur_file = os.path.join('..', 'WA_Fn-UseC_-Telco-Customer-Churn.csv')
        
    if not os.path.exists(jalur_file):
        st.error("Berkas dataset Telco tidak ditemukan.")
        return pd.DataFrame()
    
    df = pd.read_csv(jalur_file)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(' ', np.nan), errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
    return df

@st.cache_resource
def dapatkan_pipeline_dan_model():
    """Melatih dan menyimpan pipeline (Preprocessing + PCA 17 + 5 Model) agar konsisten."""
    df = muat_data()
    df = df.drop(columns=['customerID']) # M10: Drop ID Unik
    
    X = df.drop(columns=['Churn'])
    y = df['Churn'].map({'Yes': 1, 'No': 0})
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Preprocessing
    numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_features = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService', 
                            'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 
                            'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 
                            'Contract', 'PaperlessBilling', 'PaymentMethod']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
        ])
    
    # PCA DIKUNCI PADA 17 KOMPONEN SESUAI INSTRUKSI
    pca = PCA(n_components=17, random_state=42)
    
    # 3 Pilar Machine Learning + Variasi
    models = {
        "Logistic Regression (L-BFGS)": Pipeline([('prep', preprocessor), ('pca', pca), ('clf', LogisticRegression(solver='lbfgs', max_iter=1000, class_weight='balanced'))]),
        "Logistic Regression (Liblinear)": Pipeline([('prep', preprocessor), ('pca', pca), ('clf', LogisticRegression(solver='liblinear', class_weight='balanced'))]),
        "Stochastic Gradient Descent (SGD)": Pipeline([('prep', preprocessor), ('pca', pca), ('clf', SGDClassifier(loss='log_loss', class_weight='balanced', random_state=42))]),
        "K-Nearest Neighbors (KNN)": Pipeline([('prep', preprocessor), ('pca', pca), ('clf', KNeighborsClassifier(n_neighbors=5))]),
        "Random Forest (Tree-Based)": Pipeline([('prep', preprocessor), ('pca', pca), ('clf', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42))]),
        "Decision Tree (Tree-Based)": Pipeline([('prep', preprocessor), ('pca', pca), ('clf', DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42))])
    }
    
    # Latih semua model
    hasil = {}
    for nama, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        hasil[nama] = {
            'pipeline': pipeline,
            'akurasi': pipeline.score(X_test, y_test),
            # Catatan: Untuk metrik lengkap, sebaiknya dihitung di halaman modelling
        }
        
    return hasil, X_train.columns # Kembalikan kolom asli untuk validasi input user

def pasang_tema():
    st.markdown("""
    <style>
    .block-container { padding-top: 4.8rem !important; padding-bottom: 2rem !important; max-width: 1180px; }
    .hero-banner { background: linear-gradient(135deg, #1E40AF 0%, #3B82F6 100%); color: white; padding: 1.6rem 2rem; border-radius: 12px; margin-bottom: 1.5rem; }
    .hero-banner h1 { color: white !important; margin: 0; font-size: 1.9rem; font-weight: 700; }
    .hero-banner p { color: #DBEAFE; margin: 0.4rem 0 0 0; font-size: 1rem; }
    div[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E2E8F0; border-left: 4px solid #2563EB; border-radius: 10px; padding: 12px 16px; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05); }
    .kotak { padding: 12px 16px; border-radius: 8px; margin: 10px 0; font-size: 0.95rem; line-height: 1.5; }
    .kotak.info { background-color: #EFF6FF; border-left: 4px solid #2563EB; color: #1E3A8A; }
    .kotak.sebelum { background-color: #FEF2F2; border-left: 4px solid #EF4444; color: #991B1B; }
    .kotak.sesudah { background-color: #ECFDF5; border-left: 4px solid #10B981; color: #065F46; }
    .badge-bab2 { display: inline-block; background-color: #FEF3C7; color: #92400E; font-size: 0.85rem; font-weight: 600; padding: 6px 14px; border-radius: 8px; border: 1px solid #FCD34D; margin-top: 0.5rem; margin-bottom: 1.2rem; box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05); }
    </style>
    """, unsafe_allow_html=True)

def label_bab2(komponen):
    st.markdown(f'<div class="badge-bab2">🏷️ Komponen Bab 2: {komponen}</div>', unsafe_allow_html=True)

def kotak(isi, jenis="info", judul=None):
    header = f"<b>{judul}</b><br>" if judul else ""
    st.markdown(f'<div class="kotak {jenis}">{header}{isi}</div>', unsafe_allow_html=True)
