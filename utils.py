import streamlit as st
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

# Pemetaan 3 Pilar ML (materi P5 AI)
PILAR_ML = {
    "Logistic Regression": "Parametrik Linear",
    "SGD": "Parametrik Linear",
    "KNN": "Berbasis Jarak",
    "Decision Tree": "Berbasis Pohon",
    "Random Forest": "Berbasis Pohon",
}

@st.cache_data
def muat_data():
    """Memuat dan membersihkan dataset Telco Customer Churn."""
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
    """Melatih 5 model (3 Pilar ML) dengan pipeline: Preprocessing -> PCA 17 -> Classifier.
    Hyperparameter sudah di-tune untuk dataset Telco + PCA 17 komponen."""
    df = muat_data()
    df = df.drop(columns=['customerID'])  # M10: drop ID unik

    X = df.drop(columns=['Churn'])
    y = df['Churn'].map({'Yes': 1, 'No': 0})

    # M1: split di awal, stratified
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_features = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService',
                            'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
                            'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
                            'Contract', 'PaperlessBilling', 'PaymentMethod']

    # ═══════════════════════════════════════════════════════════════
    # HYPERPARAMETER YANG SUDAH DI-TUNE (bukan default lagi)
    # ═══════════════════════════════════════════════════════════════
    classifiers = {
        # PILAR 1: Parametrik Linear
        "Logistic Regression": LogisticRegression(
            solver='lbfgs', 
            max_iter=2000, 
            class_weight='balanced',
            C=1.0,          # Regularization strength (default=1.0, sudah optimal)
            random_state=42
        ),
        "SGD": SGDClassifier(
            loss='log_loss', 
            max_iter=1000, 
            class_weight='balanced',
            learning_rate='optimal',  # Lebih stabil dari default 'constant'
            eta0=0.01,
            random_state=42
        ),
        # PILAR 2: Berbasis Jarak
        "KNN": KNeighborsClassifier(
            n_neighbors=9,        # Default=5, tapi 9 lebih baik untuk PCA space
            weights='distance',   # Bobot berdasarkan jarak (lebih akurat)
            metric='euclidean'
        ),
        # PILAR 3: Berbasis Pohon
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,          # Default=None (overfit), 8 lebih generalizable
            min_samples_split=10, # Default=2, naikkan untuk hindari overfit
            min_samples_leaf=5,   # Default=1, naikkan untuk smoothing
            class_weight='balanced',
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,     # Default=100, naikkan untuk stabilitas
            max_depth=12,         # Default=None (overfit), batasi untuk PCA space
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight='balanced',
            random_state=42
        ),
    }

    # Latih semua model dengan Pipeline utuh
    hasil = {}
    for nama, clf in classifiers.items():
        # Buat ulang preprocessor & pca untuk setiap model agar state-nya terisolasi
        prep = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numeric_features),
                ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
            ])
        
        pca_step = PCA(n_components=17, random_state=42)  # PCA DIKUNCI 17 KOMPONEN
        
        # Gabungkan: Preprocessing -> PCA 17 -> Classifier
        full_pipeline = Pipeline([
            ('prep', prep),
            ('pca', pca_step),
            ('clf', clf)
        ])
        
        full_pipeline.fit(X_train, y_train)
        
        hasil[nama] = {
            'pipeline': full_pipeline,
            'akurasi': full_pipeline.score(X_test, y_test),
        }
        
    return hasil, X.columns  # Kembalikan kolom asli untuk validasi input user

def evaluasi_semua_model(models_data, X_test, y_test):
    """Satu-satunya sumber angka metrik untuk seluruh aplikasi (evaluasi HANYA pada data uji)."""
    rows = []
    for nama, data in models_data.items():
        pl = data['pipeline']
        y_pred = pl.predict(X_test)
        y_prob = pl.predict_proba(X_test)[:, 1]
        rep = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        rows.append({
            'Algoritma': nama,
            'Pilar': PILAR_ML.get(nama, ''),
            'Akurasi': rep['accuracy'],
            'Precision (Churn=1)': rep['1']['precision'],
            'Recall (Churn=1)': rep['1']['recall'],
            'F1-Score': rep['1']['f1-score'],
            'ROC-AUC': roc_auc_score(y_test, y_prob),
        })
    return pd.DataFrame(rows)

def pasang_tema():
    st.markdown("""
    <style>
    .block-container { padding-top: 4.8rem !important; padding-bottom: 2rem !important; max-width: 1180px; }
    .hero-banner { background: linear-gradient(135deg, #1E40AF 0%, #3B82F6 100%); color: white; padding: 1.6rem 2rem; border-radius: 12px; margin-bottom: 1.5rem; }
    .hero-banner h1 { color: white !important; margin: 0; font-size: 1.9rem; font-weight: 700; }
    .hero-banner p { color: #DBEAFE; margin: 0.4rem 0 0 0; font-size: 1rem; }
    div[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E2E8F0; border-left: 4px solid #2563EB; border-radius: 10px; padding: 12px 16px; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05); }
    div[data-testid="stMetricValue"] {
        font-size: 1.35rem !important;
        line-height: 1.15 !important;
        overflow-wrap: anywhere !important;
        white-space: normal !important;
    }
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
