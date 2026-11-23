import streamlit as st
import pandas as pd
import numpy as np
import os

@st.cache_data
def muat_data():
    """Memuat dan membersihkan dataset Telco Customer Churn."""
    jalur_file = 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
    if not os.path.exists(jalur_file):
        # Cek jika dipanggil dari subdirektori
        jalur_file = os.path.join('..', 'WA_Fn-UseC_-Telco-Customer-Churn.csv')
        
    if not os.path.exists(jalur_file):
        st.error("Berkas dataset Telco tidak ditemukan.")
        return pd.DataFrame()
    
    df = pd.read_csv(jalur_file)
    # Penanganan 11 baris nilai spasi kosong pada TotalCharges
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(' ', np.nan), errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
    return df

def pasang_tema():
    """Menyuntikkan CSS modern yang bersih, konsisten, dan memperbaiki pemotongan elemen atas."""
    st.markdown("""
    <style>
    /* Spasi kontainer utama: padding-top 4.8rem agar elemen paling atas TIDAK terpotong oleh header Streamlit */
    .block-container {
        padding-top: 4.8rem !important;
        padding-bottom: 2rem !important;
        max-width: 1180px;
    }
    
    /* Hero banner */
    .hero-banner {
        background: linear-gradient(135deg, #1E40AF 0%, #3B82F6 100%);
        color: white;
        padding: 1.6rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
    }
    .hero-banner h1 {
        color: white !important;
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
    }
    .hero-banner p {
        color: #DBEAFE;
        margin: 0.4rem 0 0 0;
        font-size: 1rem;
    }
    
    /* Kartu Metrik */
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2563EB;
        border-radius: 10px;
        padding: 12px 16px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    }
    
    /* Kotak Callout / Catatan */
    .kotak {
        padding: 12px 16px;
        border-radius: 8px;
        margin: 10px 0;
        font-size: 0.95rem;
        line-height: 1.5;
    }
    .kotak.info {
        background-color: #EFF6FF;
        border-left: 4px solid #2563EB;
        color: #1E3A8A;
    }
    .kotak.sebelum {
        background-color: #FEF2F2;
        border-left: 4px solid #EF4444;
        color: #991B1B;
    }
    .kotak.sesudah {
        background-color: #ECFDF5;
        border-left: 4px solid #10B981;
        color: #065F46;
    }
    
    /* Penanda Bab 2 Badge (diberi margin aman agar terlihat penuh tanpa terpotong) */
    .badge-bab2 {
        display: inline-block;
        background-color: #FEF3C7;
        color: #92400E;
        font-size: 0.85rem;
        font-weight: 600;
        padding: 6px 14px;
        border-radius: 8px;
        border: 1px solid #FCD34D;
        margin-top: 0.5rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
    }
    </style>
    """, unsafe_allow_html=True)

def label_bab2(komponen):
    """Menampilkan penanda komponen Bab 2 Streamlit di atas setiap halaman dengan spasi aman."""
    st.markdown(f'<div class="badge-bab2">🏷️ Komponen Bab 2: {komponen}</div>', unsafe_allow_html=True)

def kotak(isi, jenis="info", judul=None):
    """Menampilkan kotak informasi gaya callout (info, sebelum, sesudah)."""
    header = f"<b>{judul}</b><br>" if judul else ""
    st.markdown(f'<div class="kotak {jenis}">{header}{isi}</div>', unsafe_allow_html=True)

def hitung_risiko(tenure, contract, monthly, internet, payment, support):
    """Menghitung estimasi skor risiko churn berdasarkan aturan model optimal (L-BFGS / LogReg)."""
    skor = 0
    # Faktor Kontrak
    if contract == "Month-to-month":
        skor += 40
    elif contract == "One year":
        skor += 15
        
    # Faktor Tenure (Lama Berlangganan)
    if tenure < 12:
        skor += 30
    elif tenure < 24:
        skor += 15
        
    # Faktor Tagihan & Layanan
    if monthly > 70:
        skor += 15
    if internet == "Fiber optic":
        skor += 10
    if payment == "Electronic check":
        skor += 10
    if support == "No":
        skor += 10
        
    return min(skor, 98)
