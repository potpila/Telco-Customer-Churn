import streamlit as st
from utils import muat_data, label_bab2, kotak

label_bab2("st.metric, st.columns, st.container, st.expander, st.markdown")

# Hero Banner
st.markdown("""
<div class="hero-banner">
    <h1>Prediksi Churn Pelanggan Telco</h1>
    <p>Aplikasi Machine Learning Klasifikasi Biner untuk Mendeteksi Retensi Pelanggan Menggunakan Streamlit</p>
</div>
""", unsafe_allow_html=True)

df = muat_data()
total_cust = len(df)
churn_count = (df['Churn'] == 'Yes').sum()
churn_rate = (churn_count / total_cust) * 100

# 4 KPI Metrik Utama
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Pelanggan", f"{total_cust:,}", help="Jumlah baris data pada dataset Telco")
c2.metric("Tingkat Churn", f"{churn_rate:.1f}%", help="Persentase pelanggan yang berhenti berlangganan")
c3.metric("Model Unggulan", "L-BFGS (LogReg)", help="Model dengan nilai F1-Score (0.701) & ROC-AUC (0.851) tertinggi")
c4.metric("ROC-AUC Terbaik", "0.851", help="Kemampuan model membedakan pelanggan churn dan loyal")

st.write("")

# 2 Kolom: Alur Pengerjaan & Profil Kelompok
col_alur, col_tim = st.columns([3, 2])

with col_alur:
    with st.container(border=True):
        st.subheader("📌 Alur Proyek Machine Learning")
        st.markdown("""
        1. **Eksplorasi Data (EDA)**: Menemukan pola utama penyebab churn (kontrak bulanan, fiber optic, tagihan tinggi).
        2. **Preprocessing**: Penanganan 11 data hilang pada `TotalCharges`, pencegahan data leakage, split 80:20, serta scaling & encoding.
        3. **Reduksi Dimensi (PCA)**: Mereduksi 30 fitur menjadi 17 komponen utama (menjaga 95% variansi informasi).
        4. **Modelling & Evaluasi**: Komparasi 4 model (**L-BFGS**, **Logistic Regression**, **SGD**, **KNN**) dengan fokus metrik F1-Score & ROC-AUC.
        5. **Penerapan Prediksi**: Simulasi prediksi individual dan prediksi massal berbasis file CSV.
        """)

with col_tim:
    with st.container(border=True):
        st.subheader("👥 Kelompok 1 (Kelas 05TPLP011)")
        st.markdown("""
        - **Aulia Fahri Husaeni** — NIM `241011401408`
        - **Fauzan Ayub** — NIM `241011401409`
        - **Muhamad Raihan Rizky Pratama** — NIM `241011401410`
        
        *Teknik Informatika · Fakultas Ilmu Komputer · Universitas Pamulang*
        """)

kotak(
    isi="Biaya mempertahankan pelanggan lama (*retention*) terbukti 5x lebih hemat dibanding mencari pelanggan baru. "
        "Karena target churn tidak seimbang (26.5% vs 73.5%), evaluasi diarahkan pada F1-Score dan ROC-AUC untuk meminimalkan pelanggan churn yang terlewat.",
    jenis="info",
    judul="💡 Mengapa Prediksi Churn Ini Krusial Bagi Bisnis?"
)
