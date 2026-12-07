import streamlit as st
import pandas as pd 
from utils import muat_data, dapatkan_pipeline_dan_model, PILAR_ML, label_bab2, kotak

label_bab2("st.metric, st.columns, st.container, st.expander, st.markdown")

st.markdown("""
<div class="hero-banner">
    <h1>Prediksi Churn Pelanggan Telco</h1>
    <p>Aplikasi Machine Learning Klasifikasi Biner untuk Mendeteksi Retensi Pelanggan Menggunakan Streamlit</p>
</div>
""", unsafe_allow_html=True)

df = muat_data()
if df.empty:
    st.error("Dataset tidak dapat dimuat.")
    st.stop()

total_cust = len(df)
churn_count = (df['Churn'] == 'Yes').sum()
churn_rate = (churn_count / total_cust) * 100

# Ambil model terbaik secara OTOMATIS dari data uji
models_data, fitur_asli, X_test, y_test = dapatkan_pipeline_dan_model()

if not models_data:
    st.error("Model tidak dapat dilatih.")
    st.stop()

# Hitung metrik untuk menentukan model terbaik
from sklearn.metrics import classification_report, roc_auc_score

df_eval_rows = []
for nama, data in models_data.items():
    pl = data['pipeline']
    y_pred = pl.predict(X_test)
    y_prob = pl.predict_proba(X_test)[:, 1]
    rep = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    df_eval_rows.append({
        'Algoritma': nama,
        'F1-Score': rep['1']['f1-score'],
        'ROC-AUC': roc_auc_score(y_test, y_prob),
    })

df_eval = pd.DataFrame(df_eval_rows)
terbaik = df_eval.loc[df_eval['F1-Score'].idxmax()]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Pelanggan", f"{total_cust:,}", help="Jumlah baris data pada dataset Telco")
c2.metric("Tingkat Churn", f"{churn_rate:.1f}%", help="Persentase pelanggan yang berhenti berlangganan")
c3.metric("Model Unggulan", terbaik['Algoritma'],
          help=f"Pilar: {PILAR_ML[terbaik['Algoritma']]} — F1-Score {terbaik['F1-Score']:.3f} tertinggi pada data uji (PCA 17 komponen)")
c4.metric("ROC-AUC Terbaik", f"{terbaik['ROC-AUC']:.3f}",
          help=f"Diukur pada data uji (1.409 baris) milik model {terbaik['Algoritma']}")

st.write("")

col_alur, col_tim = st.columns([3, 2])
with col_alur:
    with st.container(border=True):
        st.subheader("📌 Alur Proyek Machine Learning")
        st.markdown("""
        1. **Eksplorasi Data (EDA)**: Menemukan pola utama penyebab churn (kontrak bulanan, fiber optic, tagihan tinggi).
        2. **Preprocessing**: Penanganan 11 data hilang pada `TotalCharges`, pencegahan data leakage, split 80:20, serta scaling & encoding.
        3. **Reduksi Dimensi (PCA)**: Mereduksi 30 fitur menjadi 17 komponen utama (menjaga 95% variansi informasi).
        4. **Modelling & Evaluasi**: Komparasi 5 model 3 Pilar ML — **Logistic Regression, SGD, KNN, Decision Tree, Random Forest** — dengan fokus metrik F1-Score & ROC-AUC pada data uji.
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
        "Karena target churn tidak seimbang (26,5% vs 73,5%), evaluasi diarahkan pada F1-Score dan ROC-AUC untuk meminimalkan pelanggan churn yang terlewat.",
    jenis="info",
    judul="💡 Mengapa Prediksi Churn Ini Krusial Bagi Bisnis?"
)
