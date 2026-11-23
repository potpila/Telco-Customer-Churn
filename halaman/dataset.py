import streamlit as st
import pandas as pd
from utils import muat_data, label_bab2, kotak

label_bab2("st.tabs, st.dataframe, st.table, st.download_button, st.metric")

st.title("Tentang Dataset Telco Churn")
st.caption("Sumber Data: IBM Sample Data (Kaggle Telco Customer Churn) — Format Tabel Relasional CSV")

df = muat_data()
t1, t2, t3, t4 = st.tabs(["📊 Ringkasan Profil", "📖 Kamus Kolom", "🔍 Pratinjau Data", "🛡️ Kualitas Data"])

with t1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Baris", f"{len(df):,}")
    c2.metric("Total Kolom", f"{df.shape[1]}")
    c3.metric("Pelanggan Churn", f"{(df['Churn']=='Yes').sum():,}")
    c4.metric("Rasio Kelas", "2.77 : 1 (Timpang)")
    
    st.markdown("""
    - **Tipe Permasalahan**: Klasifikasi biner terawasi (*Supervised Binary Classification*).
    - **Kolom Target**: `Churn` (`Yes` = berhenti berlangganan, `No` = tetap berlangganan).
    - **Karakteristik Data**: 3 fitur numerik kontinu, 16 fitur kategorikal biner & nominal, dan 1 ID unik.
    """)

with t2:
    kamus = pd.DataFrame({
        'Kategori': ['Identitas', 'Demografi', 'Demografi', 'Demografi', 'Layanan Telepon', 'Layanan Internet', 'Kontrak Akun', 'Biaya Keuangan', 'Target Prediksi'],
        'Nama Kolom': ['customerID', 'gender', 'SeniorCitizen', 'Partner, Dependents', 'PhoneService, MultipleLines', 'InternetService (DSL, Fiber, No)', 'Contract (Month-to-month, 1-yr, 2-yr)', 'MonthlyCharges, TotalCharges', 'Churn (Yes / No)'],
        'Tipe Data': ['string', 'string', 'int (0/1)', 'string', 'string', 'string', 'string', 'float', 'string'],
        'Deskripsi Ringkas': ['Kode pengenal unik pelanggan', 'Jenis kelamin pelanggan', 'Status lansia (usia lanjut)', 'Status berkeluarga & tanggungan', 'Penggunaan jalur telepon', 'Penyedia infrastruktur internet', 'Jangka waktu komitmen langganan', 'Tagihan bulanan & akumulasi tagihan', 'Status churn yang diprediksi']
    })
    st.table(kamus)

with t3:
    st.write("Menampilkan sampel 10 baris pertama data:")
    st.dataframe(df.head(10), use_container_width=True)
    
    csv_bytes = df.to_csv(index=False).encode('utf-8')
    st.download_button("📥 Unduh Dataset Lengkap (.csv)", csv_bytes, "Telco_Customer_Churn.csv", "text/csv")

with t4:
    col_k1, col_k2 = st.columns(2)
    with col_k1:
        kotak(
            isi="Ditemukan <b>11 baris</b> dengan nilai spasi kosong pada kolom <code>TotalCharges</code>. "
                "Seluruhnya adalah pelanggan baru dengan masa berlangganan (<code>tenure = 0</code>). "
                "Solusi: Diimputasi dengan nilai median data latih agar tidak terjadi error kalkulasi.",
            jenis="sebelum",
            judul="1. Nilai Kosong pada TotalCharges"
        )
    with col_k2:
        kotak(
            isi="Kolom <code>customerID</code> adalah string acak unik tanpa nilai prediktif. "
                "Jika dipertahankan, model dapat menghafal ID (terjadi <i>overfitting</i>). "
                "Solusi: Dihapus dari himpunan fitur sebelum proses pelatihan model.",
            jenis="sesudah",
            judul="2. Pencegahan Overfitting (customerID)"
        )
