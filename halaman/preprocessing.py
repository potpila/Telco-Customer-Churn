import streamlit as st
import pandas as pd
from utils import label_bab2, kotak

label_bab2("st.columns, st.expander, st.code, st.table, st.metric")

st.title("Preprocessing Data")
st.caption("Tahap penyiapan data mentah agar bebas kebocoran informasi (data leakage) dan siap dilatih oleh algoritma.")

col1, col2, col3 = st.columns(3)
col1.metric("Data Latih (80%)", "5,634 baris")
col2.metric("Data Uji (20%)", "1,409 baris")
col3.metric("Dimensi Akhir Fitur", "30 Kolom Numerik")

kotak(
    isi="Alur Eksekusi: <b>Pembersihan Nilai Hilang ➔ Pembuangan ID Unik ➔ Stratified Split 80:20 ➔ Scaling & One-Hot Encoding</b>",
    jenis="info"
)

with st.expander("1. Pembersihan Nilai Kosong (TotalCharges)", expanded=True):
    st.markdown("""
    - Terdapat **11 baris** bernilai spasi kosong (`' '`) pada kolom `TotalCharges`. Seluruhnya berasal dari pelanggan baru dengan `tenure = 0`.
    - **Solusi**: Dikonversi ke numerik dan diisi (*impute*) menggunakan median dari subset data latih saja agar tidak membocorkan data uji.
    """)
    st.code("""df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(' ', np.nan), errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(X_train['TotalCharges'].median())""", language="python")

with st.expander("2. Pencegahan Kebocoran Data (Data Leakage)"):
    st.markdown("""
    - Kolom `customerID` dibuang sebelum pemisahan data karena merupakan identifier acak yang tidak relevan bagi generalisasi pola.
    - Transformasi seperti `StandardScaler` dan `OneHotEncoder` di-*fit* **hanya pada data latih**, kemudian diterapkan (*transform*) pada data uji.
    """)

with st.expander("3. Pembagian Data (Train-Test Split 80:20)"):
    st.markdown("""
    - Proporsi: **80% data latih** (5.634 sampel) dan **20% data uji** (1.409 sampel).
    - Digunakan parameter `stratify=y` untuk menjamin proporsi kelas Churn tetap seimbang (26.5%) di kedua himpunan.
    """)

with st.expander("4. Transformasi Fitur (Pipeline Scaling & Encoding)"):
    st.markdown("""
    - **StandardScaler**: Diterapkan pada 3 fitur numerik (`tenure`, `MonthlyCharges`, `TotalCharges`) agar memiliki rata-rata 0 dan variansi 1.
    - **OneHotEncoder**: Diterapkan pada 16 fitur kategorikal (`gender`, `Contract`, `InternetService`, dll.) dengan parameter `drop='first'` untuk mencegah jebakan multikolinearitas.
    - **Hasil Akhir**: Menghasilkan **30 kolom fitur numerik** siap latih.
    """)

st.subheader("📋 Ringkasan Perubahan Sebelum vs Sesudah Preprocessing")
tabel_perubahan = pd.DataFrame({
    'Aspek': ['Jumlah Fitur Input', 'Tipe Data', 'Missing Values', 'Skala Nilai', 'Pencegahan Leakage'],
    'Sebelum Preprocessing': ['20 Kolom (termasuk ID)', 'Campuran (String, Int, Float)', '11 data spasi kosong', 'Rentang berbeda ($18 - $8600)', 'Belum terisolasi'],
    'Sesudah Preprocessing': ['30 Kolom Numerik', '100% Float64 / Int', '0 (Bersih sempurna)', 'Terstandarisasi (Mean 0, Var 1)', 'Fit hanya pada train set']
})
st.table(tabel_perubahan)
