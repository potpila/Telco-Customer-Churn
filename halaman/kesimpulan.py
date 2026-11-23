import streamlit as st
from utils import label_bab2, kotak

label_bab2("st.columns, st.container, st.markdown, st.divider")

st.title("Kesimpulan & Rekomendasi Bisnis")
st.caption("Rangkuman hasil eksperimen Machine Learning dan aksi strategis untuk menurunkan tingkat churn pelanggan.")

col_a, col_b = st.columns(2)

with col_a:
    with st.container(border=True):
        st.subheader("🔬 Kesimpulan Teknis & Model")
        st.markdown("""
        - **Pemicu Utama Churn**: Kontrak *Month-to-month* (churn 42.7%), koneksi *Fiber optic* (churn 41.9%), dan tagihan bulanan tinggi (> $70) adalah indikator risiko terkuat.
        - **Kualitas & Preprocessing**: Penanganan 11 nilai kosong pada `TotalCharges` dan pembuangan ID unik terbukti krusial dalam mencegah *data leakage* dan *overfitting*.
        - **Efisiensi PCA**: Pemangkasan dimensi sebesar **43.3%** (dari 30 fitur menjadi 17 komponen) berhasil menjaga **95.12%** variansi informasi, dengan penurunan nilai ROC-AUC yang sangat minim (hanya 0.0087).
        - **Model Terbaik**: Algoritma **L-BFGS (Logistic Regression)** terbukti paling optimal dengan nilai **F1-Score 0.701** dan **ROC-AUC 0.851**, mengungguli SGD, Liblinear, dan KNN.
        """)

with col_b:
    with st.container(border=True):
        st.subheader("💼 Rekomendasi Strategi Bisnis")
        st.markdown("""
        - **Insentif Migrasi Kontrak**: Pelanggan dengan kontrak 1 atau 2 tahun memiliki tingkat churn di bawah 11%. Perusahaan disarankan memberi potongan harga khusus bagi pelanggan baru yang bersedia mengunci kontrak tahunan.
        - **Bundling Dukungan Teknis (Tech Support)**: Pelanggan tanpa Tech Support churn 41.6% vs yang memiliki hanya 15.2%. Pemberian gratis layanan dukungan teknis selama 3–6 bulan pertama dapat menurunkan churn secara signifikan.
        - **Evaluasi Paket Fiber Optic**: Tingginya churn pengguna fiber optic mengindikasikan ketidakpuasan harga atau kestabilan jaringan; audit kualitas koneksi dan penyediaan opsi paket bertingkat sangat direkomendasikan.
        """)

st.write("")
kotak(
    isi="<b>Keterbatasan & Pengembangan Mendatang:</b><br>"
        "Model saat ini dilatih pada data statis pelanggan IBM Telco. Pada tahap operasional produksi, "
        "disarankan melakukan pemantauan berkala (*concept drift*) dan pengujian berkala pada variasi threshold keputusan retensi.",
    jenis="info",
    judul="⚠️ Catatan Evaluasi untuk Penguji / Dosen"
)
