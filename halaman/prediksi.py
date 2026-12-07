import streamlit as st
import pandas as pd
from utils import label_bab2, kotak, muat_data, dapatkan_pipeline_dan_model

label_bab2("st.form, st.slider, st.selectbox, st.radio, st.progress, st.metric, st.form_submit_button")

st.title("Prediksi Satu Pelanggan (Simulasi Interaktif)")
st.caption("Uji probabilitas risiko churn menggunakan model Machine Learning nyata yang telah diproses melalui PCA (17 komponen).")

# Ambil model dan kolom fitur yang dibutuhkan
models_data, fitur_dibutuhkan = dapatkan_pipeline_dan_model()

skenario = st.radio(
    "💡 Pilih Skenario Demo Cepat:",
    options=["Kustom Sendiri", "Contoh 1: Pelanggan Baru Berisiko Tinggi", "Contoh 2: Pelanggan Setia Risiko Rendah"],
    horizontal=True
)

if skenario == "Contoh 1: Pelanggan Baru Berisiko Tinggi":
    def_tenure, def_contract, def_monthly = 3, "Month-to-month", 85.0
    def_internet, def_payment, def_support = "Fiber optic", "Electronic check", "No"
elif skenario == "Contoh 2: Pelanggan Setia Risiko Rendah":
    def_tenure, def_contract, def_monthly = 48, "Two year", 45.0
    def_internet, def_payment, def_support = "DSL", "Credit card (automatic)", "Yes"
else:
    def_tenure, def_contract, def_monthly = 12, "Month-to-month", 65.0
    def_internet, def_payment, def_support = "Fiber optic", "Electronic check", "No"

with st.form("form_prediksi"):
    col1, col2 = st.columns(2)
    with col1:
        in_tenure = st.slider("Lama Berlangganan / Tenure (Bulan):", 0, 72, def_tenure)
        in_contract = st.selectbox("Jenis Kontrak:", ["Month-to-month", "One year", "Two year"], index=["Month-to-month", "One year", "Two year"].index(def_contract))
        in_monthly = st.slider("Tagihan Bulanan ($):", 18.0, 120.0, float(def_monthly))
        
    with col2:
        in_internet = st.selectbox("Layanan Internet:", ["Fiber optic", "DSL", "No"], index=["Fiber optic", "DSL", "No"].index(def_internet))
        in_payment = st.selectbox("Metode Pembayaran:", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], index=["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"].index(def_payment))
        in_support = st.selectbox("Dukungan Teknis (Tech Support):", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(def_support))
        
    in_threshold = st.slider("Ambang Batas Keputusan (Threshold %):", 10, 90, 50, help="Menurunkan threshold akan meningkatkan sensitivitas deteksi churn (Recall naik, Precision turun).")
    
    tombol_submit = st.form_submit_button("🔮 Hitung Estimasi Risiko Churn (Model PCA 17 Komponen)", type="primary", use_container_width=True)

if tombol_submit:
    # 1. Buat DataFrame input persis seperti struktur data asli
    input_data = pd.DataFrame([{
        'tenure': in_tenure,
        'MonthlyCharges': in_monthly,
        'TotalCharges': in_tenure * in_monthly, # Estimasi total charges
        'gender': 'Female', 'SeniorCitizen': 0, 'Partner': 'No', 'Dependents': 'No',
        'PhoneService': 'Yes' if in_internet != "No" else 'No',
        'MultipleLines': 'No', 'InternetService': in_internet, 'OnlineSecurity': 'No',
        'OnlineBackup': 'No', 'DeviceProtection': 'No', 'TechSupport': in_support,
        'StreamingTV': 'No', 'StreamingMovies': 'No', 'Contract': in_contract,
        'PaperlessBilling': 'Yes', 'PaymentMethod': in_payment
    }])
    
    # Pastikan urutan kolom sama dengan data training
    input_data = input_data.reindex(columns=fitur_dibutuhkan, fill_value='No')
    
    # Pilih model terbaik (misal: Random Forest atau L-BFGS)
    model_terbaik = models_data["Random Forest (Tree-Based)"] # Atau ganti ke L-BFGS sesuai preferensi
    
    # 2. Prediksi (Pipeline otomatis melakukan Scaling -> PCA 17 Komponen -> Prediksi)
    proba_churn = model_terbaik['pipeline'].predict_proba(input_data)[0][1]
    skor_risiko = round(proba_churn * 100, 1)
    is_churn = skor_risiko >= in_threshold
    
    st.divider()
    st.subheader("Hasil Evaluasi Model Machine Learning:")
    
    col_res1, col_res2 = st.columns([1, 2])
    with col_res1:
        if is_churn:
            st.error("⚠️ STATUS: BERPOTENSI CHURN")
        else:
            st.success("✅ STATUS: PELANGGAN SETIA (LOYAL)")
            
        st.metric("Probabilitas Churn", f"{skor_risiko}%", delta=f"{skor_risiko - in_threshold}% dari threshold", delta_color="inverse")
        st.progress(skor_risiko / 100.0)
        st.caption("Catatan: Input Anda otomatis diproses melalui 17 Komponen PCA sebelum diprediksi.")
        
    with col_res2:
        if is_churn:
            kotak(
                isi="• <b>Tawarkan Migrasi Kontrak</b>: Berikan diskon khusus untuk komitmen kontrak 1 atau 2 tahun.<br>"
                    "• <b>Bundling Dukungan Teknis</b>: Tambahkan gratis 3 bulan Tech Support.<br>"
                    "• <b>Review Metode Pembayaran</b>: Sarankan pembayaran otomatis untuk mengurangi friksi.",
                jenis="sebelum",
                judul="🎯 Tindakan Retensi yang Disarankan:"
            )
        else:
            kotak(
                isi="• Pelanggan memiliki profil loyalitas yang sehat.<br>"
                    "• Peluang <i>up-selling</i> layanan streaming atau paket perlindungan perangkat.",
                jenis="sesudah",
                judul="🎉 Saran Pengelolaan Akun Pelanggan:"
            )
