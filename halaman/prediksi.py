import streamlit as st
import pandas as pd
import plotly.express as px
from utils import label_bab2, kotak, dapatkan_pipeline_dan_model

label_bab2("st.form, st.selectbox, st.slider, st.number_input, st.metric, st.progress, st.expander, st.dataframe")

st.title("Prediksi Churn Satu Pelanggan")
st.caption("Pilih model, isi profil pelanggan, lalu lihat probabilitas churn dan saran tindakan retensi.")

# 1. Ambil model yang sudah dilatih dan daftar kolom fitur asli
models_data, fitur_asli, X_test, y_test = dapatkan_pipeline_dan_model()

if not models_data:
    st.error("Model tidak dapat dimuat. Silakan periksa dataset dan utils.py.")
    st.stop()

# 2. Form Input
with st.form("form_prediksi"):
    st.subheader("📋 Profil Pelanggan")
    col1, col2 = st.columns(2)

    with col1:
        in_model = st.selectbox("Pilih Algoritma Model:", list(models_data.keys()), index=0)
        in_gender = st.selectbox("Gender", ["Male", "Female"])
        in_senior = st.selectbox("Senior Citizen", [0, 1], help="0 = Bukan Lansia, 1 = Lansia")
        in_partner = st.selectbox("Partner", ["Yes", "No"])
        in_dependents = st.selectbox("Dependents", ["Yes", "No"])
        in_tenure = st.slider("Tenure (Lama Berlangganan dalam Bulan):", 0, 72, 12)
        in_phone = st.selectbox("Phone Service", ["Yes", "No"])
        in_multi = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        in_internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        in_sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"])

    with col2:
        in_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        in_dev = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        in_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        in_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        in_movie = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
        in_contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        in_paper = st.selectbox("Paperless Billing", ["Yes", "No"])
        in_payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        in_monthly = st.number_input("Monthly Charges ($):", min_value=18.0, max_value=120.0, value=70.0, step=0.05, format="%.2f")
        in_total = st.number_input("Total Charges ($):", min_value=0.0, max_value=9000.0, value=0.0, step=1.0, format="%.2f")

    st.divider()
    in_threshold = st.slider("Ambang Batas Keputusan (Threshold):", 0.10, 0.90, 0.50, 0.05, 
                             help="Jika probabilitas churn >= threshold, pelanggan diprediksi akan Churn.")
    
    tombol = st.form_submit_button("🔮 Prediksi Sekarang", type="primary", use_container_width=True)

# 3. Logika Prediksi
if tombol:
    # Susun data input menjadi 1 baris DataFrame
    baris_input = {
        'gender': in_gender,
        'SeniorCitizen': int(in_senior),
        'Partner': in_partner,
        'Dependents': in_dependents,
        'tenure': int(in_tenure),
        'PhoneService': in_phone,
        'MultipleLines': in_multi,
        'InternetService': in_internet,
        'OnlineSecurity': in_sec,
        'OnlineBackup': in_backup,
        'DeviceProtection': in_dev,
        'TechSupport': in_support,
        'StreamingTV': in_tv,
        'StreamingMovies': in_movie,
        'Contract': in_contract,
        'PaperlessBilling': in_paper,
        'PaymentMethod': in_payment,
        'MonthlyCharges': float(in_monthly),
        'TotalCharges': float(in_total)
    }
    
    df_input = pd.DataFrame([baris_input])
    
    # Pastikan urutan kolom persis sama dengan saat training
    df_input = df_input.reindex(columns=fitur_asli)
    
    # Ambil pipeline model yang dipilih
    pipeline_terpilih = models_data[in_model]['pipeline']
    
    # Lakukan prediksi probabilitas
    proba = pipeline_terpilih.predict_proba(df_input)[0][1]
    skor_risiko = round(proba * 100, 2)
    is_churn = proba >= in_threshold
    
    # Tampilkan Hasil
    st.divider()
    st.subheader(f"📊 Hasil Evaluasi: {in_model}")
    
    col_res1, col_res2 = st.columns([1, 2])
    
    with col_res1:
        if is_churn:
            st.error("⚠️ STATUS: BERPOTENSI CHURN")
        else:
            st.success("✅ STATUS: PELANGGAN SETIA (LOYAL)")
            
        st.metric("Probabilitas Churn", f"{skor_risiko}%", delta=f"{round((proba - in_threshold) * 100, 1)}% dari threshold", delta_color="inverse")
        st.progress(min(proba, 1.0))
        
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
                isi="• Profil loyalitas sehat, risiko sangat rendah.<br>"
                    "• Peluang <i>up-selling</i> layanan streaming atau paket perlindungan perangkat.",
                jenis="sesudah",
                judul="🎉 Saran Pengelolaan Akun:"
            )

    # 4. Bukti Konsistensi PCA (Ekspander)
    with st.expander("🔬 Bukti Konsistensi PCA: Atribut yang Dibaca Model (17 Komponen)"):
        st.markdown(
            "Form di atas berisi **19 fitur asli**. Pipeline otomatis melakukan "
            "StandardScaler + One-Hot Encoding → **PCA 17 komponen**. "
            "Vektor berikut adalah 17 angka yang benar-benar masuk ke model untuk pengambilan keputusan:"
        )
        
        try:
            # Ekstrak matriks PCA jika ada di dalam pipeline
            X_prep = pipeline_terpilih.named_steps['prep'].transform(df_input)
            X_pca = pipeline_terpilih.named_steps['pca'].transform(X_prep)[0]
            
            df_pca = pd.DataFrame({
                'Komponen': [f"PC{i}" for i in range(1, 18)], 
                'Nilai': X_pca.round(4)
            })
            st.dataframe(df_pca, use_container_width=True, hide_index=True)
            
            fig_pca = px.bar(df_pca, x='Komponen', y='Nilai', title="Nilai 17 Komponen PCA untuk Pelanggan Ini",
                             color_discrete_sequence=['#2563EB'])
            fig_pca.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_pca, use_container_width=True)
        except KeyError:
            st.info("Model ini tidak menggunakan langkah PCA eksplisit di dalam pipeline (misal: Decision Tree/Random Forest yang langsung memakai fitur hasil encoding).")
