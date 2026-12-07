import streamlit as st
import pandas as pd
import plotly.express as px
from utils import label_bab2, kotak, dapatkan_pipeline_dan_model

label_bab2("st.form, st.selectbox, st.slider, st.number_input, st.metric, st.progress, st.expander, st.dataframe")

st.title("Prediksi Churn Satu Pelanggan")
st.caption("Pilih model, isi profil pelanggan, lalu lihat probabilitas churn dan saran tindakan retensi.")

models_data, fitur_asli, X_test, y_test = dapatkan_pipeline_dan_model()

if not models_data:
    st.error("Model tidak dapat dilatih.")
    st.stop()

with st.form("form_prediksi"):
    col1, col2 = st.columns(2)

    with col1:
        in_model = st.selectbox("Model yang dipakai", list(models_data.keys()))
        in_gender = st.selectbox("Gender", ["Female", "Male"])
        in_senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        in_partner = st.selectbox("Partner", ["No", "Yes"])
        in_dependents = st.selectbox("Dependents", ["No", "Yes"])
        in_tenure = st.slider("Tenure (bulan)", 0, 72, 12)
        in_phone = st.selectbox("Phone Service", ["No", "Yes"])
        in_multi = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
        in_internet = st.selectbox("Internet Service", ["No", "DSL", "Fiber optic"])
        in_sec = st.selectbox("Online Security", ["No internet service", "No", "Yes"])

    with col2:
        in_backup = st.selectbox("Online Backup", ["No internet service", "No", "Yes"])
        in_dev = st.selectbox("Device Protection", ["No internet service", "No", "Yes"])
        in_support = st.selectbox("Tech Support", ["No internet service", "No", "Yes"])
        in_tv = st.selectbox("Streaming TV", ["No internet service", "No", "Yes"])
        in_movie = st.selectbox("Streaming Movies", ["No internet service", "No", "Yes"])
        in_contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        in_paper = st.selectbox("Paperless Billing", ["No", "Yes"])
        in_payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        in_monthly = st.number_input("Monthly Charges ($)", min_value=18.25, max_value=118.75, value=70.00, step=0.05, format="%.2f")
        in_total = st.number_input("Total Charges ($) (0 = otomatis tenure × bulanan)", min_value=0.0, max_value=9000.0, value=0.0, step=1.0, format="%.2f")

    in_threshold = st.slider("Threshold churn", 0.10, 0.90, 0.50, 0.05,
                             help="Menurunkan threshold meningkatkan sensitivitas deteksi (recall naik, precision turun).")
    tombol = st.form_submit_button("🔮 Prediksi", type="primary", use_container_width=True)

if tombol:
    total_final = in_total if in_total > 0 else round(in_tenure * in_monthly, 2)

    baris = {
        'gender': in_gender, 'SeniorCitizen': 1 if in_senior == "Yes" else 0,
        'Partner': in_partner, 'Dependents': in_dependents,
        'tenure': int(in_tenure), 'PhoneService': in_phone,
        'MultipleLines': in_multi, 'InternetService': in_internet,
        'OnlineSecurity': in_sec, 'OnlineBackup': in_backup,
        'DeviceProtection': in_dev, 'TechSupport': in_support,
        'StreamingTV': in_tv, 'StreamingMovies': in_movie,
        'Contract': in_contract, 'PaperlessBilling': in_paper,
        'PaymentMethod': in_payment, 'MonthlyCharges': float(in_monthly),
        'TotalCharges': float(total_final)
    }
    df_input = pd.DataFrame([baris]).reindex(columns=fitur_asli)

    pipeline = models_data[in_model]['pipeline']
    proba = pipeline.predict_proba(df_input)[0][1]
    skor = round(proba * 100, 1)
    is_churn = proba >= in_threshold

    # Ambil vektor 17 komponen PCA
    X_prep = pipeline.named_steps['prep'].transform(df_input)
    X_pca = pipeline.named_steps['pca'].transform(X_prep)[0]

    st.divider()
    st.subheader(f"Hasil Evaluasi — {in_model}")

    col_r1, col_r2 = st.columns([1, 2])
    with col_r1:
        if is_churn:
            st.error("⚠️ STATUS: BERPOTENSI CHURN")
        else:
            st.success("✅ STATUS: PELANGGAN SETIA (LOYAL)")
        st.metric("Probabilitas Churn", f"{skor}%", delta=f"{round((proba - in_threshold) * 100, 1)}% dari threshold", delta_color="inverse")
        st.progress(min(proba, 1.0))

    with col_r2:
        if is_churn:
            kotak(isi="• <b>Tawarkan migrasi kontrak</b> 1–2 tahun dengan diskon khusus.<br>"
                      "• <b>Bundling Tech Support</b> gratis 3 bulan pertama.<br>"
                      "• <b>Sarankan pembayaran otomatis</b> (bank transfer / credit card).",
                  jenis="sebelum", judul="🎯 Tindakan Retensi yang Disarankan:")
        else:
            kotak(isi="• Profil loyalitas sehat, risiko sangat rendah.<br>"
                      "• Peluang <i>up-selling</i> layanan streaming / perlindungan perangkat.",
                  jenis="sesudah", judul="🎉 Saran Pengelolaan Akun:")

    with st.expander("🔬 Bukti Konsistensi PCA: Atribut yang Dibaca Model (17 Komponen)"):
        st.markdown(
            "Form di atas berisi **19 fitur asli**. Pipeline otomatis melakukan "
            "StandardScaler + One-Hot Encoding → **PCA 17 komponen**. "
            "Vektor berikut adalah 17 angka yang benar-benar masuk ke model:"
        )
        df_pca = pd.DataFrame({'Komponen': [f"PC{i}" for i in range(1, 18)], 'Nilai': X_pca.round(3)})
        st.dataframe(df_pca, use_container_width=True, hide_index=True)
        fig_pca = px.bar(df_pca, x='Komponen', y='Nilai', title="Nilai 17 Komponen PCA untuk Pelanggan Ini",
                         color_discrete_sequence=['#2563EB'])
        fig_pca.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_pca, use_container_width=True)
