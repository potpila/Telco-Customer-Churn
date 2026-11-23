import streamlit as st
import pandas as pd
from utils import label_bab2, kotak, hitung_risiko

label_bab2("st.file_uploader, st.dataframe, st.download_button, st.metric, st.columns")

st.title("Prediksi Massal (Batch Prediction via CSV)")
st.caption("Unggah berkas data pelanggan (CSV) untuk melakukan inferensi probabilitas churn secara serentak dengan model L-BFGS.")

# Template Sampel CSV
sample_df = pd.DataFrame({
    'customerID': ['CUST-001', 'CUST-002', 'CUST-003', 'CUST-004', 'CUST-005'],
    'tenure': [2, 45, 12, 70, 5],
    'Contract': ['Month-to-month', 'Two year', 'Month-to-month', 'Two year', 'One year'],
    'MonthlyCharges': [89.5, 45.0, 75.0, 20.0, 60.0],
    'InternetService': ['Fiber optic', 'DSL', 'Fiber optic', 'No Internet', 'DSL'],
    'PaymentMethod': ['Electronic check', 'Credit card', 'Bank transfer', 'Mailed check', 'Electronic check'],
    'TechSupport': ['No', 'Yes', 'No', 'No internet service', 'Yes']
})

col_t1, col_t2 = st.columns([2, 1])
with col_t1:
    st.write("Belum memiliki berkas uji? Unduh berkas template sampel di bawah ini:")
with col_t2:
    csv_sample = sample_df.to_csv(index=False).encode('utf-8')
    st.download_button("📄 Unduh Template CSV Sampel", csv_sample, "template_prediksi_telco.csv", "text/csv")

st.divider()

file_upload = st.file_uploader("📂 Unggah Berkas CSV Pelanggan:", type=["csv"])

if file_upload is not None:
    try:
        user_df = pd.read_csv(file_upload)
        st.success(f"Berkas berhasil dimuat: {len(user_df)} baris data pelanggan.")
        
        # Hitung risiko per baris
        hasil_risiko = []
        status_list = []
        for _, row in user_df.iterrows():
            r = hitung_risiko(
                row.get('tenure', 12),
                row.get('Contract', 'Month-to-month'),
                row.get('MonthlyCharges', 70.0),
                row.get('InternetService', 'Fiber optic'),
                row.get('PaymentMethod', 'Electronic check'),
                row.get('TechSupport', 'No')
            )
            hasil_risiko.append(f"{r}%")
            status_list.append("⚠️ Berisiko Churn" if r >= 50 else "✅ Loyal / Bertahan")
            
        user_df['Estimasi Risiko'] = hasil_risiko
        user_df['Status Prediksi'] = status_list
        
        # Ringkasan KPI
        total_p = len(user_df)
        total_churn = status_list.count("⚠️ Berisiko Churn")
        
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Data Diproses", f"{total_p}")
        c2.metric("Pelanggan Berisiko Churn", f"{total_churn}")
        c3.metric("Rasio Risiko", f"{(total_churn/total_p)*100:.1f}%")
        
        st.subheader("Hasil Prediksi Lengkap:")
        st.dataframe(user_df, use_container_width=True)
        
        hasil_csv = user_df.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Unduh Hasil Prediksi (.csv)", hasil_csv, "hasil_prediksi_massal.csv", "text/csv")
        
    except Exception as e:
        st.error(f"Gagal memproses berkas CSV: {e}")
else:
    kotak("Silakan unggah berkas CSV untuk memulai prediksi otomatis seluruh pelanggan.", jenis="info")
