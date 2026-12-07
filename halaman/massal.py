import streamlit as st
import pandas as pd
from utils import muat_data, dapatkan_pipeline_dan_model, label_bab2, kotak

label_bab2("st.selectbox, st.slider, st.file_uploader, st.dataframe, st.download_button, st.metric")

st.title("Prediksi Massal (CSV)")
st.caption("Unggah file CSV berisi banyak pelanggan, lalu unduh hasil prediksinya.")

models_data, fitur_asli, X_test, y_test = dapatkan_pipeline_dan_model()

if not models_data:
    st.error("Model tidak dapat dilatih.")
    st.stop()

c1, c2 = st.columns(2)
with c1:
    in_model = st.selectbox("Model", list(models_data.keys()))
with c2:
    in_threshold = st.slider("Threshold churn", 0.10, 0.90, 0.50, 0.05)

with st.expander("Kolom yang dibutuhkan"):
    st.write(", ".join(fitur_asli))

use_example = st.checkbox("Tidak punya file? Pakai 300 baris contoh dari dataset")
uploaded = st.file_uploader("Unggah file CSV", type=["csv"])

df_user = None
if use_example:
    df_user = muat_data().drop(columns=['customerID', 'Churn']).sample(300, random_state=42).reset_index(drop=True)
elif uploaded is not None:
    try:
        df_user = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Gagal membaca CSV: {e}")

if df_user is not None:
    # Isi kolom yang hilang dengan nilai aman
    for col in fitur_asli:
        if col not in df_user.columns:
            if col in ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']:
                df_user[col] = 0
            else:
                df_user[col] = 'No'
    df_user = df_user.reindex(columns=fitur_asli)

    pipeline = models_data[in_model]['pipeline']
    with st.spinner("Memproses prediksi..."):
        proba = pipeline.predict_proba(df_user)[:, 1]

    hasil = df_user.copy()
    hasil['Probabilitas Churn (%)'] = (proba * 100).round(2)
    hasil['Status'] = ["⚠️ Berisiko Churn" if p >= in_threshold else "✅ Loyal" for p in proba]

    total_p = len(hasil)
    total_churn = int((proba >= in_threshold).sum())
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Data", total_p)
    m2.metric("Berisiko Churn", total_churn)
    m3.metric("Rasio Risiko", f"{(total_churn / total_p) * 100:.1f}%")

    st.subheader("Hasil Prediksi:")
    st.dataframe(hasil, use_container_width=True, height=400)
    st.download_button("📥 Unduh Hasil (.csv)", hasil.to_csv(index=False).encode('utf-8'), "hasil_prediksi_massal.csv", "text/csv")
else:
    kotak("Unggah file CSV atau centang contoh data untuk memulai.", jenis="info")
