import streamlit as st
import pandas as pd
from utils import muat_data, dapatkan_pipeline_dan_model, label_bab2, kotak

label_bab2("st.file_uploader, st.dataframe, st.download_button, st.metric, st.columns")

st.title("Prediksi Massal (Batch Prediction via CSV)")
st.caption("Unggah berkas data pelanggan (CSV) untuk melakukan inferensi probabilitas churn menggunakan model Machine Learning (PCA 17 Komponen + Random Forest).")

# 1. Ambil model yang sudah dilatih dan daftar kolom fitur asli yang dibutuhkan
models_data, fitur_asli = dapatkan_pipeline_dan_model()

# 2. Buat template yang mudah diisi user (hanya kolom fitur asli, tanpa customerID dan Churn)
# Kita ambil 1 baris data asli sebagai contoh struktur, lalu user bisa mengeditnya di Excel
df_contoh = muat_data().drop(columns=['customerID', 'Churn']).head(1)

col_t1, col_t2 = st.columns([2, 1])
with col_t1:
    st.write("Belum memiliki berkas uji? Unduh berkas template sampel di bawah ini, isi data pelanggan Anda di Excel/Spreadsheet, lalu unggah kembali.")
with col_t2:
    csv_template = df_contoh.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📄 Unduh Template CSV Sampel", 
        data=csv_template, 
        file_name="template_prediksi_telco.csv", 
        mime="text/csv"
    )

st.divider()

file_upload = st.file_uploader("📂 Unggah Berkas CSV Pelanggan:", type=["csv"])

if file_upload is not None:
    try:
        # Baca file yang diupload user
        user_df = pd.read_csv(file_upload)
        
        # Validasi kolom dasar agar tidak error
        kolom_wajib = ['tenure', 'MonthlyCharges', 'Contract', 'InternetService', 'PaymentMethod', 'TechSupport']
        missing_cols = [col for col in kolom_wajib if col not in user_df.columns]
        
        if missing_cols:
            st.error(f"⚠️ Kolom berikut tidak ditemukan di file CSV Anda: `{', '.join(missing_cols)}`. Pastikan Anda menggunakan template yang disediakan.")
        else:
            st.success(f"Berkas berhasil dimuat: **{len(user_df)}** baris data pelanggan.")
            
            with st.spinner("⚙️ Sedang memproses prediksi menggunakan Pipeline Machine Learning (Preprocessing + PCA 17 + Random Forest)..."):
                
                # 3. Pastikan kelengkapan kolom sesuai dengan yang diharapkan pipeline
                # Jika user menghapus kolom tertentu di CSV, kita isi dengan nilai default yang aman
                for col in fitur_asli:
                    if col not in user_df.columns:
                        if col in ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']:
                            user_df[col] = 0  # Default numerik
                        else:
                            user_df[col] = 'No' # Default kategorikal
                
                # 4. Urutkan kolom persis seperti urutan data training (SANGAT PENTING untuk Pipeline)
                input_data = user_df.reindex(columns=fitur_asli)
                
                # 5. Lakukan Prediksi menggunakan Pipeline Pilihan (Random Forest sebagai representasi Tree-Based)
                pipeline_terpilih = models_data["Random Forest (Tree-Based)"]['pipeline']
                
                # predict_proba mengembalikan array [probabilitas_No, probabilitas_Yes]. Kita ambil index 1 (Yes/Churn)
                proba_churn = pipeline_terpilih.predict_proba(input_data)[:, 1]
                
            # 6. Format hasil ke dalam DataFrame
            user_df['Probabilitas Churn (%)'] = (proba_churn * 100).round(2)
            user_df['Status Prediksi'] = user_df['Probabilitas Churn (%)'].apply(
                lambda x: "⚠️ Berisiko Churn" if x >= 50.0 else "✅ Loyal / Bertahan"
            )
            
            # Ringkasan KPI Dashboard
            total_p = len(user_df)
            total_churn = (user_df['Status Prediksi'] == "⚠️ Berisiko Churn").sum()
            
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Data Diproses", f"{total_p}")
            c2.metric("Pelanggan Berisiko Churn", f"{total_churn}")
            c3.metric("Rasio Risiko", f"{(total_churn/total_p)*100:.1f}%")
            
            st.subheader("Hasil Prediksi Lengkap:")
            st.dataframe(user_df, use_container_width=True, height=400)
            
            # Tombol download hasil
            hasil_csv = user_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Unduh Hasil Prediksi (.csv)", 
                data=hasil_csv, 
                file_name="hasil_prediksi_massal_ml.csv", 
                mime="text/csv"
            )
            
    except Exception as e:
        st.error(f"Gagal memproses berkas CSV. Pastikan format dan tipe data sesuai dengan template. \n\n*Detail error: {e}*")
else:
    kotak(
        isi="Silakan unggah berkas CSV menggunakan template di atas untuk memulai prediksi otomatis berbasis Machine Learning yang telah melalui proses reduksi dimensi PCA.", 
        jenis="info"
    )
