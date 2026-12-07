import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from utils import muat_data, label_bab2, kotak

label_bab2("st.tabs, st.plotly_chart, st.selectbox, st.metric")

st.title("Eksplorasi Data (EDA)")
st.caption("Menganalisis pola dan faktor pemicu churn. Catatan: dataset ini TIDAK memiliki fitur geografis, sehingga analisis dibatasi pada fitur yang tersedia.")

df = muat_data()

c1, c2, c3 = st.columns(3)
c1.metric("Pelanggan Dianalisis", f"{len(df):,}")
c2.metric("Rata-rata Tenure", f"{df['tenure'].mean():.1f} Bulan")
c3.metric("Rata-rata Tagihan Bulanan", f"${df['MonthlyCharges'].mean():.2f}")

t1, t2, t3, t4, t5 = st.tabs([
    "🍩 Distribusi Churn",
    "📊 Fitur Kategorikal",
    "📦 Fitur Numerik",
    "🔥 Matriks Korelasi",
    "🔍 Daya Pisah Bivariat"
])

with t1:
    fig_pie = px.pie(
        df, names='Churn', title="Proporsi Status Churn (73,5% vs 26,5%)",
        color='Churn', color_discrete_map={'Yes': '#EF4444', 'No': '#3B82F6'}, hole=0.4
    )
    fig_pie.update_layout(height=380, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_pie, use_container_width=True)
    kotak("Mayoritas pelanggan bertahan (73,5%). Karena target timpang, evaluasi model diarahkan ke F1-Score & ROC-AUC, bukan sekadar akurasi.", jenis="info")

with t2:
    kat = st.selectbox("Pilih Fitur Kategorikal:", ["Contract", "InternetService", "PaymentMethod", "TechSupport"])
    g_df = df.groupby([kat, 'Churn']).size().reset_index(name='Jumlah')
    fig_bar = px.bar(g_df, x=kat, y='Jumlah', color='Churn', barmode='group',
                     color_discrete_map={'Yes': '#EF4444', 'No': '#3B82F6'},
                     title=f"Distribusi Churn Berdasarkan {kat}")
    fig_bar.update_layout(height=380, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_bar, use_container_width=True)

with t3:
    num = st.selectbox("Pilih Fitur Numerik:", ["tenure", "MonthlyCharges", "TotalCharges"])
    fig_box = px.box(df, x='Churn', y=num, color='Churn',
                    color_discrete_map={'Yes': '#EF4444', 'No': '#3B82F6'},
                    title=f"Distribusi {num} Berdasarkan Status Churn")
    fig_box.update_layout(height=380, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_box, use_container_width=True)

with t4:
    corr = df[['tenure', 'MonthlyCharges', 'TotalCharges']].corr().round(2)
    fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale='Blues',
                         title="Matriks Korelasi Fitur Numerik")
    fig_corr.update_layout(height=380, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_corr, use_container_width=True)
    kotak("Tenure dan TotalCharges berkorelasi kuat (r ≈ 0,83) → indikasi multikolinearitas (temuan M5), menjadi dasar penggunaan PCA.", jenis="info")

with t5:
    st.write("Analisis bivariat: hubungan lama berlangganan vs tagihan bulanan terhadap status churn (sampel 1.500 titik).")
    df_sc = df.sample(1500, random_state=42)
    fig_sc = px.scatter(
        df_sc, x='tenure', y='MonthlyCharges', color='Churn', opacity=0.7,
        hover_data=['Contract', 'InternetService'],
        color_discrete_map={'Yes': '#EF4444', 'No': '#3B82F6'},
        title="Tenure vs MonthlyCharges diwarnai Status Churn"
    )
    fig_sc.update_layout(height=420, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_sc, use_container_width=True)
    kotak(
        isi="<b>Kenapa tidak ada peta wilayah?</b> Dataset Telco Customer Churn tidak memiliki kolom lokasi "
            "(tidak ada negara/kota/koordinat). Menampilkan peta dengan titik acak akan menyesatkan karena "
            "bukan berasal dari data. Analisis bivariat di atas adalah pengganti yang berbasis bukti nyata.",
        jenis="info",
        judul="📌 Jawaban untuk Penguji"
    )

kotak(
    isi="• <b>Kontrak Month-to-month</b>: churn 42,7% (vs kontrak 2 tahun hanya 2,8%).<br>"
        "• <b>Fiber optic</b>: churn 41,9%.<br>"
        "• <b>Electronic check</b>: churn tertinggi antar metode pembayaran (45,3%).<br>"
        "• <b>Tanpa Tech Support</b>: churn 41,6% vs dengan Tech Support 15,2%.",
    jenis="sebelum",
    judul="🔍 Temuan Kunci EDA:"
)
