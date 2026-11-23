import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from utils import muat_data, label_bab2, kotak

label_bab2("st.tabs, st.plotly_chart, st.selectbox, st.metric, st.map")

st.title("Eksplorasi Data (EDA)")
st.caption("Menganalisis faktor dan pola perilaku pelanggan yang memicu keputusan berhenti berlangganan (churn).")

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
    "🗺️ Sebaran Wilayah"
])

with t1:
    fig_pie = px.pie(
        df, names='Churn', title="Proporsi Status Churn (Timpang 73.5% vs 26.5%)",
        color='Churn', color_discrete_map={'Yes': '#EF4444', 'No': '#3B82F6'},
        hole=0.4
    )
    fig_pie.update_layout(height=380, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_pie, use_container_width=True)
    kotak("Mayoritas pelanggan tetap bertahan (73.5%). Model harus dievaluasi dengan F1-Score & ROC-AUC, bukan sekadar akurasi.", jenis="info")

with t2:
    kat = st.selectbox("Pilih Fitur Kategorikal:", ["Contract", "InternetService", "PaymentMethod", "TechSupport"])
    g_df = df.groupby([kat, 'Churn']).size().reset_index(name='Jumlah')
    fig_bar = px.bar(
        g_df, x=kat, y='Jumlah', color='Churn', barmode='group',
        color_discrete_map={'Yes': '#EF4444', 'No': '#3B82F6'},
        title=f"Distribusi Churn Berdasarkan {kat}"
    )
    fig_bar.update_layout(height=380, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_bar, use_container_width=True)

with t3:
    num = st.selectbox("Pilih Fitur Numerik:", ["tenure", "MonthlyCharges", "TotalCharges"])
    fig_box = px.box(
        df, x='Churn', y=num, color='Churn',
        color_discrete_map={'Yes': '#EF4444', 'No': '#3B82F6'},
        title=f"Distribusi {num} Berdasarkan Status Churn"
    )
    fig_box.update_layout(height=380, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_box, use_container_width=True)

with t4:
    corr = df[['tenure', 'MonthlyCharges', 'TotalCharges']].corr().round(2)
    fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale='Blues', title="Matriks Korelasi Fitur Numerik")
    fig_corr.update_layout(height=380, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_corr, use_container_width=True)
    kotak("<b>Tenure</b> berkorelasi negatif (-0.35) dengan Churn: makin lama pelanggan berlangganan, makin loyal.", jenis="info")

with t5:
    st.write("Simulasi pemetaan geografis pelanggan menggunakan koordinat acak (`st.map`):")
    map_df = pd.DataFrame(np.random.randn(250, 2) / [40, 40] + [34.05, -118.24], columns=['lat', 'lon'])
    st.map(map_df)

kotak(
    isi="• <b>Kontrak Month-to-month</b>: Tingkat churn mencapai 42.7% (vs kontrak 2 tahun hanya 2.8%).<br>"
        "• <b>Layanan Fiber Optic</b>: Churn mencapai 41.9% karena kombinasi biaya tinggi & ekspektasi jaringan.<br>"
        "• <b>Pembayaran Electronic Check</b>: Churn tertinggi di antara metode pembayaran (45.3%).<br>"
        "• <b>Tanpa Dukungan Teknis (Tech Support)</b>: Churn 41.6% dibanding pelanggan dengan Tech Support (15.2%).",
    jenis="sebelum",
    judul="🔍 Temuan Kunci EDA yang Wajib Diketahui Saat Presentasi:"
)
