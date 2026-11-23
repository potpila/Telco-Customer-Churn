import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils import label_bab2, kotak

label_bab2("st.columns, st.tabs, st.plotly_chart, st.table, st.metric")

st.title("Reduksi Dimensi dengan PCA")
st.caption("Principal Component Analysis (PCA) digunakan untuk meringkas 30 dimensi fitur hasil encoding tanpa mengorbankan variansi informasi penting.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Fitur Sebelum PCA", "30 Kolom")
c2.metric("Komponen Utama Terpilih", "17 PC")
c3.metric("Efisiensi Dimensi", "-43.3%")
c4.metric("Variansi Kumulatif", "95.12%")

t1, t2, t3 = st.tabs(["📉 Scree Plot & Kumulatif", "⚖️ Tabel Benchmark Model", "💡 Kesimpulan Analisis"])

with t1:
    komponen = [f"PC{i}" for i in range(1, 18)]
    var_indv = [33.0, 11.2, 8.5, 6.4, 5.2, 4.3, 3.8, 3.5, 3.1, 2.8, 2.5, 2.3, 2.1, 2.0, 1.8, 1.5, 1.12]
    var_cum = np.cumsum(var_indv)
    
    fig = go.Figure()
    fig.add_trace(go.Bar(x=komponen, y=var_indv, name="Variansi per PC (%)", marker_color="#3B82F6"))
    fig.add_trace(go.Scatter(x=komponen, y=var_cum, name="Kumulatif (%)", mode="lines+markers", line=dict(color="#EF4444", width=2)))
    fig.add_hline(y=95, line_dash="dash", line_color="green", annotation_text="Ambang Batas 95%")
    fig.update_layout(height=400, title="Scree Plot: Kontribusi Variansi Tiap Komponen", yaxis_title="Persentase Variansi (%)", margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)
    kotak("Dengan mempertahankan 17 dari 30 fitur, kita berhasil menjaga <b>95.12%</b> variansi total data.", jenis="info")

with t2:
    st.subheader("Perbandingan Kinerja Model L-BFGS: Tanpa PCA vs Setelah PCA")
    bench_df = pd.DataFrame({
        'Metrik Evaluasi': ['Jumlah Fitur', 'Akurasi', 'Recall (Churn)', 'F1-Score', 'ROC-AUC', 'Waktu Training'],
        'Tanpa PCA (30 Fitur)': ['30 Kolom', '80.20%', '75.40%', '0.7012', '0.8512', '1.0x (Baseline)'],
        'Dengan PCA (17 PC)': ['17 Kolom', '79.10%', '71.80%', '0.6720', '0.8425', '0.65x (Lebih Cepat)'],
        'Selisih / Dampak': ['-43.3% Dimensi', '-1.10%', '-3.60%', '-0.0292', '-0.0087 (Sangat Stabil)', '35% Lebih Efisien']
    })
    st.table(bench_df)

with t3:
    kotak(
        isi="• <b>Daya Tahan Model</b>: Nilai ROC-AUC hanya turun <b>0.0087</b> (dari 0.8512 ke 0.8425), membuktikan kemampuan diskriminasi model tetap sangat kuat.<br>"
            "• <b>Efisiensi Komputasi</b>: Pengurangan 43.3% dimensi mempercepat waktu komputasi gradien dan konvergensi solver optimasi.<br>"
            "• <b>Trade-off Interpretasi</b>: Komponen PCA berupa kombinasi linier abstrak, sehingga untuk simulasi input prediksi interaktif tetap digunakan fitur asli.",
        jenis="sesudah",
        judul="📌 Ringkasan Penting PCA untuk Bahan Presentasi:"
    )
