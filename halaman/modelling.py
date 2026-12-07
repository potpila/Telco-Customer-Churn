import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, classification_report
from utils import label_bab2, kotak, dapatkan_pipeline_dan_model, PILAR_ML

label_bab2("st.tabs, st.table, st.plotly_chart, st.selectbox, st.metric")

st.title("Modelling & Evaluasi Algoritma (3 Pilar Machine Learning)")
st.caption("Membandingkan 5 algoritma 3 Pilar ML pada data uji (1.409 baris). Model Linear & Jarak diproses via PCA 17 komponen; model Pohon memakai fitur encoding langsung (scale-invariant).")

models_data, fitur_asli, X_test, y_test = dapatkan_pipeline_dan_model()

if not models_data:
    st.error("Model tidak dapat dilatih. Silakan periksa dataset.")
    st.stop()

# Hitung metrik
df_eval_rows = []
for nama, data in models_data.items():
    pl = data['pipeline']
    y_pred = pl.predict(X_test)
    y_prob = pl.predict_proba(X_test)[:, 1]
    rep = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    df_eval_rows.append({
        'Algoritma': nama,
        'Pilar': PILAR_ML.get(nama, ''),
        'Akurasi': rep['accuracy'],
        'Precision (Churn=1)': rep['1']['precision'],
        'Recall (Churn=1)': rep['1']['recall'],
        'F1-Score': rep['1']['f1-score'],
        'ROC-AUC': roc_auc_score(y_test, y_prob),
    })

df_eval = pd.DataFrame(df_eval_rows)
terbaik = df_eval.loc[df_eval['F1-Score'].idxmax()]

kotak(
    isi=f"🏆 <b>Model Terbaik (F1-Score): {terbaik['Algoritma']}</b> (Pilar {PILAR_ML[terbaik['Algoritma']]}) — "
        f"<b>F1 {terbaik['F1-Score']:.3f}</b>, ROC-AUC {terbaik['ROC-AUC']:.3f} pada data uji. "
        f"Catatan arsitektur: model <b>Parametrik Linear & Berbasis Jarak</b> melewati <b>PCA 17 komponen</b> "
        f"untuk mengatasi multikolinearitas (M5, P4), sedangkan model <b>Berbasis Pohon</b> memakai fitur hasil "
        f"encoding langsung karena tree-based kebal skala & multikolinearitas (P5). "
        f"Seluruh evaluasi adil: hanya pada <b>data uji</b> (M1) dengan metrik F1 sesuai paradoks akurasi (P13).",
    jenis="sesudah"
)

t1, t2, t3 = st.tabs(["📊 Perbandingan 5 Model", "🎯 Confusion Matrix", "📈 Kurva ROC"])

with t1:
    tabel = df_eval.copy()
    for col in ['Akurasi', 'Precision (Churn=1)', 'Recall (Churn=1)', 'F1-Score', 'ROC-AUC']:
        tabel[col] = tabel[col].map(lambda v: f"{v:.3f}")
    st.table(tabel)

    fig_comp = px.bar(
        df_eval, x='Algoritma', y=['F1-Score', 'ROC-AUC'], barmode='group',
        title="Perbandingan F1-Score & ROC-AUC Antar 5 Algoritma (Data Uji, PCA 17 Komponen)",
        color_discrete_map={'F1-Score': '#3B82F6', 'ROC-AUC': '#10B981'}
    )
    fig_comp.update_layout(height=360, margin=dict(l=20, r=20, t=40, b=20), yaxis_range=[0, 1])
    st.plotly_chart(fig_comp, use_container_width=True)

with t2:
    st.subheader("Matriks Kebingungan (Confusion Matrix)")
    pilihan_model = st.selectbox("Pilih Model untuk Ditinjau:", list(models_data.keys()))
    pipeline = models_data[pilihan_model]['pipeline']
    y_pred = pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    col_cm1, col_cm2 = st.columns(2)
    with col_cm1:
        fig_cm = px.imshow(
            cm, text_auto=True, color_continuous_scale='Blues',
            x=['Prediksi: Bertahan (0)', 'Prediksi: Churn (1)'],
            y=['Aktual: Bertahan (0)', 'Aktual: Churn (1)'],
            title=f"Confusion Matrix ({pilihan_model})"
        )
        fig_cm.update_layout(height=320, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_cm, use_container_width=True)
    with col_cm2:
        st.metric("True Positive (Churn Terdeteksi)", f"{cm[1, 1]} Pelanggan")
        st.metric("False Negative (Churn Terlewat)", f"{cm[1, 0]} Pelanggan")
        kotak(
            isi="<b>Mengapa False Negative Sangat Berbahaya?</b><br>"
                "Sesuai materi P13 (The Accuracy Paradox), melewatkan pelanggan yang akan churn (Error Tipe II) "
                "berarti tim retensi tidak bertindak dan pelanggan pasti hilang. Karena itu evaluasi memakai "
                "F1-Score & ROC-AUC, bukan akurasi mentah.",
            jenis="sebelum"
        )

with t3:
    st.subheader("Kurva ROC (Receiver Operating Characteristic)")
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Tebakan Acak (AUC = 0,500)',
                                 line=dict(dash='dash', color='gray')))
    colors = ['#2563EB', '#F59E0B', '#8B5CF6', '#EC4899', '#10B981']
    for idx, (nama, data) in enumerate(models_data.items()):
        y_prob = data['pipeline'].predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'{nama} (AUC = {auc:.3f})',
                                     line=dict(color=colors[idx % len(colors)], width=2)))
    fig_roc.update_layout(height=420, title="Kurva ROC 5 Model (Evaluasi Data Uji)",
                          xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                          margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_roc, use_container_width=True)
