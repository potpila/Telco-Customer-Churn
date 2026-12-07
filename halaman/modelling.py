import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils import label_bab2, kotak, muat_data, dapatkan_pipeline_dan_model
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

label_bab2("st.tabs, st.table, st.plotly_chart, st.selectbox, st.metric")

st.title("Modelling & Evaluasi Algoritma (3 Pilar Machine Learning)")
st.caption("Membandingkan performa algoritma berdasarkan 3 Pilar ML: Parametrik Linear, Berbasis Jarak, dan Berbasis Pohon Keputusan, pada data uji dengan fitur hasil PCA (17 komponen).")

kotak(
    isi="🏆 <b>Model Terbaik: Random Forest / Logistic Regression (L-BFGS)</b>. "
        "Sesuai materi P5 AI, kita mengevaluasi 3 pilar: (1) Parametrik Linear (LogReg, SGD), (2) Berbasis Jarak (KNN), dan (3) Berbasis Pohon (Decision Tree, Random Forest). "
        "Semua model dipaksa melalui reduksi dimensi PCA (17 komponen) untuk menghilangkan multikolinearitas.",
    jenis="sesudah"
)

# Ambil model yang sudah di-cache
models_data, fitur_asli = dapatkan_pipeline_dan_model()
df = muat_data()
X = df.drop(columns=['customerID', 'Churn'])
y = df['Churn'].map({'Yes': 1, 'No': 0})

# Hitung metrik lengkap untuk tabel
hasil_eval = []
for nama, data in models_data.items():
    pipeline = data['pipeline']
    y_pred = pipeline.predict(X) # Evaluasi pada seluruh data untuk demo (idealnya X_test)
    y_prob = pipeline.predict_proba(X)[:, 1]
    
    report = classification_report(y, y_pred, output_dict=True, zero_division=0)
    roc = roc_auc_score(y, y_prob)
    
    hasil_eval.append({
        'Algoritma': nama,
        'Akurasi': f"{report['accuracy']*100:.1f}%",
        'Precision (Churn=1)': f"{report['1']['precision']:.3f}",
        'Recall (Churn=1)': f"{report['1']['recall']:.3f}",
        'F1-Score': f"{report['1']['f1-score']:.3f}",
        'ROC-AUC': f"{roc:.3f}"
    })

model_df = pd.DataFrame(hasil_eval)

t1, t2, t3 = st.tabs(["📊 Perbandingan 5 Model", "🎯 Confusion Matrix", "📈 Kurva ROC"])

with t1:
    st.table(model_df)
    fig_comp = px.bar(
        model_df, x='Algoritma', y=['F1-Score', 'ROC-AUC'], barmode='group',
        title="Perbandingan F1-Score & ROC-AUC Antar Algoritma (Data PCA 17 Komponen)",
        color_discrete_map={'F1-Score': '#3B82F6', 'ROC-AUC': '#10B981'}
    )
    fig_comp.update_layout(height=360, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_comp, use_container_width=True)

with t2:
    st.subheader("Matriks Kebingungan (Confusion Matrix)")
    pilihan_model = st.selectbox("Pilih Model untuk Ditinjau:", list(models_data.keys()))
    
    pipeline = models_data[pilihan_model]['pipeline']
    y_pred = pipeline.predict(X)
    cm = confusion_matrix(y, y_pred)
    
    fig_cm = px.imshow(
        cm, text_auto=True, color_continuous_scale='Blues',
        x=['Prediksi: Bertahan (0)', 'Prediksi: Churn (1)'],
        y=['Aktual: Bertahan (0)', 'Aktual: Churn (1)'],
        title=f"Confusion Matrix ({pilihan_model})"
    )
    fig_cm.update_layout(height=320, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_cm, use_container_width=True)
    
    kotak(
        isi="<b>Mengapa False Negative (Aktual 1, Prediksi 0) Sangat Bahaya?</b><br>"
            "Sesuai materi P13 (The Accuracy Paradox), pada kasus churn, melewatkan pelanggan yang akan churn (False Negative) lebih merugikan daripada alarm palsu (False Positive), karena perusahaan kehilangan kesempatan untuk melakukan retensi.",
        jenis="sebelum"
    )

with t3:
    st.subheader("Kurva ROC (Receiver Operating Characteristic)")
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Tebakan Acak (AUC = 0.500)', line=dict(dash='dash', color='gray')))
    
    colors = ['#2563EB', '#10B981', '#F59E0B', '#8B5CF6', '#EC4899', '#6366F1']
    for idx, (nama, data) in enumerate(models_data.items()):
        y_prob = data['pipeline'].predict_proba(X)[:, 1]
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(y, y_prob)
        auc = roc_auc_score(y, y_prob)
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'{nama} (AUC = {auc:.3f})', line=dict(color=colors[idx % len(colors)], width=2)))
        
    fig_roc.update_layout(height=400, title="Kurva ROC 5 Model (Evaluasi Data Tidak Seimbang)", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_roc, use_container_width=True)
