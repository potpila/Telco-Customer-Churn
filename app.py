import streamlit as st
import os
from utils import pasang_tema

# ── 1. Konfigurasi Global Halaman ───────────────────────────────────────────
st.set_page_config(
    page_title="Telco Churn - Kelompok 1",
    page_icon="📡",
    layout="wide"
)

# ── 2. Terapkan Tema Visual Bersih & Perbaikan Margin Atas ──────────────────
pasang_tema()

# ── 3. Definisi Struktur Halaman (st.navigation) ────────────────────────────
# Mengadopsi arsitektur Streamlit modern dari saqialfaruq/telco-churn-app & DrkF0rest/wdbc-classification
if hasattr(st, "navigation"):
    halaman = {
        "Pengantar": [
            st.Page("halaman/beranda.py", title="Beranda", icon=":material/home:", default=True),
            st.Page("halaman/dataset.py", title="Tentang Dataset", icon=":material/database:"),
            st.Page("halaman/eda.py", title="Eksplorasi Data (EDA)", icon=":material/bar_chart:"),
        ],
        "Pengolahan & Model": [
            st.Page("halaman/preprocessing.py", title="Preprocessing", icon=":material/tune:"),
            st.Page("halaman/pca.py", title="Reduksi Dimensi (PCA)", icon=":material/scatter_plot:"),
            st.Page("halaman/modelling.py", title="Modelling & Evaluasi", icon=":material/model_training:"),
        ],
        "Penerapan": [
            st.Page("halaman/prediksi.py", title="Prediksi Satu Pelanggan", icon=":material/person_search:"),
            st.Page("halaman/massal.py", title="Prediksi Massal (CSV)", icon=":material/upload_file:"),
            st.Page("halaman/kesimpulan.py", title="Kesimpulan & Saran", icon=":material/task_alt:"),
        ],
    }

    nav = st.navigation(halaman)

    with st.sidebar:
        st.markdown("### 📡 Telco Churn Web")
        st.caption("Kelompok 1 · Kelas 05TPLP011\nTeknik Informatika · Universitas Pamulang")
        st.divider()

    nav.run()

else:
    # Mode cadangan jika dijalankan pada versi Streamlit lama (< 1.36)
    with st.sidebar:
        st.markdown("### 📡 Telco Churn Web")
        st.caption("Kelompok 1 · Kelas 05TPLP011")
        pilihan = st.selectbox(
            "Pilih Halaman:",
            [
                "Beranda", "Tentang Dataset", "Eksplorasi Data (EDA)",
                "Preprocessing", "Reduksi Dimensi (PCA)", "Modelling & Evaluasi",
                "Prediksi Satu Pelanggan", "Prediksi Massal (CSV)", "Kesimpulan & Saran"
            ]
        )
        st.divider()

    peta_halaman = {
        "Beranda": "halaman/beranda.py",
        "Tentang Dataset": "halaman/dataset.py",
        "Eksplorasi Data (EDA)": "halaman/eda.py",
        "Preprocessing": "halaman/preprocessing.py",
        "Reduksi Dimensi (PCA)": "halaman/pca.py",
        "Modelling & Evaluasi": "halaman/modelling.py",
        "Prediksi Satu Pelanggan": "halaman/prediksi.py",
        "Prediksi Massal (CSV)": "halaman/massal.py",
        "Kesimpulan & Saran": "halaman/kesimpulan.py",
    }
    
    berkas = peta_halaman.get(pilihan, "halaman/beranda.py")
    if os.path.exists(berkas):
        with open(berkas, "r", encoding="utf-8") as f:
            exec(f.read())
