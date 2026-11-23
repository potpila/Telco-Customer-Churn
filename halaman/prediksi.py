import streamlit as st
from utils import label_bab2, kotak, hitung_risiko

label_bab2("st.form, st.slider, st.selectbox, st.radio, st.progress, st.metric, st.form_submit_button")

st.title("Prediksi Satu Pelanggan (Simulasi Interaktif)")
st.caption("Uji probabilitas risiko churn menggunakan bobot estimasi optimal model L-BFGS secara instan.")

# Preset Cepat untuk Presentasi
skenario = st.radio(
    "💡 Pilih Skenario Demo Cepat:",
    options=["Kustom Sendiri", "Contoh 1: Pelanggan Baru Berisiko Tinggi", "Contoh 2: Pelanggan Setia Risiko Rendah"],
    horizontal=True
)

# Nilai default berdasarkan skenario
if skenario == "Contoh 1: Pelanggan Baru Berisiko Tinggi":
    def_tenure, def_contract, def_monthly = 3, "Month-to-month", 85.0
    def_internet, def_payment, def_support = "Fiber optic", "Electronic check", "No"
elif skenario == "Contoh 2: Pelanggan Setia Risiko Rendah":
    def_tenure, def_contract, def_monthly = 48, "Two year", 45.0
    def_internet, def_payment, def_support = "DSL", "Credit card", "Yes"
else:
    def_tenure, def_contract, def_monthly = 12, "Month-to-month", 65.0
    def_internet, def_payment, def_support = "Fiber optic", "Electronic check", "No"

with st.form("form_prediksi"):
    col1, col2 = st.columns(2)
    with col1:
        in_tenure = st.slider("Lama Berlangganan / Tenure (Bulan):", 0, 72, def_tenure)
        in_contract = st.selectbox("Jenis Kontrak:", ["Month-to-month", "One year", "Two year"], index=["Month-to-month", "One year", "Two year"].index(def_contract))
        in_monthly = st.slider("Tagihan Bulanan ($):", 18.0, 120.0, def_monthly)
        
    with col2:
        in_internet = st.selectbox("Layanan Internet:", ["Fiber optic", "DSL", "No Internet"], index=["Fiber optic", "DSL", "No Internet"].index(def_internet))
        in_payment = st.selectbox("Metode Pembayaran:", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], index=["Electronic check", "Mailed check", "Bank transfer", "Credit card"].index(def_payment))
        in_support = st.selectbox("Dukungan Teknis (Tech Support):", ["No", "Yes", "No internet service"], index=["No", "Yes", "No internet service"].index(def_support))
        
    in_threshold = st.slider("Ambang Batas Keputusan (Threshold %):", 10, 90, 50, help="Menurunkan threshold akan meningkatkan sensitivitas deteksi churn (lebih berhati-hati).")
    
    tombol_submit = st.form_submit_button("🔮 Hitung Estimasi Risiko Churn (L-BFGS)", type="primary", use_container_width=True)

if tombol_submit:
    skor_risiko = hitung_risiko(in_tenure, in_contract, in_monthly, in_internet, in_payment, in_support)
    is_churn = skor_risiko >= in_threshold
    
    st.divider()
    st.subheader("Hasil Evaluasi Model L-BFGS:")
    
    col_res1, col_res2 = st.columns([1, 2])
    with col_res1:
        if is_churn:
            st.error("⚠️ STATUS: BERPOTENSI CHURN")
        else:
            st.success("✅ STATUS: PELANGGAN SETIA (LOYAL)")
            
        st.metric("Skor Risiko Churn", f"{skor_risiko}%", delta=f"{skor_risiko - in_threshold}% dari threshold", delta_color="inverse")
        st.progress(skor_risiko / 100.0)
        
    with col_res2:
        if is_churn:
            kotak(
                isi="• <b>Tawarkan Migrasi Kontrak</b>: Berikan diskon khusus untuk komitmen kontrak 1 atau 2 tahun.<br>"
                    "• <b>Bundling Dukungan Teknis</b>: Tambahkan gratis 3 bulan Tech Support untuk meningkatkan kepuasan layanan.<br>"
                    "• <b>Review Metode Pembayaran</b>: Sarankan pembayaran otomatis (Credit Card / Bank Transfer) dengan cashback.",
                jenis="sebelum",
                judul="🎯 Tindakan Retensi yang Disarankan:"
            )
        else:
            kotak(
                isi="• Pelanggan memiliki profil loyalitas yang sehat dan risiko churn sangat rendah.<br>"
                    "• Peluang <i>up-selling</i> layanan streaming atau paket perlindungan perangkat.",
                jenis="sesudah",
                judul="🎉 Saran Pengelolaan Akun Pelanggan:"
            )
