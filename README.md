# 📡 Prediksi Churn Pelanggan Telco - Kelompok 1

Aplikasi Machine Learning Klasifikasi Biner berbasis web menggunakan framework Streamlit untuk mendeteksi potensi churn pelanggan pada dataset Telco Customer Churn.

## 👥 Kelompok 1 (Kelas 05TPLP011)
- **Aulia Fahri Husaeni** — NIM `241011401408`
- **Fauzan Ayub** — NIM `241011401409`
- **Muhamad Raihan Rizky Pratama** — NIM `241011401410`

*Teknik Informatika · Fakultas Ilmu Komputer · Universitas Pamulang*

---

## 🚀 Cara Menjalankan Aplikasi
1. Buka terminal pada folder `telco-churn-app`:
   ```bash
   cd telco-churn-app
   ```
2. Jalankan Streamlit:
   ```bash
   streamlit run app.py
   ```

---

## 🤖 Model yang Dibandingkan
1. **L-BFGS (Logistic Regression)** — Model Terbaik (F1: 0.701, ROC-AUC: 0.851)
2. **Logistic Regression (Liblinear)** — Baseline Coordinate Descent (F1: 0.697, ROC-AUC: 0.849)
3. **Stochastic Gradient Descent (SGD)** — Iterative Gradient Optimization (F1: 0.646, ROC-AUC: 0.835)
4. **K-Nearest Neighbors (KNN)** — Instance-based Distance Classifier (F1: 0.567, ROC-AUC: 0.795)
