import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import re

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


# Load assets
@st.cache_resource
def load_model_vectorizer():
    with open('stacking_classifier.pkl', 'rb') as f1:
        model = pickle.load(f1)
    with open('tfidf_vectorizer2.pkl', 'rb') as f2:
        vectorizer = pickle.load(f2)
    return model, vectorizer


@st.cache_data
def load_data():
    raw = pd.read_csv("combined_raw_data.csv")
    clean = pd.read_csv("processed_data.csv")
    return raw, clean


model, vectorizer = load_model_vectorizer()
raw_df, clean_df = load_data()

# Sidebar Navigation
st.sidebar.title("Navigasi")
page = st.sidebar.radio("Pilih Halaman", ["Home", "Pre-process Method", "Training and Test Evaluation", "Detection"])

# ---------------- Home ----------------
if page == "Home":
    st.title("📰 Fake News Detection App")
    st.markdown("""
    Selamat datang di aplikasi Deteksi berita palsu menggunakan model **Stacking Classifier** dengan teknik TF-IDF. Sistem ini dilatih dari kumpulan data berita dari berbagai sumber seperti Detik, Kompas, CNN, dan TurnBackHoax.

    #### Fitur:
    - Lihat teknik *preprocessing* yang digunakan.
    - Evaluasi hasil pelatihan dan pengujian model.
    - Lakukan deteksi terhadap teks baru.

    Dataset terdiri dari dua label utama:
    - `0`: Real/Valid News
    - `1`: Fake/Hoax News
    """)

# ---------------- Pre-process Method ----------------
elif page == "Pre-process Method":
    st.title("🧹 Pre-processing Method")

    st.subheader("Distribusi Kelas Sebelum dan Sesudah Preprocessing")
    col1, col2 = st.columns(2)
    with col1:
        pre_counts = raw_df['hoax'].value_counts()
        st.write("**Sebelum Preprocessing:**")
        st.write(pre_counts)
        fig1, ax1 = plt.subplots()
        ax1.pie(pre_counts, labels=['Real', 'Hoax'], autopct='%1.1f%%', colors=['#4caf50', '#f44336'])
        ax1.set_title("Pie Chart - Sebelum")
        st.pyplot(fig1)

    with col2:
        post_counts = clean_df['hoax'].value_counts()
        st.write("**Setelah Preprocessing:**")
        st.write(post_counts)
        fig2, ax2 = plt.subplots()
        ax2.pie(post_counts, labels=['Real', 'Hoax'], autopct='%1.1f%%', colors=['#4caf50', '#f44336'])
        ax2.set_title("Pie Chart - Sesudah")
        st.pyplot(fig2)

    st.subheader("Contoh Data Setelah Preprocessing")
    st.dataframe(clean_df.sample(5))

    st.markdown("Preprocessing melibatkan:")
    st.markdown("""
    - Penggabungan `judul` dan `summary`
    - Menghapus tag seperti `[FAKTA]`, `[BERITA]`
    - Case folding (semua lowercase)
    - Menghapus link dan karakter non-huruf
    - Tokenisasi dan whitespace normalization
    """)
    st.subheader("Step-by-Step Preprocessing")

    # Pilih indeks sampel yang ingin dilihat
    idx = st.slider("Pilih indeks data untuk dilihat prosesnya", 0, len(raw_df) - 1, 0)

    judul = raw_df.iloc[idx]['judul']
    summary = raw_df.iloc[idx]['summary']
    combined = f"{judul} {summary}"

    st.markdown("**1️⃣ Gabungan Judul + Summary**")
    st.code(combined)

    step_1 = re.sub(r"\[.*?\]", "", combined)
    st.markdown("**2️⃣ Hapus Tag seperti [FAKTA], [BERITA]**")
    st.code(step_1)

    step_2 = step_1.lower()
    st.markdown("**3️⃣ Case Folding (Lowercase)**")
    st.code(step_2)

    step_3 = re.sub(r"http\S+|www\S+|[^a-z\s]", "", step_2)
    st.markdown("**4️⃣ Hapus URL dan Karakter Non-Huruf**")
    st.code(step_3)

    step_4 = " ".join(step_3.split())
    st.markdown("**5️⃣ Tokenisasi & Whitespace Normalization**")
    st.code(step_4)


# ---------------- Evaluation ----------------
elif page == "Training and Test Evaluation":
    st.title("📊 Training and Test Evaluation")

    # TF-IDF dan train-test split
    X = vectorizer.transform(clean_df['clean_text'])
    y = clean_df['hoax']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    st.subheader("Classification Report")
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose())

    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Real', 'Hoax'], yticklabels=['Real', 'Hoax'],
                ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

    st.subheader("Distribusi Data Latih vs Uji")
    col1, col2 = st.columns(2)
    with col1:
        st.write("Train")
        st.bar_chart(pd.Series(y_train).value_counts())
    with col2:
        st.write("Test")
        st.bar_chart(pd.Series(y_test).value_counts())

# ---------------- Detection ----------------
elif page == "Detection":
    st.title("🔮 Fake News Detection")

    input_text = st.text_area("Masukkan teks berita yang ingin dideteksi", height=200)

    if st.button("Deteksi"):
        if not input_text.strip():
            st.warning("Mohon masukkan teks terlebih dahulu.")
        else:
            clean_input = input_text.lower()
            clean_input = re.sub(r'http\S+|www\S+', '', clean_input)
            clean_input = re.sub(r'[^a-z\s]', ' ', clean_input)
            clean_input = re.sub(r'\s+', ' ', clean_input).strip()

            vectorized = vectorizer.transform([clean_input])
            prediction = model.predict(vectorized)[0]
            proba = model.predict_proba(vectorized)[0]

            st.subheader("Hasil Deteksi:")
            label = "Hoax 🟥" if prediction == 1 else "Real ✅"
            st.markdown(f"**Deteksi:** {label}")
            st.markdown(f"**Probabilitas Real:** {proba[0] * 100:.2f}%")
            st.markdown(f"**Probabilitas Hoax:** {proba[1] * 100:.2f}%")
