import json
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

ROOT=Path(__file__).resolve().parent
MODEL=ROOT/"model_daun.keras"; LABELS=ROOT/"labels.json"
st.set_page_config(page_title="Klasifikasi Daun PlantVillage",page_icon="🌿",layout="centered")

st.markdown("""
<style>
/* Latar belakang aplikasi */
.stApp {
    background: linear-gradient(180deg, #eaf5ec 0%, #ffffff 55%);
}

/* Warna teks utama */
.stApp,
.stApp p,
.stApp label,
.stApp span,
.stMarkdown,
.stMarkdown p,
[data-testid="stCaptionContainer"] {
    color: #26352b !important;
}

/* Judul */
h1, h2, h3 {
    color: #176b3a !important;
    font-weight: 700 !important;
}

/* Teks peringatan */
[data-testid="stAlert"] {
    background-color: #fff4cc !important;
    border: 1px solid #e6c65c !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #594500 !important;
}

/* Tombol */
div.stButton > button {
    background-color: #21834b !important;
    color: white !important;
    border: none !important;
    border-radius: 9px;
    font-weight: bold;
    padding: 10px 20px;
}

div.stButton > button:hover {
    background-color: #176b3a !important;
    color: white !important;
}

/* Area upload gambar */
[data-testid="stFileUploader"] {
    background-color: #f1f8f2 !important;
    border: 1px dashed #4b9563 !important;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stFileUploader"] p,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] label {
    color: #26352b !important;
}

/* Hasil prediksi */
[data-testid="stMetricValue"] {
    color: #176b3a !important;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_labels():
    if not MODEL.is_file(): raise FileNotFoundError("model_daun.keras tidak ditemukan.")
    if not LABELS.is_file(): raise FileNotFoundError("labels.json tidak ditemukan.")
    model=tf.keras.models.load_model(MODEL)
    labels=json.loads(LABELS.read_text(encoding="utf-8"))
    if len(labels)!=model.output_shape[-1]: raise ValueError("Jumlah label tidak cocok dengan output model.")
    return model,labels

st.title("🌿 Klasifikasi Daun Tanaman")
st.write("Unggah foto daun untuk memprediksi kelas tanaman dan kondisi/penyakit yang dikenali model PlantVillage.")
st.warning("Model ini menggunakan 38 kelas PlantVillage (kombinasi tanaman dan kondisi daun), bukan hanya lima jenis daun.")
try:
    model,labels=load_model_and_labels()
except Exception as e:
    st.error(f"Tidak dapat memuat model: {e}")
    st.info("Letakkan model_daun.keras dan labels.json di folder yang sama dengan app.py.")
    st.stop()

upload=st.file_uploader("Unggah gambar daun",type=["jpg","jpeg","png"])
if upload:
    try:
        image=Image.open(upload).convert("RGB")
        st.image(image,caption="Gambar yang diunggah",use_container_width=True)
        if st.button("Klasifikasikan gambar",type="primary"):
            image=image.resize((224,224))
            arr=np.expand_dims(np.asarray(image,dtype=np.float32),axis=0)
            probs=model.predict(arr,verbose=0)[0]
            idx=int(np.argmax(probs))
            st.success(f"Prediksi: {labels[idx].replace('___',' — ').replace('_',' ').replace('__',' ').title()}")
            st.metric("Skor keyakinan model",f"{float(probs[idx])*100:.2f}%")
            st.subheader("Probabilitas per kelas")
            for j in np.argsort(probs)[::-1][:10]:
                st.write(f"**{labels[j]}** — {probs[j]*100:.2f}%")
                st.progress(float(probs[j]))
            st.caption("Skor model bukan jaminan diagnosis. Foto lapangan dapat berbeda dari gambar dataset.")
    except (UnidentifiedImageError,OSError,ValueError) as e:
        st.error(f"Gambar tidak dapat diproses: {e}")
