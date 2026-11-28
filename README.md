# Klasifikasi Daun dengan TensorFlow Datasets PlantVillage

## Perubahan dataset
Notebook Colab kini mengambil dataset `plant_village` langsung dari TensorFlow Datasets (TFDS). Tidak perlu mengunggah ZIP atau mengatur folder dataset.

**Penting:** PlantVillage memiliki 38 kelas kombinasi tanaman dan kondisi/penyakit daun, bukan lima kelas jenis daun (mangga, jambu biji, pepaya, pisang, singkong). Aplikasi memprediksi kelas PlantVillage tersebut. Jika tugas wajib mendeteksi lima spesies tadi, diperlukan dataset lain yang memiliki kelima kelas itu.

## File proyek
- `Google_Colab/Training_PlantVillage.ipynb`: notebook Colab mandiri untuk mengunduh dataset, melatih, mengevaluasi, dan menyimpan model.
- `train_model.py`: script pelatihan lokal mandiri dengan TFDS; tidak dipanggil oleh notebook.
- `app.py`: aplikasi Streamlit untuk prediksi.
- `requirements.txt`: dependensi.
- `model_daun.keras` dan `labels.json`: dihasilkan setelah pelatihan, tidak disertakan.

## Google Colab
1. Unggah dan buka `Google_Colab/Training_PlantVillage.ipynb` di Colab.
2. Pilih Runtime > Change runtime type > T4 GPU (jika tersedia).
3. Jalankan sel berurutan. Colab memerlukan internet untuk mengunduh dataset dan bobot ImageNet.
4. Di akhir notebook, unduh `model_daun.keras` dan `labels.json`.
5. Letakkan kedua file bersama `app.py` untuk menjalankan Streamlit.

## Pelatihan lokal (opsional)
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train_model.py --epochs 10 --output_dir .
```
Script ini juga mengunduh PlantVillage via TFDS.

## Jalankan aplikasi lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy Streamlit Community Cloud
Unggah `app.py`, `requirements.txt`, `model_daun.keras`, dan `labels.json` ke repository GitHub. Hubungkan repository di https://share.streamlit.io/ dan pilih `app.py` sebagai entry point. Jika file model terlalu besar untuk GitHub, gunakan Git LFS atau penyimpanan artefak yang sesuai; periksa batas ukuran hosting. Jangan commit token atau kredensial.

## Catatan
- Pembagian data notebook: 80% train, 10% validation, 10% test dari split train TFDS.
- Preprocessing `[-1,1]` ada di dalam model. Streamlit mengirim RGB 224x224 bernilai 0–255.
- Akurasi tidak dapat dipastikan sebelum pelatihan. PlantVillage memiliki kondisi gambar relatif terkontrol sehingga performa foto lapangan dapat berbeda.
