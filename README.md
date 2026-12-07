# Klasifikasi Alzheimer Berdasarkan Ekspresi Gen Darah Menggunakan ANFIS Berbasis Fuzzy C-means dengan Estimasi Parameter melalui Algoritma Genetika

Disusun untuk memenuhi Tugas Proyek Besar Mata Kuliah **Komputasi Lunak** (MIK1624724)

|Identitas| Penulis|
|---|------------------------------|
|Nama| Maulana Ghazzam Adil Al Faiq|
|NIM|24060124130083|

> __**Terafiliasi dengan:**__\
> **Departemen Informatika/Ilmu Komputer**\
> **Fakultas Sains dan Matematika**\
> **Universitas Diponegoro**

## Tentang Studi Kasus Ini
Studi kasus ini membandingkan dua penetapan lebar Gaussian pada model Sugeno untuk mengklasifikasikan kasus Alzheimer dan kontrol dengan fungsi kognitif normal pada GSE63060. Kedua varian memakai prapemrosesan ANOVA–PCA, lima pusat Fuzzy C-Means, dan konsekuen yang diestimasi dengan regresi ridge. Varian GA menala pengali lebar Gaussian.

## Jalankan demo Streamlit

Lingkungan yang digunakan untuk menguji demo adalah Python 3.13.7 dan Streamlit 1.68.0. Jalankan dari direktori proyek.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Di macOS atau Linux, gunakan `.venv/bin/python` untuk dua perintah terakhir. Pilih **Contoh GSE63060** pada aplikasi. Model terlatih dan CSV contoh berada di `outputs/streamlit/`.

Lihat [dokumentasi dan tangkapan layar](docs/streamlit/README.md) untuk format unggahan, visualisasi klaster FCM, fungsi Gaussian, rincian aturan Sugeno, dan ekspor CSV.

## Reproduksi eksperimen

1. Siapkan matriks ekspresi sesuai [panduan data](dataset/README.md).
2. Pasang dependensi notebook dengan `python -m pip install -r requirements-notebook.txt` dalam lingkungan proyek.
3. Buka [notebook.ipynb](notebook.ipynb) dengan JupyterLab, pilih kernel lingkungan proyek, lalu jalankan semua sel. Pada Windows, JupyterLab dapat dibuka dari root dengan `.\.venv\Scripts\python.exe -m jupyterlab`.
4. Untuk membangun ulang aset demo dari hasil notebook, jalankan `python prepare_streamlit_data.py` dari direktori proyek. Skrip juga menulis partisi data ke `dataset/split/`.

Pada validasi silang pengembangan, rerata akurasi seimbang adalah 77,14% untuk pembanding dan 80,16% untuk varian GA. Kedua varian memperoleh 83,99% akurasi seimbang dan 0,8998 ROC-AUC pada 50 peserta uji historis. Evaluasi ini memakai kembali lipatan pemilihan konfigurasi dan partisi uji terdahulu, sehingga hasilnya merupakan perbandingan retrospektif dalam GSE63060.

## Berkas yang diperbarui bersama

| Saat berubah | Perbarui |
| --- | --- |
| Alur pelatihan, seleksi probe, atau parameter | `notebook.ipynb`, `prepare_streamlit_data.py`, lalu bangun ulang `outputs/streamlit/` |
| Skema masukan, keluaran, atau antarmuka | `streamlit_app.py`, `anfis_inference.py`, atau `anfis_plots.py` sesuai perubahan, lalu perbarui dokumentasi di `docs/streamlit/` |
| Dependensi | `requirements.txt` untuk demo dan `requirements-notebook.txt` untuk eksperimen |
| Sumber atau versi data | `dataset/README.md` dan pemetaan metadata jika berubah |
