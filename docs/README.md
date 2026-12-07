# Dokumentasi antarmuka Streamlit

[Halaman utama repositori](../README.md) · [Laporan studi kasus (PDF)](Manuscript-FINAL.pdf)

Demonstrasi ini memperlihatkan cara model FCM–ANFIS mengklasifikasikan profil ekspresi gen darah yang kompatibel dengan GSE63060. Gunakan keluaran sebagai skor keputusan model pada studi kasus.

## Menjalankan aplikasi

Jalankan perintah berikut dari direktori utama repositori dalam lingkungan Python yang ingin digunakan.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Buka alamat lokal yang ditampilkan Streamlit. Model terlatih dan data contoh tersedia di `outputs/streamlit/`.

## 1. Unggah data atau gunakan contoh

**Contoh GSE63060** langsung memuat satu sampel. **Unggah file** menerima CSV, TSV, TXT bertab, dan berkas gzip dengan satu atau beberapa sampel. Gunakan nilai yang sudah dinormalisasi pada skala GSE63060 dan sertakan seluruh 800 ID probe Illumina GPL6947 yang dipakai model. Matriks dapat disusun dengan probe sebagai baris atau sebagai judul kolom. Jika ID probe tersedia tetapi nilainya kosong, aplikasi mengisi nilai itu dengan median data pengembangan dan menampilkan jumlah imputasi.

Buka **Format masukan** dan pilih **Unduh contoh CSV** untuk memperoleh contoh susunan data dengan daftar probe yang diperlukan.

![Kontrol unggah, petunjuk format masukan, dan tombol unduh contoh CSV](screenshots/01-input.png)

## 2. Lihat hasil klasifikasi dan klaster FCM

Pilih sampel dan varian model. Bagian hasil menampilkan kelas prediksi, skor Sugeno, klaster dominan, dan derajat keanggotaan tertinggi. Tab **Klaster FCM** memperlihatkan keanggotaan terhadap lima klaster dan posisi sampel serta pusat klaster pada bidang PC1–PC2. Model menghitung keanggotaan menggunakan seluruh 10 komponen utama.

Pada contoh `GSM1539220`, varian GA memberi skor 0,961803 dan memprediksi Alzheimer. Keanggotaan tertinggi berada pada R2, yaitu 0,4765 setelah pembulatan.

![Prediksi, lima derajat keanggotaan FCM, dan proyeksi sampel pada PC1–PC2](screenshots/02-klaster-fcm.png)

## 3. Periksa fungsi Gaussian

Tab **Fungsi Gaussian** menampilkan lima kurva untuk varian terpilih. Titik pada setiap kurva menunjukkan aktivasi sampel pada jaraknya terhadap pusat aturan. Tabel merangkum lebar Gaussian, aktivasi, dan bobot aturan ternormalisasi.

![Lima fungsi Gaussian dengan titik aktivasi sampel dan tabel parameter](screenshots/03-fungsi-gaussian.png)

## 4. Telusuri inferensi ANFIS

Tab **Inferensi ANFIS** menampilkan bobot, skor lokal, dan kontribusi setiap aturan Sugeno. Hasil kali bobot dan skor lokal menghasilkan kontribusi aturan. Jumlah kelima kontribusi menghasilkan skor akhir. Tabel perbandingan menampilkan skor dan prediksi kedua varian dengan ambang 0,50. Panel **Skor komponen utama** menampilkan 10 nilai masukan PCA.

![Rincian lima aturan Sugeno, keluaran kedua varian, dan skor PCA](screenshots/04-inferensi-anfis.png)

## 5. Ekspor hasil beberapa sampel

Untuk unggahan dengan lebih dari satu sampel, aplikasi menampilkan ringkasan klaster dominan, keanggotaan, skor, dan prediksi bagi setiap sampel. **Unduh hasil CSV** mengekspor tabel tersebut sebagai `hasil_anfis.csv`.

Pada uji unggah dua sampel, kedua varian memprediksi Alzheimer untuk `GSM1539220`. Untuk `GSM1539349`, varian GA memberi skor 0,503453 dan memprediksi Alzheimer, sedangkan varian pembanding memberi skor 0,450476 dan memprediksi kontrol.

![Ringkasan unggahan dua sampel serta tombol unduh hasil CSV](screenshots/05-ringkasan-dan-ekspor.png)

Data contoh berasal dari [seri GSE63060 di NCBI Gene Expression Omnibus](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE63060). Uraian studi sumber tersedia pada [Sood dkk. (2015)](https://doi.org/10.1186/s13059-015-0750-x).
