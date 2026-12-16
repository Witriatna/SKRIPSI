SkyAir — Prediksi Air Quality Index di Jabodetabek

Prediksi Air Quality Index di Jabodetabek dari Foto Digital Menggunakan SVR dan XGBoost

SkyAir merupakan aplikasi berbasis web yang dikembangkan untuk penelitian skripsi mengenai prediksi Air Quality Index (AQI) berdasarkan karakteristik visual foto langit. Aplikasi menggunakan Python dan Streamlit, dengan algoritma Support Vector Regression (SVR) dan Extreme Gradient Boosting (XGBoost).

Program menampilkan estimasi AQI dan kategori kualitas udara dari kedua model. Hasil tersebut merupakan prediksi penelitian, bukan pengukuran AQI resmi dan bukan pengganti alat pemantauan kualitas udara.

1. Fitur aplikasi

Home: informasi umum sistem dan dataset penelitian.

Prediksi: unggah foto langit, lakukan ekstraksi fitur, dan tampilkan hasil prediksi model SVR dan XGBoost.

Evaluasi: tampilkan hasil evaluasi model, grafik, dan metrik pengujian.

About: informasi metode dan tujuan pengembangan aplikasi.

Login dan Logout: autentikasi serta pembatasan akses administrator.

Kelola Dataset (Admin): menambahkan pasangan foto langit dan bukti AQI, mengelola metadata, meninjau, mengubah, serta menghapus data tambahan.

Pelatihan Ulang Model (Admin): melatih model kandidat menggunakan data tambahan yang memenuhi persyaratan tanpa menimpa model asli penelitian.

2. Metode penelitian

Tahapan prediksi meliputi:

Unggah foto digital langit.

Validasi format dan isi gambar.

Segmentasi area langit (sky segmentation).

Ekstraksi fitur dari area langit: statistik warna RGB dan HSV (mean dan standar deviasi), brightness, contrast, dan rasio contrast terhadap brightness.

Transformasi fitur menggunakan scaler yang sesuai dengan model terlatih.

Prediksi nilai AQI menggunakan SVR dengan kernel RBF dan XGBoost.

Penampilan hasil prediksi dan kategori AQI.

Pelatihan model menggunakan hyperparameter tuning dengan GridSearchCV dan pendekatan validasi silang berbasis kelompok lokasi (GroupKFold). Evaluasi regresi menggunakan MAE, RMSE, R², dan MAPE serta pembanding baseline. Informasi angka hasil pengujian dapat dilihat pada laporan skripsi dan halaman Evaluasi aplikasi.
4. Instalasi program

4.1 Unduh program

Buka repository:

https://github.com/Witriatna/SKRIPSI

Pilih Code → Download ZIP, kemudian ekstrak file dan buka folder program yang berisi app.py melalui Visual Studio Code.

Alternatif menggunakan Git:

git clone https://github.com/Witriatna/SKRIPSI.git
cd SKRIPSI

Jika app.py berada di subfolder, masuk ke subfolder tersebut terlebih dahulu.

4.2 Buat virtual environment dan instal library

Pastikan Python 3.12 telah terpasang. Buka terminal PowerShell pada folder program.

py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Gunakan versi library dari requirements.txt agar kompatibel dengan model yang telah dilatih. Hindari mengganti versi library atau model secara terpisah tanpa pengujian.

4.3 Siapkan file pendukung

Pastikan file model SVR dan XGBoost, scaler, urutan fitur, konfigurasi, serta file dataset/evaluasi yang diperlukan tersedia pada lokasi yang digunakan oleh kode program.

Jika file tersebut tidak disertakan dalam repository publik, mintalah tautan unduhan privat kepada pengembang dan pertahankan struktur folder asli. Jangan memindahkan atau mengganti nama file model tanpa menyesuaikan konfigurasi program.

4.4 Konfigurasi akses administrator

Untuk mengaktifkan fitur admin pada versi program yang menggunakan konfigurasi Streamlit Secrets, salin file .streamlit/secrets.example.toml menjadi .streamlit/secrets.toml (jika contoh tersedia). Isi kredensial admin lokal, misalnya:

[admin]
username = "GANTI_DENGAN_USERNAME_ADMIN"
password = "GANTI_DENGAN_PASSWORD_UNIK_MINIMAL_12_KARAKTER"

Ganti nilai contoh sebelum menggunakan aplikasi. Simpan kredensial secara privat dan jangan unggah secrets.toml ke GitHub.

Jika menggunakan versi yang mendukung PostgreSQL, konfigurasi koneksi database disimpan melalui Streamlit Secrets atau variabel lingkungan. Jangan mencantumkan URL koneksi berisi password pada dokumentasi publik.

5. Menjalankan program

Jalankan perintah berikut dari folder yang berisi app.py:

.\.venv\Scripts\python.exe -m streamlit run app.py

Buka alamat lokal yang ditampilkan pada terminal, biasanya:

http://localhost:8501

Aplikasi dapat dihentikan dengan menekan Ctrl+C pada terminal.

6. Manual penggunaan program

6.1 Melakukan prediksi AQI

Buka halaman Prediksi.

Unggah foto langit asli dalam format JPEG/JPG atau PNG.

Pastikan foto memiliki area langit yang cukup jelas dan dapat diproses.

Jalankan proses prediksi sesuai tombol yang tersedia.

Lihat hasil prediksi nilai AQI dan kategori dari SVR dan XGBoost.

Hasil prediksi dipengaruhi oleh kondisi pencahayaan, cuaca, karakteristik kamera, dan data pelatihan. Gunakan foto sebagaimana diambil, tanpa filter atau penambahan timestamp yang menutupi piksel langit.

6.2 Melihat evaluasi model

Buka halaman Evaluasi untuk melihat ringkasan hasil pengujian, metrik MAE, RMSE, R², MAPE, perbandingan dengan baseline, dan visualisasi yang tersedia pada versi program.

6.3 Login administrator

Buka menu Login.

Masukkan username dan password yang telah dikonfigurasi.

Setelah autentikasi berhasil, buka menu pengelolaan dataset atau pelatihan ulang.

Gunakan Logout setelah menyelesaikan pekerjaan.

6.4 Menambahkan dan mengelola dataset

Login sebagai administrator.

Buka menu Admin/Kelola Dataset.

Unggah foto langit dan foto bukti AQI yang sesuai.

Lengkapi informasi lokasi, tanggal, waktu, serta nilai AQI aktual.

Periksa kesesuaian pasangan foto dan metadata.

Simpan data, lalu lakukan peninjauan dan persetujuan sesuai fitur yang tersedia.

Gunakan fitur kelola dataset untuk melihat, memperbaiki, atau menghapus data tambahan.

6.5 Pelatihan ulang model

Pastikan data tambahan telah tersimpan, disetujui, dan memenuhi aturan kelayakan.

Buka menu Pelatihan Ulang/Retraining, lalu periksa data yang dapat digunakan.

Jalankan pelatihan ulang dan tunggu hingga proses selesai.

Periksa hasil evaluasi model kandidat.

Administrator dapat menggunakan kandidat untuk pengujian melalui opsi yang tersedia.

Data uji penelitian tidak boleh digunakan untuk melatih atau menentukan parameter kandidat. Model asli penelitian tetap dipertahankan; model kandidat tidak otomatis menggantikan model publik. Pengujian pada data independen diperlukan untuk menilai generalisasi model baru.

Khusus versi dengan fitur training otomatis: gunakan menu tambah data dan training otomatis. Versi ini memerlukan Tesseract OCR (bahasa Inggris) untuk membantu membaca bukti AQI. Instal Tesseract apabila fitur tersebut digunakan dan pastikan executable dapat ditemukan oleh aplikasi. OCR dapat salah baca, sehingga data tetap perlu diverifikasi. Jika training gagal setelah data tersimpan, gunakan menu Retraining untuk percobaan ulang.

Informasi pengembang

Nama: Witriatna Kosahi

NIM: 535220125

Program studi: Teknik Informatika

Universitas: Universitas Tarumanagara

Tahun: 2026

Repository: https://github.com/Witriatna/SKRIPSI

Website aplikasi: [Isi URL Streamlit setelah deployment berhasil]