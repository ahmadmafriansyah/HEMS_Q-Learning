# HEMS 900 VA dengan Q-learning

Aplikasi Streamlit untuk tujuh jenis beban awal, dua rentang permintaan per beban, pembatasan daya semu 900 VA, dan perbandingan biaya energi pada tarif awal Rp1.352/kWh.

## Menjalankan di komputer Rian

1. Ekstrak ZIP. Buka folder `HEMS_900VA` yang berisi `app.py`, `model.py`, dan `jalankan_windows.bat`.
2. Buka CMD di folder tersebut. Di File Explorer, klik bilah alamat, ketik `cmd`, lalu tekan Enter.
3. Pasang kebutuhan aplikasi dengan perintah berikut.

```bat
"C:\Python\WPy64-3.13.12.0\python\python.exe" -m pip install -r requirements.txt
```

4. Klik dua kali `jalankan_windows.bat`. Browser akan membuka dashboard. Alternatifnya, jalankan perintah berikut di CMD pada folder yang sama.

```bat
"C:\Python\WPy64-3.13.12.0\python\python.exe" -m streamlit run app.py
```

Biarkan CMD terbuka selama memakai dashboard. Gunakan Local URL yang ditampilkan CMD. Hentikan aplikasi melalui Ctrl+C di CMD. Jika aplikasi lama masih menggunakan port 8501, Streamlit dapat memilih port lain.

Pada komputer dengan lokasi Python berbeda, ubah nilai HEMS_PYTHON di `jalankan_windows.bat`.

## Mengisi konfigurasi

- Beban awal mencakup kipas, TV, rice cooker, lampu, charger laptop, charger HP, dan AC ½ PK.
- Semua nama, daya input per unit, jumlah unit, faktor daya, prioritas, dan jadwal dapat diubah. Tersedia tiga jenis beban tambahan melalui sidebar.
- Daya dan faktor daya contoh harus diganti dengan data nameplate atau hasil pengukuran. Daya AC diisi sebagai daya listrik input dalam W. Nilai daya rice cooker berlaku konstan sepanjang slot ON.
- Prioritas 1–5 memakai bobot 1, 2, 4, 8, 16. Angka 5 memberikan penalti kehilangan layanan paling tinggi. Pilihan Wajib ON menegakkan layanan sebagai batas keras. Rice cooker diberi contoh Wajib ON agar seluruh rentang memasaknya dilayani.
- Jam memiliki resolusi 15 menit. Interval memakai batas awal inklusif dan akhir eksklusif. Misalnya 07:00–08:00 menghasilkan satu jam permintaan.
- Interval 22:00–06:00 mencakup waktu malam sampai pagi. Interval 00:00–24:00 mencakup satu hari penuh. Jam mulai sama dengan jam selesai ditolak untuk mencegah arti ganda.
- Kedua interval digabung. Irisan waktu tidak dihitung dua kali.
- Setelah mengubah pengaturan, klik Jalankan Q-learning. Hasil sebelumnya diberi penanda apabila konfigurasi berubah.

## Arti jadwal dan estimasi bulanan

Interpretasi kebutuhan penelitian yang digunakan adalah mempertahankan jadwal input sebagai acuan tetap harian. Q-learning boleh memutus beban saat permintaan melampaui 900 VA berdasarkan prioritas dan aturan Wajib ON. Durasi yang diputus dilaporkan sebagai layanan yang tidak terpenuhi. Energi tersebut tidak dijadwalkan ulang.

Estimasi bulan mengulang satu profil harian sebanyak jumlah hari yang dipilih, dengan nilai awal 30 hari. Jadwal harian, profil daya konstan, tarif, dan kebijakan diasumsikan sama setiap hari. Tabel memuat jam diminta, jam ON, serta jam tidak terlayani per hari dan bulan.

Pada tarif tetap, konsumsi kWh yang sama menghasilkan biaya yang sama. Pengurangan biaya dalam simulasi berasal dari pengurangan energi yang dilayani. Saat seluruh permintaan muat dalam 900 VA, sistem melayani semuanya dan menghasilkan biaya awal serta biaya Q-learning yang sama.

## Model kapasitas dan biaya

Untuk setiap beban, P adalah daya listrik input per unit dalam W, n adalah jumlah unit, dan PF adalah faktor daya. Model memakai VA beban = n × P / PF, lalu menjumlahkan VA seluruh beban yang ON. Penjumlahan aritmetis ini merupakan pendekatan konservatif. Nilai tersebut dapat melebihi daya semu gabungan yang dihitung dari jumlah daya aktif dan reaktif.

Energi setiap slot adalah jumlah daya aktif ON / 1000 × 0,25 jam. Biaya energi dihitung sebagai kWh × tarif. Tampilan menggunakan rupiah. Pajak, biaya administrasi, dan ketentuan tagihan lain berada di luar perhitungan energi ini.

Profil tanpa optimasi adalah seluruh permintaan pengguna. Jika profil tersebut melebihi 900 VA, ia merupakan acuan teoretis dan pelanggarannya ditampilkan. Kebijakan Q-learning hanya memilih kombinasi yang memenuhi kapasitas. Kombinasi beban Wajib ON yang melampaui kapasitas memunculkan pesan untuk memperbaiki konfigurasi.

## Q-learning

- Keadaan berupa pasangan slot waktu dan mask ON/OFF sebelumnya.
- Aksi berupa kombinasi ON/OFF untuk semua jenis beban aktif. Mask aksi menyaring beban di luar jadwal, pelanggaran kapasitas, dan pelanggaran Wajib ON. Ketika permintaan muat, satu-satunya aksi adalah melayani semua permintaan.
- Satu episode terdiri dari 96 langkah. Q diperbarui menggunakan target terminal tanpa bootstrap dan target nonterminal reward + gamma × maksimum Q berikutnya.
- Nilai awal alpha 0,15 dan gamma 0,95. Epsilon turun kuadratik dari 1,00 ke 0,02 selama pelatihan.
- Reward = −10 × 0,25 × jumlah bobot prioritas yang tidak dilayani −0,1 × biaya slot/Cref −0,25 × jumlah perubahan status di dalam permintaan yang berlanjut. Cref = maksimum(tarif × 0,9 kW, Rp1).
- Bobot reward tersebut merupakan pilihan pemodelan awal yang perlu diuji sensitivitasnya untuk penelitian. Prioritas bersifat bobot penalti. Wajib ON memberikan jaminan keras.
- Evaluasi akhir memakai aksi dengan nilai Q terbesar. Nilai Q seri dipecahkan menggunakan reward langsung, lalu urutan aksi. Tabel hasil tidak memakai aksi eksplorasi.
- Kebijakan yang dipelajari bersifat aproksimasi. Pelatihan terbatas tidak menjamin optimum global.

## Hasil yang tersedia

1. Grafik permintaan VA dan VA Q-learning dengan garis batas 900 VA.
2. Grafik biaya kumulatif harian dan diagram perbandingan biaya bulanan.
3. Tabel status ON, OFF karena pembatasan, dan OFF di luar jadwal setiap 15 menit.
4. Ringkasan rentang waktu ON untuk setiap beban.
5. Tabel durasi permintaan, durasi layanan, dan layanan yang hilang, per hari dan bulan.
6. Kurva reward pelatihan, unduhan CSV hasil, dan unduhan JSON konfigurasi.

## Batasan penelitian

Model ini menggunakan daya konstan ketika ON. Variasi kompresor atau termostat AC, arus awal, mode memasak/menghangatkan, efisiensi charger, serta batas minimum ON/OFF belum dimodelkan. Pilihan Wajib ON dapat mempertahankan seluruh interval permintaan beban tertentu. Aplikasi ini menghasilkan simulasi jadwal.

Evaluasi menggunakan profil harian yang sama dengan pelatihan. Validasi generalisasi membutuhkan pengujian pada profil dan skenario lain. Pengujian perangkat listrik fisik membutuhkan model dan pengujian lanjutan. Aplikasi tidak mengendalikan perangkat.

Dataset CSV proyek awal digantikan oleh konfigurasi beban manual untuk versi ini. Semua angka awal merupakan contoh. Tidak ada penggantian otomatis dengan data acak.

## Pemeriksaan yang dilakukan

Pengujian mencakup interval lintas tengah malam, interval tumpang tindih, satu hari penuh, kesetaraan biaya ketika kapasitas cukup, akuntansi energi, beban Wajib ON, penolakan konfigurasi wajib yang tidak layak, batas kapasitas, perubahan konfigurasi setelah pelatihan, serta eksekusi dashboard melalui Streamlit AppTest. Pengujian dilakukan pada runtime pengembangan. Eksekusi pada WinPython pengguna perlu dikonfirmasi melalui langkah instalasi di atas.

## Rujukan

- Proyek acuan yang digunakan pengguna — https://github.com/Dhanshree017/Q-Learning-Smart-Home-Energy-Optimizer
- Perhitungan daya semu dan pendekatan penjumlahan konservatif — https://www.electrical-installation.org/enwiki/Installed_apparent_power_(kVA)
- Menjalankan Streamlit — https://docs.streamlit.io/develop/concepts/architecture/run-your-app

Model dan antarmuka versi 900 VA disusun untuk kebutuhan simulasi yang dijelaskan pengguna, dengan aksi ON/OFF per beban dan pelaporan durasi layanan.
