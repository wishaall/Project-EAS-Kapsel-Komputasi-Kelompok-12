# Deteksi Alat Pelindung Diri (APD) di Area Konstruksi dengan YOLO26n

Proyek Evaluasi Akhir Semester (EAS) mata kuliah Kapita Selekta Komputasi, Kelompok 12.

Proyek ini melatih model deteksi objek untuk mengenali pekerja, APD yang dipakai, dan APD yang tidak dipakai pada citra area konstruksi. Model YOLO26n dengan bobot pralatih COCO dilatih ulang (*transfer learning*) pada dataset Ultralytics Construction-PPE. Setelah itu, *baseline* dibandingkan dengan dua eksperimen untuk mengurangi *overfitting*.

Model terbaik adalah *baseline* 120 epoch, dengan **mAP50 0,786** dan **mAP50-95 0,572** pada data uji.

## Anggota Kelompok

| Nama | NRP |
|---|---|
| Muhammad Wishal Arkha Keenandra | 5002231108 |
| Iwan Sahudi Pratama  | 6002261004 |
| Ridhotul Noval | 6002261002 |

Dosen pengampu: Pak Budi

## Isi Repositori

| Berkas | Isi | Buka di Colab |
|---|---|---|
| `EAS Deteksi APD_Kelompok 12.ipynb` | Pelatihan 50 epoch, `imgsz=640`, disertai analisis data uji untuk ketiga *run* | [Buka](https://colab.research.google.com/github/wishaall/Project-EAS-Kapsel-Komputasi-Kelompok-12/blob/main/EAS%20Deteksi%20APD_Kelompok%2012.ipynb) |
| `EAS Deteksi APD Kelompok 12 120 Epoch.ipynb` | Pelatihan 120 epoch, `imgsz=720` | [Buka](https://colab.research.google.com/github/wishaall/Project-EAS-Kapsel-Komputasi-Kelompok-12/blob/main/EAS%20Deteksi%20APD%20Kelompok%2012%20120%20Epoch.ipynb) |

Ukuran kedua notebook cukup besar (sekitar 71 MB dan 11 MB) karena memuat gambar hasil, sehingga pratinjaunya di GitHub mungkin tidak muncul. Jika tautan Colab gagal dibuka, unduh berkasnya lalu unggah ke Colab.

## Dataset

[Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe) berisi 1.000 citra dengan 14.863 anotasi dalam 12 kelas:

- **APD dipakai:** `helmet`, `gloves`, `vest`, `boots`, `goggles`
- **APD tidak dipakai:** `no_helmet`, `no_gloves`, `no_vest`, `no_boots`, `no_goggle`
- **Lainnya:** `Person`, `forklift`

Hasil eksplorasi data:

- Jumlah anotasi antarkelas tidak seimbang. Kelas terbanyak adalah `boots` (2.484) dan yang paling sedikit `no_goggle` (347), dengan rasio 7,2 kali.
- Sebanyak 38,8% kotak anotasi tergolong objek kecil. Pada `no_goggle`, angkanya mencapai 95,7%.
- Tidak ditemukan citra korup, label kosong, atau label tidak valid. Ada 3 pasang citra yang hampir identik.

Dataset asli hanya menyediakan folder `train` dan `val`, sehingga seluruh citra digabung lalu dibagi ulang:

| Data latih | Data validasi | Data uji |
|---:|---:|---:|
| 700 | 150 | 150 |

Pembagian memakai *seed* 42 dan stratifikasi menurut kelas paling langka di setiap citra. Citra yang hampir identik selalu ditempatkan di bagian yang sama. Pemeriksaan nama berkas, MD5, dan dHash tidak menemukan citra yang sama di lebih dari satu bagian.

## Metode

1. Eksplorasi data dan pemeriksaan kualitas anotasi.
2. Pembagian data sebelum augmentasi. Augmentasi hanya diterapkan pada data latih.
3. Pelatihan *baseline* dan dua eksperimen. Setiap eksperimen mengubah satu faktor terhadap *baseline*.
4. Pemilihan model dan ambang *confidence* berdasarkan data validasi.
5. Evaluasi model terpilih pada data uji, dilanjutkan dengan analisis kasus gagal.

| *Run* | Perubahan terhadap *baseline* |
|---|---|
| `baseline` | Tidak ada |
| `exp1_freeze10` | 10 lapisan awal dibekukan (`freeze=10`) |
| `exp2_augkuat` | Augmentasi lebih kuat: `degrees=10`, `translate=0.2`, `scale=0.7`, `hsv_v=0.5`, `mixup=0.15` |

Kedua notebook memakai optimizer SGD, `lr0=0.01`, `weight_decay=0.0005`, `batch=16`, dan `patience=20`. Perbedaannya:

| Pengaturan | Notebook 50 epoch | Notebook 120 epoch |
|---|---:|---:|
| `epochs` | 50 | 120 |
| `imgsz` | 640 | 720 (dibulatkan Ultralytics menjadi 736) |
| `warmup_epochs` | 3 | 6 |
| Total waktu latih 3 *run* (Tesla T4) | sekitar 46 menit | sekitar 129 menit |

## Hasil

### Data validasi

| *Run* | mAP50 (50 epoch) | mAP50-95 (50 epoch) | mAP50 (120 epoch) | mAP50-95 (120 epoch) |
|---|---:|---:|---:|---:|
| **`baseline`** | **0,760** | **0,550** | **0,793** | **0,575** |
| `exp1_freeze10` | 0,744 | 0,539 | 0,770 | 0,563 |
| `exp2_augkuat` | 0,758 | 0,521 | 0,792 | 0,557 |

*Baseline* dipilih pada kedua notebook karena mAP50-95 validasinya paling tinggi. Pembekuan lapisan dan augmentasi yang lebih kuat sama-sama menurunkan mAP50-95. Menurut diagnosis otomatis dari kurva pelatihan, tidak ada indikasi *overfitting* yang kuat pada ketiga *run*.

### Data uji (model *baseline*)

| Metrik | 50 epoch | 120 epoch |
|---|---:|---:|
| Precision | 0,911 | 0,897 |
| Recall | 0,690 | 0,738 |
| F1 | 0,774 | 0,805 |
| mAP50 | 0,753 | 0,786 |
| mAP50-95 | 0,543 | 0,572 |
| Ambang *confidence* | 0,344 | 0,292 |

Precision, recall, dan F1 adalah rata-rata antarkelas pada ambang *confidence* yang dipilih dari data validasi.

### Hasil per kelas

Tabel berikut berasal dari *baseline* 50 epoch pada data uji.

| Kelas | Precision | Recall | AP50 | AP50-95 |
|---|---:|---:|---:|---:|
| `Person` | 0,980 | 0,898 | 0,956 | 0,802 |
| `vest` | 0,963 | 0,883 | 0,913 | 0,718 |
| `helmet` | 0,926 | 0,777 | 0,839 | 0,646 |
| `gloves` | 0,959 | 0,766 | 0,838 | 0,632 |
| `goggles` | 1,000 | 0,949 | 0,974 | 0,617 |
| `boots` | 0,924 | 0,678 | 0,805 | 0,602 |
| `no_boots` | 0,895 | 0,634 | 0,736 | 0,585 |
| `forklift` | 0,855 | 0,771 | 0,803 | 0,570 |
| `no_vest` | 0,956 | 0,657 | 0,696 | 0,521 |
| `no_gloves` | 0,916 | 0,558 | 0,600 | 0,395 |
| `no_helmet` | 0,889 | 0,530 | 0,608 | 0,349 |
| `no_goggle` | 0,667 | 0,182 | 0,271 | 0,074 |

Kesalahan yang paling banyak terjadi adalah objek yang terlewat, yaitu 542 dari 648 kesalahan. Menurut dugaan penyebab otomatis di notebook, 562 kesalahan berkaitan dengan objek berukuran kecil. Pada model 120 epoch, tiga kelas terlemahnya tetap `no_gloves`, `no_helmet`, dan `no_goggle`.

## Cara Menjalankan

1. Buka salah satu notebook di Google Colab.
2. Pilih `Runtime > Change runtime type > T4 GPU`.
3. Periksa sel **Pengaturan yang Dipakai**. Ubah `PROJECT_NAME` jika kedua notebook akan dijalankan dengan akun Google Drive yang sama.
4. Jalankan `Runtime > Run all`, lalu izinkan akses ke Google Drive.

Notebook akan memasang Ultralytics 8.4.249 dan mengunduh dataset (sekitar 650 MB) secara otomatis. Jika sesi Colab terputus, jalankan ulang dari awal. Pelatihan akan dilanjutkan dari *checkpoint* terakhir dan *run* yang sudah selesai akan dilewati.

Langkah 3 perlu diperhatikan karena kedua notebook memakai nama folder yang sama. Jika hasil uji lama sudah ada di folder itu, notebook akan memuat hasil tersebut dan tidak menguji model yang baru.

Untuk uji coba singkat, ubah `QUICK_TEST` menjadi `True`. Mode ini hanya memakai 60 citra dan 2 epoch, sehingga hasilnya tidak untuk dilaporkan.

### Keluaran

Semua hasil disimpan di `MyDrive/EAS_KSK_DeteksiAPD_YOLO26n/`:

```text
split/        manifest pembagian data dan laporan masalah data
runs/         bobot, args.yaml, results.csv, dan kurva setiap run
logs/         ringkasan eksperimen dan versi library
figures/      grafik
selection/    model dan ambang confidence terpilih
test_final/   hasil evaluasi data uji
analysis/     contoh deteksi dan kasus gagal
```

### Memakai model hasil pelatihan

Bobot model tidak disertakan di repositori ini. Setelah pelatihan selesai, ambil `best.pt` dari `runs/baseline/weights/` di Google Drive.

```python
from ultralytics import YOLO

model = YOLO("best.pt")
hasil = model.predict("foto.jpg", imgsz=736, conf=0.292)
hasil[0].show()
```

Nilai `imgsz` dan `conf` di atas berlaku untuk model 120 epoch. Untuk model 50 epoch, pakai `imgsz=640` dan `conf=0.344`.

## Keterbatasan

- Model masih sering melewatkan APD yang tidak dipakai. Recall `no_goggle` hanya 0,182 pada model 50 epoch, sehingga model ini belum layak dijadikan satu-satunya alat pengawasan keselamatan.
- Perbedaan hasil 50 dan 120 epoch tidak dapat dikaitkan dengan jumlah epoch saja, karena `imgsz` dan `warmup_epochs` juga berubah.
- Data uji hanya berisi 150 citra dari dataset yang sama. Sebagian citranya adalah citra buatan (*generated images*), sehingga model perlu diuji lagi pada foto lapangan.
- Setiap konfigurasi hanya dilatih dengan satu *seed*.

## Lisensi dan Sumber

- Dataset: Ultralytics Construction-PPE, lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Model dan library: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), lisensi AGPL-3.0.
