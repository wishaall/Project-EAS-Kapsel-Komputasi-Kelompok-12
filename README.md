# Deteksi Alat Pelindung Diri (APD) di Area Konstruksi dengan YOLO26n

Proyek Evaluasi Akhir Semester (EAS) mata kuliah Kapita Selekta Komputasi, Kelompok 12.

Proyek ini melatih model deteksi objek untuk mengenali pekerja, APD yang dipakai, dan APD yang tidak dipakai pada citra area konstruksi. Model YOLO26n dengan bobot pralatih COCO dilatih ulang (*transfer learning*) pada dataset Ultralytics Construction-PPE. Setelah itu, *baseline* dibandingkan dengan dua eksperimen untuk mengurangi *overfitting*.

Pada data validasi, model terbaik adalah *baseline* 100 epoch dengan **mAP50 0,7732** dan **mAP50-95 0,5628**. Hasil data uji yang tersedia saat ini berasal dari *baseline* 50 dan 80 epoch. Penjelasannya ada di bagian [Data uji](#data-uji).

## Anggota Kelompok

| Nama | NRP |
|---|---|
| Muhammad Wishal Arkha Keenandra | 5002231108 |
| Iwan Sahudi Pratama | 6002261004 |
| Ridhotul Noval | 6002261002 |

Dosen pengampu: Dr. Budi Setiyono, S.Si., M.T.

## Isi Repositori

| Berkas | Isi | Buka di Colab |
|---|---|---|
| `EAS Deteksi APD_Kelompok 12.ipynb` | Pelatihan 50 epoch, disertai perbandingan ketiga *run* pada data uji | [Buka](https://colab.research.google.com/github/wishaall/Project-EAS-Kapsel-Komputasi-Kelompok-12/blob/main/EAS%20Deteksi%20APD_Kelompok%2012.ipynb) |
| `EAS Deteksi APD Kelompok 12 100 Epoch.ipynb` | Pelatihan 100 epoch, disertai ringkasan *run* 80 epoch dari sesi sebelumnya | [Buka](https://colab.research.google.com/github/wishaall/Project-EAS-Kapsel-Komputasi-Kelompok-12/blob/main/EAS%20Deteksi%20APD%20Kelompok%2012%20100%20Epoch.ipynb) |

Ukuran kedua notebook cukup besar (sekitar 71 MB dan 32 MB) karena memuat gambar hasil, sehingga pratinjaunya di GitHub mungkin tidak muncul. Jika tautan Colab gagal dibuka, unduh berkasnya lalu unggah ke Colab.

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
5. Evaluasi pada data uji, dilanjutkan dengan analisis kasus gagal.

| *Run* | Perubahan terhadap *baseline* |
|---|---|
| `baseline` | Tidak ada |
| `exp1_freeze10` | 10 lapisan awal dibekukan (`freeze=10`) |
| `exp2_augkuat` | Augmentasi lebih kuat: `degrees=10`, `translate=0.2`, `scale=0.7`, `hsv_v=0.5`, `mixup=0.15` |

Kedua notebook memakai `imgsz=640`, `batch=16`, optimizer SGD, `lr0=0.01`, `weight_decay=0.0005`, dan `patience=20`. Perbedaannya:

| Pengaturan | Notebook 50 epoch | Notebook 100 epoch |
|---|---:|---:|
| `epochs` | 50 | 100 |
| `warmup_epochs` | 3 | 5 |
| Total waktu latih 3 *run* (Tesla T4) | sekitar 46 menit | sekitar 95 menit |

Notebook 100 epoch juga menampilkan tiga *run* 80 epoch yang sudah ada di Google Drive. Di notebook itu, `baseline`, `exp1_freeze10`, dan `exp2_augkuat` adalah *run* 80 epoch, sedangkan nama yang berakhiran `_v2` adalah *run* 100 epoch.

## Hasil

### Data validasi

| *Run* | Epoch | mAP50 | mAP50-95 |
|---|---:|---:|---:|
| `baseline` | 50 | 0,7603 | 0,5501 |
| `exp1_freeze10` | 50 | 0,7440 | 0,5393 |
| `exp2_augkuat` | 50 | 0,7583 | 0,5211 |
| `baseline` | 80 | 0,7697 | 0,5584 |
| `exp1_freeze10` | 80 | 0,7463 | 0,5385 |
| `exp2_augkuat` | 80 | 0,7697 | 0,5383 |
| **`baseline`** | **100** | **0,7732** | **0,5628** |
| `exp1_freeze10` | 100 | 0,7537 | 0,5455 |
| `exp2_augkuat` | 100 | 0,7772 | 0,5421 |

Pada setiap jumlah epoch, *baseline* memperoleh mAP50-95 tertinggi. Pembekuan lapisan dan augmentasi yang lebih kuat sama-sama menurunkan mAP50-95.

Diagnosis otomatis dari kurva pelatihan tidak menemukan indikasi *overfitting* yang kuat pada *run* 50 dan 100 epoch. Pada 80 epoch, `baseline` dan `exp1_freeze10` dinilai belum konvergen.

### Data uji

| Metrik | *Baseline* 50 epoch | *Baseline* 80 epoch |
|---|---:|---:|
| Precision | 0,9106 | 0,9156 |
| Recall | 0,6901 | 0,7080 |
| F1 | 0,7737 | 0,7873 |
| mAP50 | 0,7531 | 0,7695 |
| mAP50-95 | 0,5425 | 0,5501 |
| Ambang *confidence* | 0,344 | 0,327 |

Precision, recall, dan F1 adalah rata-rata antarkelas pada ambang *confidence* yang dipilih dari data validasi.

> **Catatan.** *Baseline* 100 epoch belum memiliki hasil data uji. Notebook 100 epoch memuat hasil uji yang sudah tersimpan di Google Drive, yaitu hasil *baseline* 80 epoch. Karena itu angka uji, *confusion matrix*, dan analisis kasus gagal di notebook tersebut menggambarkan model 80 epoch.

### Hasil per kelas pada data uji

| Kelas | Recall (50 epoch) | Recall (80 epoch) | AP50-95 (50 epoch) | AP50-95 (80 epoch) |
|---|---:|---:|---:|---:|
| `Person` | 0,8984 | 0,8984 | 0,8018 | 0,8061 |
| `vest` | 0,8830 | 0,9019 | 0,7182 | 0,7282 |
| `helmet` | 0,7768 | 0,7768 | 0,6455 | 0,6484 |
| `gloves` | 0,7664 | 0,7862 | 0,6315 | 0,6404 |
| `goggles` | 0,9487 | 0,9573 | 0,6170 | 0,6402 |
| `boots` | 0,6777 | 0,7005 | 0,6022 | 0,6032 |
| `no_boots` | 0,6343 | 0,6418 | 0,5853 | 0,5783 |
| `forklift` | 0,7705 | 0,8033 | 0,5698 | 0,5575 |
| `no_vest` | 0,6566 | 0,6667 | 0,5213 | 0,5336 |
| `no_gloves` | 0,5577 | 0,5833 | 0,3950 | 0,4103 |
| `no_helmet` | 0,5298 | 0,5430 | 0,3487 | 0,3577 |
| `no_goggle` | 0,1818 | 0,2364 | 0,0738 | 0,0975 |

Kesalahan yang paling banyak terjadi adalah objek yang terlewat. Pada *baseline* 80 epoch, jumlahnya 505 dari 619 kesalahan. Menurut dugaan penyebab otomatis di notebook, 533 kesalahan berkaitan dengan objek berukuran kecil.

## Cara Menjalankan

1. Buka salah satu notebook di Google Colab.
2. Pilih `Runtime > Change runtime type > T4 GPU`.
3. Periksa sel **Pengaturan yang Dipakai**. Ubah `PROJECT_NAME` jika Google Drive sudah berisi hasil dari notebook lain.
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

Bobot model tidak disertakan di repositori ini. Setelah pelatihan selesai, ambil `best.pt` dari folder `weights/` milik *run* yang terpilih. Nama *run* itu tercatat di `selection/best_model_selection.json`.

```python
from ultralytics import YOLO

model = YOLO("best.pt")
hasil = model.predict("foto.jpg", imgsz=640, conf=0.291)
hasil[0].show()
```

Nilai `conf=0.291` adalah ambang dari data validasi untuk *baseline* 100 epoch. Untuk *baseline* 50 epoch, pakai `conf=0.344`.

## Keterbatasan

- Model masih sering melewatkan APD yang tidak dipakai. Recall `no_goggle` hanya 0,2364 pada *baseline* 80 epoch, sehingga model ini belum layak dijadikan satu-satunya alat pengawasan keselamatan.
- Perbedaan hasil 50 dan 100 epoch tidak dapat dikaitkan dengan jumlah epoch saja, karena `warmup_epochs` juga berubah.
- Data uji hanya berisi 150 citra dari dataset yang sama. Sebagian citra dataset adalah citra buatan (*generated images*), sehingga model perlu diuji lagi pada foto lapangan.
- Setiap konfigurasi hanya dilatih dengan satu *seed*.

## Lisensi dan Sumber

- Dataset: Ultralytics Construction-PPE, lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Model dan library: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), lisensi AGPL-3.0.
