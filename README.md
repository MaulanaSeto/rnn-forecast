# IDX Stock Forecasting - LSTM + Attention

Proyek ini mengimplementasikan model **LSTM dengan Bahdanau (Additive) Attention** menggunakan PyTorch untuk memprediksi log-return 15 menit ke depan pada 100 saham paling aktif di Bursa Efek Indonesia (IDX). Model ini dirancang agar memiliki komputasi yang **jauh lebih ringan dan cepat** dibandingkan model besar seperti Temporal Fusion Transformer (TFT).

## Struktur Proyek

```
rnn-forecast/
├── dataset/             # Data kompetisi (train.csv, test.csv, dll. - opsional)
├── checkpoints/         # Lokasi penyimpanan model terbaik dan log pelatihan
├── src/
│   ├── model.py         # Arsitektur LSTM + Bahdanau Attention dan varian ablasinya
│   ├── preprocessing.py # Pembersihan data, scaling, dan rekayasa fitur
│   ├── dataset.py       # PyTorch Dataset dan DataLoader
│   ├── train.py         # Loop pelatihan, evaluasi, dan pembuatan plot history
│   ├── inference.py     # Prediksi test set dan pembuatan berkas submisi
│   ├── debug.py         # Pengujian logika model (logical debugging)
│   └── ablation.py      # Implementasi eksperimen studi ablasi
├── main.py              # Entry point utama pipeline
├── config.yaml          # Konfigurasi hyperparameter model
└── requirements.txt     # Daftar dependensi Python
```

## Persyaratan Sistem

Pastikan Anda memiliki Python 3.9+ dan GPU dengan dukungan CUDA (disarankan untuk kecepatan latih penuh).

### Instalasi Dependensi

```bash
pip install -r requirements.txt
```

Atau install manual menggunakan:
```bash
pip install torch numpy polars scikit-learn matplotlib tqdm pyyaml
```

## Konfigurasi

Seluruh hyperparameter dan pengaturan jalur (path) disimpan dalam file `config.yaml`. Anda dapat mengubah file tersebut langsung atau menimpanya melalui argumen baris perintah (CLI).

Contoh isi `config.yaml`:
```yaml
d_model: 64
n_lstm_layers: 1
dropout: 0.1
lr: 0.001
max_epochs: 30
# ...
```

## Cara Penggunaan

Seluruh fungsi pipeline dapat dikontrol melalui berkas `main.py`.

### 1. Menjalankan Pipeline Lengkap
Ini akan menjalankan prapemrosesan, pelatihan model, evaluasi, dan menghasilkan file `lstm_attention.csv` di dalam folder `results/`.
Setiap kali Anda menjalankan mode ini, sebuah subfolder dinamis baru berdasarkan waktu (misal: `checkpoints/run_20260608_153000`) akan dibuat secara otomatis untuk menyimpan checkpoint model terbaik (`lstm_attn_full_best.pt`), log metrik, dan grafik riwayat pelatihan.

```bash
python main.py --mode full --data-dir "path/to/dataset"
```

### 2. Pelatihan Model Saja
Jika Anda hanya ingin melatih model tanpa menghasilkan file submisi akhir di akhir training:

```bash
python main.py --mode train --epochs 30 --data-dir "path/to/dataset"
```

### 3. Inference Saja
Jika Anda ingin menghasilkan file submisi menggunakan model yang sudah dilatih sebelumnya, **Anda wajib mengarahkan `--save-dir` ke folder sesi spesifik** tempat file checkpoint `lstm_attn_full_best.pt` disimpan.

Contoh jika folder hasil training Anda adalah `checkpoints/run_20260608_153000`:
```bash
python main.py --mode inference --save-dir checkpoints/run_20260608_153000 --data-dir "path/to/dataset"
```

### 4. Studi Ablasi
Untuk menjalankan eksperimen studi ablasi secara otomatis (melatih model `LSTM_Full` vs `LSTM_NoAttention` vs `LSTM_NoStatic`) dan menghasilkan tabel metrik serta grafik perbandingannya (`ablation_comparison.png`):

```bash
python main.py --mode ablation --epochs 10 --data-dir "path/to/dataset"
```

### 5. Mode Debug (Verifikasi Cepat)
Anda dapat menambahkan bendera `--debug` pada mode apa pun untuk menjalankannya dengan subset data yang sangat kecil untuk memverifikasi fungsionalitas kode secara cepat tanpa memakan banyak waktu atau memori.

Contoh menjalankan training debug:
```bash
python main.py --mode full --debug --data-dir "path/to/dataset"
```

### 6. Pengujian Logika Model (Logical Debugging)
Untuk memverifikasi kebenaran matematika dan aliran data di model (menghindari bug logika tersembunyi), gunakan parameter `--debug-mode`:

* **Overfit Single Batch** (`overfit`): Melatih model pada satu batch tunggal selama 100 epoch untuk memvalidasi aliran gradien.
  ```bash
  python main.py --mode full --debug --debug-mode overfit --data-dir "path/to/dataset"
  ```
* **Causality & Responsiveness** (`causality`): Memastikan prediksi peka terhadap perubahan data masa lalu dan masa depan.
  ```bash
  python main.py --mode full --debug --debug-mode causality --data-dir "path/to/dataset"
  ```
* **Ticker Permutation Invariance** (`permutation`): Memastikan urutan ticker independen dan bebas kebocoran lintas saham.
  ```bash
  python main.py --mode full --debug --debug-mode permutation --data-dir "path/to/dataset"
  ```
* **Anomaly Detection** (`anomaly`): Mengaktifkan autograd anomaly detection untuk mendeteksi instan letak `NaN` atau `Inf` pada tensor.
  ```bash
  python main.py --mode full --debug --debug-mode anomaly --data-dir "path/to/dataset"
  ```

## Pelatihan Terdistribusi Multi-GPU (DDP)

Proyek ini secara otomatis mendukung pelatihan paralel multi-GPU terdistribusi berbasis **PyTorch DistributedDataParallel (DDP)** menggunakan `torch.multiprocessing.spawn`. 

Jika Anda menjalankan training pada instance multi-GPU (seperti di Kaggle dengan Dual T4 atau A100), program akan secara otomatis memecah dataset menggunakan `DistributedSampler`, mengabaikan logging duplikat pada rank > 0, dan menyinkronkan loss/metrik menggunakan `dist.all_reduce`.

Anda dapat membatasi jumlah GPU yang digunakan melalui konfigurasi `max_gpus` di `config.yaml` atau parameter `--max-gpus` pada CLI.

Contoh menjalankan training DDP dengan maksimal 2 GPU:
```bash
python main.py --mode full --max-gpus 2 --workers 2 --data-dir "path/to/dataset"
```

## Argumen Tambahan (CLI Arguments)

Anda dapat mengubah hyperparameter maupun konfigurasi path langsung dari argumen baris perintah (CLI):

| Argumen | Deskripsi | Default |
|---|---|---|
| `--config` | Jalur file konfigurasi YAML | `config.yaml` |
| `--mode` | Mode pipeline (`full`, `train`, `inference`, `ablation`) | `full` |
| `--save-dir` | Folder utama penyimpanan checkpoint / direktori sesi model | `checkpoints` |
| `--data-dir` | Folder tempat file dataset berada (`train.csv`, `test.csv`, dll) | `dataset` |
| `--epochs` | Jumlah epoch pelatihan maksimum | (dari config) |
| `--batch-size` | Ukuran batch pelatihan | (dari config) |
| `--lr` | Learning Rate | (dari config) |
| `--lookback` | Rentang menit ke belakang yang dilihat model (window size) | 60 |
| `--d-model` | Dimensi tersembunyi (hidden size) model | 64 |
| `--patience` | Batas epoch early stopping | (dari config) |
| `--output` | Nama file submisi hasil prediksi akhir | `lstm_attention.csv` |
| `--workers` | Jumlah worker proses untuk DataLoader | (dari config) |
| `--max-gpus` | Batas maksimum GPU yang digunakan untuk DDP | 1 |
| `--debug` | Flag untuk menjalankan mode debug cepat (subset data) | (False) |
| `--debug-mode` | Pilihan uji logika (`none`, `overfit`, `causality`, `permutation`, `anomaly`) | `none` |

## Metrik Evaluasi

Model dievaluasi menggunakan **Root Mean Squared Error (RMSE)**. Target utama adalah mengalahkan baseline prediksi nol (RMSE ≈ 0.04188).

## Penulis

Implementasi ini dibuat untuk Tugas Kelompok mata kuliah Pemelajaran Mendalam, Fakultas Ilmu Komputer, Universitas Indonesia.
