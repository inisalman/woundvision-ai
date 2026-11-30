# WoundVision AI — V6.1 Phase A Plan: Evaluation Hygiene, ROI Engineering & Training Parity

> **Status**: Implemented (Engineering & Tests Complete — Ready for 5-Fold MPS Training Runs)  
> **Baseline (Production)**: `V6-TwoStage` (`U-Net ResNet18` Stage 1 @ `320×320` + `U-Net ResNet34` Stage 2 @ `320×320`, ONNX FP32, Level 1 Monitoring `c2ec00b`)  
> **Scope**: **Phase A (Engineering & Evaluation Foundation)** — memperbaiki validitas evaluasi, bug pipeline ROI multi-luka, train–inference mismatch, dead-gradient loss, dan kalibrasi probabilitas **sebelum** masuk ke upgrade arsitektur/backbone (Phase B) dan data scaling/SSL (Phase C).  
> **Hard Constraints**: Zero breaking changes pada kontrak `POST /predict` & `GET /metrics/*`, zero dependency baru di production `requirements.txt` (tetap tanpa PyTorch/OpenCV/SciPy), VPS CPU-only (`2` vCPU, `1024 MB` RAM limit, target Peak RSS `< 550 MB`, p95 inference `< 750 ms`).

---

## 1. Latar Belakang & Hasil Audit Empiris `V6-TwoStage`

Sebelum mengubah arsitektur model, audit empiris dijalankan langsung pada artefak produksi (`models/woundvision_v6_stage1_wound.onnx` & `models/woundvision_v6_stage2_tissue.onnx`) dan dataset (`data/stage1_train.csv`, `data/LUTSeg/`).

### 1.1 Baseline vs Oracle Ceiling (`LUTSeg/val.txt` — 30 gambar, 5 pasien)

| Skenario Evaluasi | Wound Dice | Clinical-3 *(Slo/Gra/Nec)* | Macro-5 | Epi | Slough | Gran | Necr | Other |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V6-TwoStage` Production** *(Mode C, `s1_th=0.3`, `320px`)* | `85.94%` | `64.04%` | `47.04%` | `43.1%` | `48.2%` | `78.0%` | `65.9%` | `0.0%` |
| **Stage 2 ckpt (`384`) dijalankan di resolusi train asli `384px`** | `85.94%` | `64.29%` | `46.78%` | `41.0%` | `46.6%` | `76.9%` | **`69.4%`** | `0.0%` |
| **Oracle Stage 1 (GT Mask) + Stage 2 (Mode C)** | `100.0%` | `62.26%` | `50.99%` | **`68.1%`** | `42.9%` | `76.7%` | `67.2%` | `0.0%` |
| **Oracle Stage 1 + Stage 2 (4× TTA)** | `100.0%` | `63.40%` | `52.37%` | **`71.7%`** | `42.9%` | `77.3%` | **`70.0%`** | `0.0%` |

### 1.2 Daftar Root Cause yang Ditemukan & Dibereskan di Phase A

| # | Masalah Nyata di Codebase | Bukti Empiris & Lokasi Kode | Dampak ke Kualitas Model |
| :-: | :--- | :--- | :--- |
| **1** | **Overfitting ke 5 pasien `val.txt` (belum ada CV)** | `LUTSeg/val.txt` hanya 30 gambar dari 5 pasien (`Patient_5, 6, 20, 28, 39`), `normal_skin_val` hanya 10 gambar. Best epoch, `STAGE1_THRESHOLD=0.3`, dan Mode A/B/C semuanya dipilih langsung di `val.txt` (`scripts/train_v6_stage1.py:240-250`, `scripts/train_v6_stage2.py:348-386`). | Keputusan eksperimen berisiko *validation leakage* & varians tinggi; kenaikan 1–2% di 5 pasien belum tentu nyata. |
| **2** | **Single Global Bounding Box merusak zoom pada Multi-Wound** | `inference.py:_compute_square_roi` (`L157-175`) memakai `xs.min()..xs.max()` global dan `side <= max(w, h)`. Pada `Patient_5` (`P5T_2..6`, 2 luka terpisah) & `P6T_7` (2 luka + 1 blob noise `28px`), ROI membengkak jadi **`88%–100%` luas gambar penuh**. | Tujuan zoom 3–5× Stage 2 hilang total; `c3_mean_present` di `P5` & `P6T_7` anjlok ke `3.0%–29.5%`. |
| **3** | **Dead Gradient `DiceLoss` pada Hard Negatives (`normal_skin`)** | `scripts/train_v6_stage1.py:187` memakai `smp.losses.DiceLoss(mode="binary")`. Di `smp 0.6.0`, mask kosong menghasilkan **`loss=0.0, grad=0.0`** bahkan saat prediksi 100% false positive (`logit=+5.0`). | Pembelajaran anti-false-positive hanya bergantung pada `0.5 * BCE`, jauh lebih lemah dari desain awal. |
| **4** | **Aspect-Ratio Squashing di Stage 1** | `scripts/train_v6_stage1.py:101` & `inference.py:139` memaksa `resize((320, 320))` tanpa letterbox. Padahal `LUTSeg` portrait (`AR 0.45–0.75`, e.g. `640×1422`), `fuseg` square (`1.0`), `dfuc2022` landscape (`1.33`). | Distorsi geometri antar-domain memperburuk deteksi tepi luka & *epithelial rim* (`42.3%` piksel Epithelial missed ke Background). |
| **5** | **Train–Inference Mismatch di Stage 2** | (a) `scripts/export_v6_onnx.py:14,20` mengekspor checkpoint `384px` menjadi `320px`; (b) padding ROI memakai hitam murni `(0,0,0)` (`train_v6_stage2.py:94`, `inference.py:231`) yang visualnya dekat dengan `Necrotic`; (c) `batch_size=8, drop_last=True` membuang 7 dari 111 gambar tiap epoch; (d) kelas `other` cuma `0.05%` piksel (`2/111` gambar) → Dice selalu `0.0%`. | Menurunkan stabilitas training (`metrics.json` fluktuatif ±4% antar epoch), merusak deteksi `Necrotic` (`-3.5%` saat turun `384→320`), dan bias di metrik `Macro-5`. |
| **6** | **Confidence Belum Terkalibrasi untuk Monitoring** | Kasus gagal parah `P28T_1` (`wound_dice=33.0%`) dan `P6T_6` (`wound_dice=31.1%`, `c3=0.0%`) tetap memiliki `stage2_confidence=0.68`, lolos dari flag `LOW_STAGE2_CONFIDENCE_THRESHOLD=0.60` (`monitoring.py:33-35`). | Alert drift & antrian *low-confidence* di `/metrics/summary` dan `/metrics/recent` gagal menangkap kasus error nyata (*overconfident when wrong*). |

> **Catatan Scope**: Perbaikan *label shift* DFU vs LUTSeg (Two-Phase / Dual-Head Stage 1) dan upgrade backbone/distillation (`ConvNeXt` / `MiT-B2` / `DINOv2-S`) masuk ke **Phase B (`V6.5`)**. Phase A memastikan fondasi evaluasi, ROI, preprocessing, loss, dan kalibrasi **100% bersih dan terukur** terlebih dahulu sehingga semua eksperimen Phase B valid dan dapat dipercaya.

---

## 2. Target & Kriteria Sukses Phase A (`V6.1`)

Seluruh desain dan seleksi hyperparameter pada Phase A **wajib dievaluasi pada 5-Fold Patient-Level OOF (`LUTSeg/train.txt`, 34 pasien, 111 gambar)**, baru diverifikasi sekali di akhir pada holdout `LUTSeg/val.txt` (30 gambar, 5 pasien).

| Dimensi | Metrik | Baseline `V6` | Target `V6.1` (Phase A) |
| :--- | :--- | :---: | :---: |
| **Evaluasi** | 5-Fold Patient-Level OOF CV (`train.txt`) | Tidak ada | **Tersedia & deterministik (0% patient overlap)** |
| **Kualitas Holdout** | Wound Dice (`LUTSeg/val.txt`) | `85.94%` | **`>= 86.5%`** *(minimal tidak regresi)* |
| **Kualitas Holdout** | Clinical-3 Macro Dice *(Slo/Gra/Nec)* | `64.04%` | **`>= 65.5% – 67.5%`** |
| **Kualitas Holdout** | Clinical-4 Macro Dice *(Epi/Slo/Gra/Nec)* | `58.80%` | **`>= 60.5% – 63.0%`** |
| **Multi-Wound** | Rata-rata ROI area ratio pada `Patient_5` & `P6T_7` | `88% – 100%` | **`< 45%`** *(per-component zoom aktif)* |
| **Kalibrasi** | Stage 2 ECE (Expected Calibration Error, OOF) | Belum diukur | **Turun >= 30% relatif** pasca Temperature Scaling |
| **False Positive** | Normal Skin FPR (`normal_skin_val`) | `0.0%` | **`<= 0.0%`** *(tetap 0%)* |
| **Production VPS** | Peak Container RSS (`1024 MB` limit) | `~515 MB` | **`< 550 MB`** |
| **Production VPS** | Latency p95 (`2` vCPU, `ORT_INTRA_THREADS=2`) | `~550 ms` | **`< 750 ms`** *(single wound `< 600 ms`)* |
| **Kompatibilitas** | Kontrak JSON `/predict` & `tests/test_monitoring.py` | Pass | **100% Backward Compatible & Pass** |

---

## 3. Desain Teknis per Workstream

### Workstream A1 — 5-Fold Patient-Level CV & Unified Evaluation Harness

#### Spesifikasi Split (`data/LUTSeg/folds_5.json`)
- Sumber: 111 gambar dari **34 pasien** pada `data/LUTSeg/train.txt` (2–8 gambar/pasien, median 3; **12 pasien** mengandung `Necrotic`, **31 pasien** mengandung `Slough`, hanya **2 pasien** `Patient_16` & `Patient_36` mengandung `Other`).
- Algoritma: **Patient-Level Stratified 5-Fold** (deterministic `seed=42`):
  - Grouping key: `Patient_<id>` (tidak boleh ada pasien yang terpecah antar train & val fold).
  - Stratification key per pasien: `(has_necrotic, wound_coverage_bucket)` sehingga setiap fold memiliki **2–3 pasien ber-Necrotic** dan distribusi luas luka seimbang (~6–7 pasien / ~21–24 gambar per fold).
- **Aturan Anti-Leakage**:
  - Script generator `scripts/build_lutseg_folds.py` wajib memverifikasi `set(train_patients) ∩ set(val_patients) == ∅` untuk tiap fold **dan** `set(all_fold_images) ∩ set(val.txt_images) == ∅`.
  - `LUTSeg/val.txt` tidak boleh dipakai di dalam loop pemilihan epoch, sweep threshold, maupun pemilihan suhu kalibrasi (`T1, T2`).

#### Upgrade Modul Evaluasi (`src/woundvision/evaluate.py`)
Tambahkan fungsi evaluasi terpadu yang dipakai bersama oleh Stage 1, Stage 2, OOF CV, dan benchmark ONNX:
1. **Pixel-level global metrics**: `pixel_accuracy`, `wound_dice`, `dice_per_class[0..5]`, `clinical_3_dice` *(Slo/Gra/Nec)*, `clinical_4_dice` *(Epi/Slo/Gra/Nec)*, `macro_tissue_dice` *(5 kelas, tetap dilaporkan untuk perbandingan historis V5/V6)*.
2. **Per-Patient Macro Dice (`mean ± std`)**: Mencegah 1 pasien dengan luka besar mendominasi skor agregat.
3. **Normalized Confusion Matrix (`6×6`)**: Disimpan di `metrics.json` untuk setiap eksperimen agar pergeseran error antar kelas (mis. Slough ↔ Granulation) langsung terlihat.
4. **Calibration Metrics**: **ECE (10-bin Expected Calibration Error)** dan **NLL** untuk Stage 1 (binary) dan Stage 2 (tissue inside wound).

---

### Workstream A2 — Per-Component Multi-ROI Cropping (Pure NumPy, Zero New Deps)

Saat ini `_compute_square_roi()` membuat satu kotak raksasa yang mencakup semua piksel positif. Di `V6.1`, pipeline di-upgrade menjadi **Per-Component Multi-ROI** tanpa menambah dependency (`scipy`/`cv2` **dilarang** di `requirements.txt`):

```mermaid
flowchart TD
    A["Stage 1 Prob Map p1 (H_s1 x W_s1)"] --> B["Threshold p1 >= STAGE1_THRESHOLD"]
    B --> C["Pure-NumPy 8-Connected Components<br/>(di grid Stage 1, < 3 ms)"]
    C --> D["Noise Filter: buang blob < max(MIN_WOUND_PIXELS,<br/>1.5% * largest_component_area)"]
    D --> E{"Ada komponen tersisa?"}
    E -- "Tidak" --> F["Skip Stage 2 (wound_detected: false)"]
    E -- "Ya" --> G["Hitung Square ROI (+18% margin) per komponen<br/>di koordinat orig image"]
    G --> H["Merge ROI yang overlap (IoU > 0.15)<br/>Sort desc by area, cap MAX_ROIS = 3"]
    H --> I["Sequential Stage 2 (batch=1 per ROI)<br/>Padding ImageNet-mean (124, 116, 104)"]
    I --> J["Paste-back Tissue Logits/Probs ke full_mask<br/>(tie-break by max prob pada area overlap)<br/>& Masking dengan s1_bin"]
```

#### Detail Implementasi Kritis (`src/woundvision/roi_utils.py` + sinkron di `inference.py`)
1. **Pure-NumPy / Python Fast Connected Components**:
   - Dijalankan pada mask biner resolusi Stage 1 (atau downsampled `160×160` sebelum dipetakan ke `orig.size`) menggunakan union-find / iterative stack pada array `uint8` — benchmark target **`< 3 ms` di CPU**.
   - **Penting**: Komponen yang di-filter keluar (noise blob) juga **dihapus dari `s1_bin`** sehingga tidak menciptakan piksel *orphan* di luar ROI!
2. **Aturan Cap `side` & Merging**:
   - Untuk komponen tunggal berukuran `(bw, bh)`, `side = min(max(int(max(bw, bh) * (1 + 2 * margin)), 32), max(w, h))`.
   - Jika 2 komponen saling berdekatan (kotak + margin saling tumpang tindih dengan `IoU > 0.15`), gabungkan bounding box keduanya agar Stage 2 tidak dijalankan dua kali pada area yang hampir sama.
   - Jika tetap lebih dari `MAX_ROIS` (default `3`, bisa dikonfigurasi via env `MAX_ROIS`), ambil `MAX_ROIS - 1` komponen terbesar + 1 box gabungan sisa komponen, agar tidak ada luka yang tidak terklasifikasi sekaligus membatasi worst-case CPU latency.
3. **Sequential `batch=1` untuk Keamanan RAM VPS**:
   - Karena `enable_cpu_mem_arena = False` untuk menjaga Peak RSS ~`515 MB`, inferensi multi-ROI dijalankan secara **sekuensial `batch=1`** (bukan `batch=N`), sehingga Peak RAM tidak naik walau ada 2–3 luka dalam satu foto.
4. **Telemetry Non-Breaking**:
   - Tambahkan field internal `roi_count: int` pada `PredictionResult` (opsional dilog di JSON stdout; skema respons `POST /predict` tidak berubah/memecah klien lama).

---

### Workstream A3 — Menghilangkan Train–Inference Mismatch & Bug Training Loop

#### A3.1 Stage 1 Letterbox Resize (Aspect-Ratio Preserving)
- Buat utility deterministik `letterbox_image(img, size, fill=(124, 116, 104))` dan `unletterbox_array(arr, meta)` yang dipakai identik di `scripts/train_v6_stage1.py` dan `inference.py`:
  - Resize proporsional hingga sisi terpanjang = `size`, lalu pad simetris hingga `size × size` dengan warna ImageNet mean `(124, 116, 104)` (dan mask di-pad `0`).
  - Saat inference, crop area padding dari `p1` sebelum upsample ke `orig.size` (gunakan **bilinear upsampling pada probability map `p1`** sebelum thresholding agar batas luka lebih halus daripada `NEAREST` pada mask biner).

#### A3.2 Perbaikan `DiceLoss` pada Empty Mask (`scripts/train_v6_stage1.py`)
- Masalah saat ini: `smp.losses.DiceLoss(mode="binary")` mengabaikan sample kosong (`loss=0, grad=0`).
- Solusi: Implementasikan **`BatchAwareBinaryLoss`**:
  - **`0.5 * BCEWithLogitsLoss(pos_weight=None)` + `0.5 * BatchDiceLoss(smooth=1.0)`** (atau uji vs **`FocalTverskyLoss`** di OOF CV):
    - `BatchDiceLoss` menghitung interseksi & kardinalitas di **level mini-batch** (`sum` across `(B, H, W)`), bukan per-image skip. Akibatnya, piksel false positive dari foto `normal_skin` di dalam batch ikut memperbesar denominator kardinalitas → **menghasilkan gradien negatif langsung untuk menekan FP**!
  - Wajib dilindungi unit test: untuk input batch yang 100% mask kosong dengan `logits = +5.0`, `loss > 0` dan `logits.grad.abs().max() > 0`.

#### A3.3 Perbaikan Preprocessing, Sampling, & Stabilisasi Stage 2 (`scripts/train_v6_stage2.py`)
1. **Padding ROI Bukan Hitam Murni**:
   - Ganti `Image.new("RGB", (side, side), (0, 0, 0))` menjadi **ImageNet mean fill `(124, 116, 104)`** (dan ablasikan vs **reflect/edge padding** pada 5-Fold OOF). Padding diterapkan identik di training dan `inference.py`.
2. **Resolution Parity (`train == export == inference`)**:
   - Ablasikan `320×320` vs `384×384` secara adil pada OOF CV (keduanya dilatih dan dievaluasi di resolusi yang sama).
   - `scripts/export_v6_onnx.py` wajib membaca `image_size` langsung dari metadata checkpoint (`ckpt["image_size"]`) — tidak lagi hardcode `STAGE2_SIZE = 320` sehingga tidak mungkin terjadi mismatch `384 → 320` lagi.
3. **100% Data Utilization + Stabilisasi Small-Dataset**:
   - Ubah `batch_size=4` dengan **`gradient_accumulation_steps=2`** (efektif batch = `8`) dan **`drop_last=False`** → tidak ada lagi 7 gambar/epoch yang terbuang.
   - Tambahkan **Model EMA (`decay=0.99`)** yang diupdate setiap optimizer step dan dievaluasi pada validation fold untuk menghilangkan osilasi metrik liar antar epoch (`62.7% → 59.5% → 63.5%`).
   - Tambahkan **Gradient Clipping (`max_norm=1.0`)**.
4. **Penanganan Bersih Kelas `Other` (Class 5)**:
   - Selama training Stage 2, map piksel berlabel `5 (other)` (`0.05%` total piksel luka) ke `ignore_index=255` sehingga bobot class `other` tidak menyumbang noise gradien, sementara arsitektur output tetap `6` channel (atau logit class `5` tidak mengganggu 4 kelas klinis utama) dan `analysis.tissues.other` di API tetap kompatibel (`0.0%`).
5. **Penyelarasan Objective Stage 2 dengan Mode C**:
   - Uji ablasi di OOF CV:
     - **Baseline 6-Class Loss**: CE + Dice pada kelas `0..4` (ignoring `5`).
     - **Hybrid Mode-C-Aligned Loss**: `0.7 * MaskedTissueLoss(classes 1..4 inside GT wound)` + `0.3 * FullROILoss(classes 0..4)` — menguji apakah melatih Stage 2 agar fokus membedakan jaringan *di dalam luka* langsung menaikkan Slough & Epithelial ketika dipasangkan dengan Mode C.

---

### Workstream A4 — Post-Hoc Probability Calibration (Temperature Scaling)

Tujuan: Membuat `stage1_mean_prob`, `stage2_confidence`, dan `stage2_entropy` di `POST /predict` & `/metrics/summary` benar-benar mencerminkan akurasi nyata (menghilangkan kasus *overconfident when wrong* seperti `P28T_1` & `P6T_6`).

1. **Fitting Script (`scripts/calibrate_v6.py`)**:
   - Kumpulkan seluruh **OOF raw logits** (Stage 1 binary logits & Stage 2 tissue logits di dalam mask) dari 5-Fold CV.
   - Optimalkan 2 parameter skalar dengan L-BFGS untuk meminimalkan Negative Log-Likelihood (NLL):
     - $T_1 > 0$: $p_1 = \sigma(\text{logit}_1 / T_1)$
     - $T_2 > 0$: $p_2 = \text{softmax}(\text{logit}_{2, 1..4} / T_2)$
   - Catat perubahan **NLL** dan **ECE (10-bin)** sebelum vs sesudah kalibrasi pada OOF dan verifikasi bahwa **argmax / Dice tidak berubah sama sekali** (temperature scaling bersifat monotonic terhadap ranking kelas!).
2. **Integrasi Runtime (`inference.py` & `monitoring.py`)**:
   - Tambahkan env-configurable `STAGE1_TEMPERATURE` & `STAGE2_TEMPERATURE` (default hasil fitting OOF, fallback `1.0`).
   - Re-kalibrasi threshold alert `LOW_STAGE1_CONFIDENCE_THRESHOLD` dan `LOW_STAGE2_CONFIDENCE_THRESHOLD` di `monitoring.py` dengan mencari titik potong pada OOF yang memaksimalkan F1 deteksi *"gambar dengan Clinical-3 < 50% atau Wound Dice < 75%"*.
   - **Cost di production**: **0 MB RAM tambahan, `< 0.1 ms` latency**.

---

### Workstream A5 — Unit Tests, Parity Checks & Regression Guard

Tambahkan suite test baru `tests/test_pipeline_v61.py` (mengikuti pola `unittest` di `tests/test_monitoring.py`):

1. `test_folds_zero_patient_and_holdout_leakage`: Memastikan 0% irisan pasien antar fold dan 0% irisan file dengan `LUTSeg/val.txt`.
2. `test_letterbox_roundtrip_all_aspect_ratios`: Uji `letterbox` → `unletterbox` pada rasio `288×640`, `640×1422`, `512×512`, `640×480` (error geometris `< 1px`).
3. `test_connected_components_and_multi_roi`: Uji pure-NumPy CC + noise filtering + box merging pada 3 kasus sintetis: (a) 1 luka normal, (b) 2 luka terpisah (simulasi `Patient_5`), (c) 1 luka + 2 blob noise kecil (simulasi `P6T_7`) + benchmark waktu `< 5 ms`.
4. `test_safe_binary_loss_nonzero_grad_on_empty_mask`: Memastikan empty mask dengan `logit=+5.0` menghasilkan `loss > 0` dan `grad > 0`.
5. `test_temperature_scaling_preserves_argmax`: Memastikan `T > 0` hanya mengubah confidence/entropy tanpa mengubah class prediction.
6. `test_onnx_pytorch_parity`: Memastikan export Stage 1 & Stage 2 membaca resolusi dari checkpoint dan `max_abs_diff < 1e-3`.
7. Jalankan ulang `tests/test_monitoring.py` secara penuh untuk menjamin kontrak API & telemetry tetap 100% hijau.

---

## 4. Matriks Ablasi Terkontrol (1 Variabel per Eksperimen)

Agar setiap perubahan terbukti memberi kontribusi nyata (bukan tebak-tebakan), semua eksperimen dicatat di `reports/v6_1_ablation_results.json` menggunakan **5-Fold OOF**:

| ID | Eksperimen | Perubahan dari Sebelumnya | Metrik Pembanding Utama |
| :-: | :--- | :--- | :--- |
| **A0** | **V6 Baseline on 5-Fold OOF** | Reproduce recipe V6 saat ini di 5-fold CV *(anchor pembanding adil)* | OOF Wound Dice, C3, C4, Per-Patient Dice, ECE |
| **A1** | **+ Per-Component Multi-ROI** | Ganti single-box ROI → per-component ROI + noise filter *(bisa diuji langsung ke bobot V6 existing!)* | OOF C3/C4 + ROI ratio pada gambar multi-wound |
| **A2** | **+ Stage 1 Fixes** | Letterbox resize + `BatchAwareBinaryLoss` + bilinear prob upsample | OOF Wound Dice, Epi Recall, Normal FPR |
| **A3** | **+ Stage 2 Fixes (320 vs 384)** | ImageNet-mean/reflect padding + `drop_last=False` (`bs=4, acc=2`) + EMA + ignore `other` + Hybrid Mode-C loss + uji `320` vs `384` | OOF C3, C4, Slough, Necrotic, CPU latency |
| **A4** | **+ Temperature Scaling** | Fit `T1, T2` pada OOF logits + retune threshold low-confidence | OOF ECE, NLL, Low-Conf Failure Detection F1 |
| **A5** | **Final Holdout Verification** | Kunci konfigurasi pemenang OOF → evaluasi **sekali** pada `LUTSeg/val.txt` + benchmark Docker `1024 MB` | Holdout Wound Dice, C3, C4, Peak RSS, p95 Latency |

---

## 5. Pemetaan File yang Akan Dibuat / Dimodifikasi

| File | Aksi | Ringkasan Perubahan |
| :--- | :---: | :--- |
| `scripts/build_lutseg_folds.py` | **Baru** | Generator deterministik `data/LUTSeg/folds_5.json` (stratified by patient + necrotic) + anti-leakage assertions |
| `roi_utils.py` | **Baru** | Helper shared di root repo (ikut ter-copy di `Dockerfile`): `letterbox_image`, `unletterbox_array`, pure-NumPy run-length `connected_components_8`, `extract_filtered_multi_rois` (dengan smart area-ratio split gate), `crop_and_pad_square` (mean/reflect/black fill) |
| `src/woundvision/losses.py` | **Baru** | `BatchAwareBinaryLoss` (fix empty-mask Dice dead gradient) + `HybridTissueLoss` (ignore `other`, Mode-C aligned) |
| `src/woundvision/evaluate.py` | **Update** | Tambah `clinical_4_dice`, per-patient macro dice, confusion matrix, `compute_ece` & NLL |
| `scripts/train_v6_stage1.py` | **Update** | Dukungan `--fold` / `--all-folds`, letterbox resize, `BatchAwareBinaryLoss`, simpan OOF logits |
| `scripts/train_v6_stage2.py` | **Update** | Dukungan `--fold` / `--all-folds`, `bs=4` + `grad_accum=2` (`drop_last=False`), EMA, padding fix, ignore `other`, simpan OOF logits |
| `scripts/calibrate_v6.py` | **Baru** | Temperature scaling (`T1, T2`) pada OOF logits + rekomendasi threshold monitoring |
| `scripts/export_v6_onnx.py` | **Update** | Baca `image_size` otomatis dari checkpoint + verify parity & CPU benchmark |
| `inference.py` | **Update** | Integrasi letterbox Stage 1, bilinear `p1` upsample, pure-NumPy multi-ROI sequential `batch=1`, mean padding, `T1/T2` scaling |
| `monitoring.py` | **Update** | Update default `LOW_STAGE1/STAGE2_CONFIDENCE_THRESHOLD` hasil kalibrasi OOF + log `roi_count` |
| `tests/test_pipeline_v61.py` | **Baru** | Unit & regression test lengkap untuk A1–A5 |

---

## 6. Risiko Teknis & Mitigasi

| Risiko | Dampak | Mitigasi |
| :--- | :--- | :--- |
| Multi-ROI menjalankan Stage 2 hingga `3×` pada foto multi-luka → latency naik | p95 melewati `750 ms` pada kasus multi-luka | (1) Mayoritas foto hanya 1 luka (`roi_count=1`, 0 overhead); (2) Merge box yang overlap; (3) Cap `MAX_ROIS=3` (configurable env); (4) Sequential `batch=1` agar Peak RAM tetap aman. |
| Stage 2 `384×384` terlalu lambat di VPS CPU `2` threads (`+44%` FLOPs vs `320`) | Latency > `750 ms` | Di ablasi **A3**, bandingkan *exact* `320` vs `384` (skor OOF vs CPU ms). Hanya naik ke `384` jika gain C3/C4 `>= +1.0%` **dan** p95 tetap `< 750 ms`. |
| Pure-NumPy connected components lambat di gambar resolusi tinggi (`3120×4160`) | Menambah latency puluhan ms | Jalankan CC **di grid Stage 1 (`320×320` atau `160×160`)**, bukan di resolusi original `3120×4160`, lalu skalakan koordinat bounding box ke ukuran asli (`< 3 ms`). |
| Perubahan padding / letterbox di `inference.py` tidak kompatibel dengan bobot V6 lama saat rollback | Degradasi jika rollback ONNX lama | Sediakan flag env `STAGE1_LETTERBOX=true/false` & `MULTI_ROI_ENABLED=true/false` atau versioning artefak ONNX eksplisit (`woundvision_v6_1_*.onnx`) di Hugging Face. |

---

## 7. Roadmap Eksekusi Bertahap (4–5 Hari Kerja)

### Hari 1 — Evaluation Harness & Fold Infrastructure (Workstream A1)
- [x] Buat `scripts/build_lutseg_folds.py` dan generate `data/LUTSeg/folds_5.json` (verifikasi 0% patient overlap & 0% holdout overlap).
- [x] Upgrade `src/woundvision/evaluate.py` (Clinical-4, per-patient mean±std, confusion matrix, ECE/NLL).
- [ ] Jalankan baseline **A0** pada 5-Fold OOF di MPS/GPU untuk mendapat angka anchor yang adil.

### Hari 2 — Pure-NumPy Multi-ROI & Shared Geometry Utilities (Workstream A2 + A3.1)
- [x] Implementasikan `roi_utils.py` (letterbox/unletterbox, pure-NumPy 8-CC `< 3 ms`, noise filter, box merging + `split_area_ratio_threshold`, ImageNet-mean/reflect padding).
- [x] Jalankan ablasi **A1** via `scripts/benchmark_v6_ablation.py` terhadap bobot V6 existing (disimpan di `reports/v6_1_ablation_results.json`; default `MULTI_ROI_ENABLED=false` dipertahankan agar 100% parity-safe untuk bobot V6 lama sebelum Stage 2 dilatih ulang).
- [x] Tulis unit tests di `tests/test_pipeline_v61.py` untuk A1–A5 (`15/15` pass bersama `tests/test_monitoring.py`).

### Hari 3 — Loss Fix & Retrain 5-Fold Stage 1 & Stage 2 (Workstream A3)
- [x] Implementasikan `src/woundvision/losses.py` (`BatchAwareBinaryLoss`, `HybridTissueLoss`, `ModelEMA`) + unit test non-zero gradient pada empty mask.
- [x] Update `scripts/train_v6_stage1.py` (5-fold CV, letterbox, safe loss, EMA, OOF logit export) + smoke test pass.
- [ ] Jalankan training penuh ablasi **A2** (5-fold OOF Stage 1 di MPS/GPU).
- [x] Update `scripts/train_v6_stage2.py` (5-fold CV, EMA, `bs=4`/`grad_accum=2`, `drop_last=False`, ignore `other`, padding fix, OOF logit export) + smoke test pass.
- [ ] Jalankan training penuh ablasi **A3** (`320` vs `384`, `ce_dice` vs `hybrid_mode_c`) di 5-fold OOF pada MPS/GPU.

### Hari 4 — Calibration, ONNX Export & End-to-End Parity (Workstream A4 + A5)
- [x] Buat `scripts/calibrate_v6.py` (L-BFGS Temperature Scaling `T1, T2` + low-confidence threshold guide) + unit & smoke test pass.
- [ ] Jalankan `scripts/calibrate_v6.py` pada OOF logits penuh hasil A2 & A3 (**A4**).
- [x] Update `scripts/export_v6_onnx.py` (auto-read resolution dari checkpoint + parity check `< 1e-3`).
- [x] Update `inference.py`, `monitoring.py`, `app.py`, `Dockerfile`, `.env.example`; seluruh `tests/test_pipeline_v61.py` & `tests/test_monitoring.py` (`15/15`) pass.

### Hari 5 — Final Holdout Verification, Docker Benchmark & Go/No-Go Gate
- [ ] Export `woundvision_v6_1_stage1_wound.onnx` & `woundvision_v6_1_stage2_tissue.onnx` dan evaluasi **sekali** pada holdout `LUTSeg/val.txt` + `normal_skin_val` (**A5**).
- [ ] Benchmark container Docker dengan batas `1024 MB` RAM & `2` vCPU (cek single-wound latency, multi-wound latency, dan Peak RSS).
- [ ] **Go / No-Go Gate V6.1**: Promote ke production (`salmanid/woundvision-ai` + Easypanel) **hanya jika**:
  1. OOF CV meningkat konsisten vs **A0** pada Wound Dice dan Clinical-3/4.
  2. Holdout `LUTSeg/val.txt`: `Wound Dice >= 86.5%`, `Clinical-3 >= 65.5%`, `Normal FPR = 0.0%`.
  3. OOF ECE turun `>= 30%` relatif.
  4. Docker Peak RSS `< 550 MB` dan p95 latency `< 750 ms` dengan 0 test failures.
- [ ] Setelah V6.1 stabil di production → lanjut ke **Phase B (`V6.5`: Two-Phase Stage 1 + Modern Backbone + 5-Fold Knowledge Distillation)**.

---

## 8. Perintah Eksekusi Training 5-Fold (MPS / GPU)

```bash
# 1. Stage 1 — 5-Fold CV (A2: Letterbox + BatchAwareBinaryLoss + EMA)
.venv/bin/python scripts/train_v6_stage1.py \
  --folds-file data/LUTSeg/folds_5.json --all-folds \
  --encoder resnet18 --image-size 320 --epochs 15 --batch-size 8 --lr 3e-4 \
  --letterbox --loss-mode batch_bce_dice --ema-decay 0.99 \
  --out-name v6_1_stage1_resnet18_320

# 2. Stage 2 — 5-Fold CV (A3: Mean Padding + Hybrid Mode-C Loss + EMA + bs=4x2)
.venv/bin/python scripts/train_v6_stage2.py \
  --folds-file data/LUTSeg/folds_5.json --all-folds \
  --encoder resnet34 --image-size 320 --epochs 25 --batch-size 4 --grad-accum 2 --lr 1e-4 \
  --init-v5 --pad-mode mean --loss-mode hybrid_mode_c --ignore-other --ema-decay 0.99 \
  --stage1-run-dir runs/v6_1_stage1_resnet18_320 --stage1-th 0.4 \
  --out-name v6_1_stage2_resnet34_320

# 3. Kalibrasi Post-Hoc Temperature Scaling pada OOF Logits (A4)
.venv/bin/python scripts/calibrate_v6.py \
  --stage1-oof runs/v6_1_stage1_resnet18_320/oof_stage1_combined.npz \
  --stage2-oof runs/v6_1_stage2_resnet34_320/oof_stage2_combined.npz \
  --out reports/v6_1_calibration.json

# 4. Export ONNX (auto-read resolusi native dari checkpoint + parity check)
.venv/bin/python scripts/export_v6_onnx.py \
  --stage1-ckpt runs/v6_1_stage1_resnet18_320/fold_0/best_stage1.pth \
  --stage2-ckpt runs/v6_1_stage2_resnet34_320/fold_0/best_stage2.pth \
  --stage1-out models/woundvision_v6_1_stage1_wound.onnx \
  --stage2-out models/woundvision_v6_1_stage2_tissue.onnx \
  --metadata-out reports/v6_1_export_meta.json
```
