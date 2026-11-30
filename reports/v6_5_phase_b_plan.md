# WoundVision AI — V6.5 Phase B Plan: Two-Phase Domain Adaptation, Modern Backbones, 4-Channel Stage 2 & 5-Fold Distillation

> **Status**: Implemented (Engineering & 20/20 Tests Pass — Ready for Colab T4 Training)  
> **Production Baseline**: `V6-TwoStage` (`U-Net ResNet18` + `U-Net ResNet34`, Holdout `Wound Dice 85.94%`, `Clinical-3 64.04%`, `Clinical-4 58.80%`, `Epi 43.1%`, `Slough 48.2%`, `Gran 78.0%`, `Necr 65.9%`, `Normal FPR 0.0%`, CPU `p50 439 ms / p95 542 ms`)  
> **Phase A Anchor (`V6.1` 5-Fold OOF, 34 patients / 111 images)**:
> - Stage 1 OOF `Wound Dice`: `81.99%` (`mean_fold 80.13% ± 9.45%`, `th=0.40`)
> - Stage 2 OOF `Oracle ROI`: `Clinical-3 47.38% ± 9.21%`, `Clinical-4 53.18% ± 6.31%` *(under-trained akibat EMA lag 9 epoch)*
> - Stage 2 Temperature Scaling (`T2=1.505`): **ECE turun `-89.62%`** (`0.1249 → 0.0130`, `argmax` 100% utuh)
> **Goal**: Menembus bottleneck utama yang terbukti di audit V6 & V6.1 — (1) **DFU vs LUTSeg label shift** di Stage 1 (`Patient_28` & `Epithelial`), (2) **representasi tekstur Slough/Epithelial** + under-training di Stage 2, dan (3) **varians dataset kecil (111 gambar)** lewat **5-Fold Multi-Architecture Teacher Ensemble → Knowledge Distillation ke 1 Student ONNX ringan** — sambil menjaga budget VPS (`1024 MB` RAM, 2 vCPU, p95 `< 650 ms`, zero dependency baru di production).

---

## 1. Pelajaran Empiris dari Phase A (`V6.1`) yang Memandu Desain Phase B

| Temuan Phase A (`V6.1` Colab Run) | Implikasi Desain di Phase B (`V6.5`) |
| :--- | :--- |
| **`V6.1` Stage 1** (`letterbox` + `BatchAwareBinaryLoss`) sudah menaikkan `Necrotic` (`+1.1%`) dan `Clinical-3` (`64.11%`) saat dipasangkan ke `V6` Stage 2, tetapi **`Patient_28` (65–91% Epithelial) tetap anjlok di `34.3%`**. | Perlu **Two-Phase Stage 1 Domain Adaptation**: Phase 1A pretrain pada seluruh data (`DFU + FUSeg + LUTSeg + hard negatives`), lalu **Phase 1B fine-tune khusus pada `LUTSeg + hard negatives`** dengan *discriminative LR* (encoder `0.1×`) sehingga batas luka beralih 100% ke definisi *epithelial-inclusive* LUTSeg. |
| **`V6.1` Stage 2** turun ke `60.1%` murni karena **EMA lag (~9 epoch)** pada `decay=0.99` dengan hanya `11` step/epoch + decoder random init yang hanya dilatih `~25` epoch di `lr=2e-4`. | Perbaiki training recipe Stage 2: **`bs=4, grad_accum=1`** (`~23` step/epoch), **discriminative LR** (encoder `1e-4`, decoder `5e-4`), **warmup 3 epoch + cosine 55–60 epoch**, **`ema_decay=0.92`** (lag ~0.5 epoch), serta **class-balanced oversampling** untuk gambar ber-`Necrotic` (`21/111`) & `Slough` tinggi. |
| **Stage 2 tidak tahu persis di mana batas Stage 1**, sehingga Mode C sering mengklasifikasi ulang tepi *Epithelial* menjadi *Slough* (terbukti di uji Oracle Stage 1). | Ubah Stage 2 menjadi **4-Channel Wound-Conditioned Segmenter (`RGB + Stage 1 Wound Prior`)**: saat training pakai GT binary mask yang diberi jitter morfologi/blur agar tahan error Stage 1; saat inference pakai peta probabilitas kontinu `p1` dari Stage 1. |
| **Varians antar fold sangat tinggi (`±9.45%` S1, `±9.21%` S2)** sehingga 1 checkpoint tunggal mudah noisy di pasien baru. | Latih **5-Fold Teacher Ensemble** (mendukung multi-arsitektur komplementer: **`FPN + mit_b2`** [Transformer] + **`Unet + tu-convnext_tiny`** [Modern ConvNet]), lalu lakukan **Knowledge Distillation (KL-Divergence + GT Loss)** ke **1 Student ONNX ringan** — mendapat generalisasi ensemble dengan biaya inferensi 1 model! |
| Bug kecil di `calibrate_v6.py` / `train_v6_stage2.py`: `low_confidence_threshold_guide` mengira `106/111` gambar gagal karena per-image `clinical_3_dice` membagi 3 padahal `90/111` gambar tak punya `Necrotic`. | Ganti skor per-gambar menjadi **`clinical_3_present_dice`** (hanya rata-rata kelas yang hadir pada gambar tsb) + konsistenkan threshold Stage 1 pasca scaling $T_1$. |

---

## 2. Benchmark Empiris Kandidat Arsitektur (ONNX FP32 `opset 17`, `320×320`, CPU `2` Threads)

Seluruh kandidat telah diverifikasi langsung pada environment repo (`smp 0.6.0`, `onnxruntime`, `enable_cpu_mem_arena=False`):

| Arsitektur + Encoder | Input Ch | Ukuran ONNX | CPU Latency (1 pass) | Max Parity Diff | Peran di Phase B (`V6.5`) |
| :--- | :-: | :---: | :---: | :---: | :--- |
| **`FPN + mit_b1`** *(SegFormer)* | 3 | `57.48 MB` | **`115.4 ms`** | `3.94e-05` | **Stage 1 Primary** (global self-attention tangguh untuk batas epitel & eschar gelap; 2× H-Flip TTA `~230 ms`) |
| **`Unet + tu-convnext_atto`** | 3 | **`22.05 MB`** | **`86.2 ms`** | `5.28e-06` | **Stage 1 Distilled Ultra-Light** (opsi paling ringan untuk VPS `512–768 MB`) |
| **`FPN + mit_b2`** *(SegFormer)* | 4 | `99.67 MB` | **`168.5 ms`** | `3.70e-05` | **Stage 2 Teacher #1 / Primary Student** (lebih cepat `-25%` dari ResNet34 `223 ms`!) |
| **`Unet + tu-convnext_tiny`** | 4 | `121.70 MB` | `226.4 ms` | `9.89e-06` | **Stage 2 Teacher #2** (inductive bias ConvNet modern — komplementer terhadap `mit_b2` untuk ensemble distillation!) |
| **`Unet + efficientnet-b2`** | 4 | **`36.38 MB`** | **`98.4 ms`** | `7.15e-07` | **Stage 2 Distilled Light Student** (total S1+S2 hanya `~94 MB` & `~330 ms` CPU!) |
| *Referensi V6: `Unet + resnet34`* | *3/4* | *`93.22 MB`* | *`223.3 ms`* | *`1.29e-03`* | *Baseline lama (kalah kecepatan & kapasitas global dibanding `FPN + mit_b2`)* |

---

## 3. Target Performa & Go / No-Go Gate `V6.5`

| Metrik | Baseline `V6` (Prod) | Anchor `V6.1` (OOF) | Target `V6.5` (5-Fold OOF) | Go/No-Go Gate Holdout (`LUTSeg/val.txt`) |
| :--- | :---: | :---: | :---: | :---: |
| **Wound Dice (Binary)** | `85.94%` | `81.99%` | **`>= 85.0%`** (`+3%` OOF) | **`>= 88.0%`** *(termasuk lonjakan `Patient_28`)* |
| **Clinical-3 Macro Dice** *(Slo/Gra/Nec)* | `64.04%` | `47.38%` *(undertrained)* | **`>= 64.0%`** | **`>= 68.0%`** *(target stretch `70%–74%`)* |
| **Clinical-4 Macro Dice** *(Epi/Slo/Gra/Nec)* | `58.80%` | `53.18%` | **`>= 61.0%`** | **`>= 64.0%`** |
| **Epithelial Dice** | `43.09%` | — | — | **`>= 52.0%`** |
| **Slough Dice** | `48.18%` | — | — | **`>= 53.0%`** |
| **Normal Skin FPR** | `0.0%` | `0.0%` | **`0.0%`** | **`0.0%`** |
| **Stage 2 Calibration ECE (OOF)** | `0.1249` | `0.0130` *(T2)* | **`< 0.03`** | **Turun >= 50% relatif** |
| **Local / VPS CPU Latency (p95)** | `542 ms` | `627 ms` | — | **`< 650 ms`** *(single wound)* |
| **Container Peak RSS (`1024 MB` limit)** | `~515 MB` | `~515 MB` | — | **`< 550 MB`** |

---

## 4. Desain 5 Workstream Teknis Phase B (`V6.5`)

### Workstream B0 — Shared Model Factory & Bugfixes dari Phase A
1. **Unified Factory (`src/woundvision/model.py`)**:
   - Tambahkan `build_seg_model(arch, encoder, in_channels, classes, pretrained)` yang mendukung `Unet`, `FPN`, `UnetPlusPlus`, `MAnet` + seluruh encoder SMP/timm (`resnet18/34`, `mit_b1/b2`, `tu-convnext_atto/tiny`, `efficientnet-b2`) serta helper `split_encoder_decoder_params(model)` untuk *discriminative learning rate*.
   - Tetap pertahankan `build_model()` lama agar script historis (`scripts/check_evaluation.py`, `scripts/visualize_predictions.py`) 100% kompatibel.
2. **Perbaikan Bug Phase A**:
   - `evaluate_oracle_roi` menyimpan `clinical_3_present_dice` & `clinical_4_present_dice` di OOF per-image metadata; `scripts/calibrate_v6.py` otomatis memakai `clinical_3_present_dice` agar `LOW_STAGE2_CONFIDENCE_THRESHOLD` akurat.
   - `scripts/calibrate_v6.py` juga melakukan sweep threshold Stage 1 **setelah** scaling $T_1$ (`calibrated_best_threshold`) agar tidak terjadi pergeseran threshold efektif di `inference.py`.
   - `scripts/train_v6_stage2.py`: default `ema_decay=0.92`, `grad_accum=1`, `epochs=55`, warmup + cosine scheduler, discriminative LR (`encoder_lr = 0.2 * lr`, `decoder_lr = lr`).

### Workstream B1 — Stage 1 Two-Phase Domain Adaptation & Diverse Hard Negatives
Di [scripts/train_v6_stage1.py](file:///Users/salman/Projects/AI/WoundVision-AI/scripts/train_v6_stage1.py):
1. **Dukungan `--arch`** (`FPN` default baru untuk V6.5, tetap support `Unet`) + `--encoder mit_b1`.
2. **Two-Phase Training (`--two-phase`, `--phase2-epochs 12`, `--phase2-lr 1.5e-4`, `--phase2-encoder-lr-mult 0.15`)**:
   - **Phase 1A (Pretrain)**: Latih di `LUTSeg/fold_train` (`repeat=3`) + `DFUC2022` (300) + `FUSeg` (200) + `normal_skin_train` (42) + **Synthetic Hard Negatives** (crop area kulit sehat/background yang diambil secara deterministik dari luar bbox luka `LUTSeg/fold_train` — memberikan ratusan *hard negative* kulit pasien asli lintas pencahayaan & skin tone dengan **0% leakage**!).
   - **Phase 1B (LUTSeg Domain Fine-Tune)**: Hapus `DFUC2022` & `FUSeg` dari dataloader; fine-tune **hanya pada `LUTSeg/fold_train` + `normal_skin_train` + LUTSeg peri-wound/background hard-negative crops** dengan *discriminative LR* (`encoder 0.15×`, `decoder 1.0×`).
   - Hasil yang diharapkan: Stage 1 mempertahankan generalisasi global dari 500 foto DFU sekaligus mengkalibrasi ulang batas tepi luka ke definisi *epithelial-inclusive* LUTSeg.
3. **Focal-Tversky + BCE Option (`--loss-mode bce_tversky`)**:
   - Tambah `BatchFocalTverskyLoss` ($\alpha=0.35, \beta=0.65, \gamma=1.33$) di [src/woundvision/losses.py](file:///Users/salman/Projects/AI/WoundVision-AI/src/woundvision/losses.py) untuk memberi bobot lebih pada recall tepi epitel & eschar gelap sambil tetap menekan false positive di kulit sehat.

### Workstream B2 — Stage 2: 4-Channel Wound-Conditioned Modern Backbone + Class-Balanced Sampling
Di [scripts/train_v6_stage2.py](file:///Users/salman/Projects/AI/WoundVision-AI/scripts/train_v6_stage2.py):
1. **4-Channel Input (`--use-wound-prior`)**:
   - Input tensor `(B, 4, H, W)`: 3 channel RGB ternormalisasi ImageNet + 1 channel **`wound_prior` (`[0.0, 1.0]`, centered `(prior - 0.5) * 2.0` → `[-1.0, +1.0]`)**.
   - **Realistic Stage 1 Prior Perturbation saat Training**: pada GT binary mask di ROI, terapkan secara acak:
     - Morphological dilation atau erosion acak (`max_pool2d` / `-max_pool2d`, kernel `3..9`, prob `0.7`)
     - Random soft blur (`avg_pool2d`, kernel `3..7`, prob `0.6`)
     - Random probability scaling (`0.55..1.0`) + occasional border dropout (`prob 0.15`)
     - Random prior-blanking (`prob 0.08`, channel 4 diset `0.0`) agar Stage 2 tetap robust jika Stage 1 confidence rendah!
2. **Class-Balanced Oversampling (`--class-balanced-sampler`)**:
   - `WeightedRandomSampler` per epoch: bobot sampel `1.0` + `+1.5` jika mengandung `Necrotic` (`21/111` gambar) + `+0.5` jika proporsi `Slough > 15%` dari luka.
3. **Color-Preserving + Camera Robustness Augmentation**:
   - Pertahankan *no hue shift*, tambahkan augmentasi kamera HP yang realistis: mild gamma (`0.88–1.12`), mild white-balance channel gain (`±6%` R/B terkontrol agar merah/kuning tidak tertukar), mild Gaussian blur (`radius 0.3–1.0`), dan JPEG compression artifact ringan (`quality 65–95`).
4. **Upgrade Loss (`FocalTversky + Weighted CE` di dalam `HybridTissueLoss`)**:
   - Tambahkan `--focal-gamma 1.5` (Focal Cross-Entropy) untuk fokus pada piksel batas *Slough ↔ Granulation* yang sulit.

### Workstream B3 — 5-Fold Multi-Backbone Teacher Ensemble → Knowledge Distillation (`scripts/distill_v6_5.py`)
Script khusus distilasi yang berjalan bersih untuk **Stage 1** maupun **Stage 2**:
1. **Stage 1 Distillation (`--task stage1`)**:
   - Muat 5 checkpoint fold (`fold_0..fold_4` `FPN + mit_b1`) sebagai frozen **Teacher Ensemble** (prediksi rata-rata probabilitas + H-Flip TTA!).
   - Latih **1 Student ringan** (`FPN + mit_b1` `57 MB` atau `Unet + tu-convnext_atto` `22 MB`) pada `LUTSeg/train.txt` + hard negatives (+ opsional DFU) dengan loss:
     $$\mathcal{L}_{S1} = (1 - \alpha)\,\mathcal{L}_{\text{GT}}(z_s, y) + \alpha\,T_{\text{kd}}^2\,\text{BCE}(\sigma(z_s / T_{\text{kd}}),\; \bar{p}_{\text{teacher}})$$
2. **Stage 2 Distillation (`--task stage2`)**:
   - Muat **5-Fold Teacher Ensemble** — mendukung 1 arsitektur (`5× FPN mit_b2`) **atau** multi-arsitektur (`5× FPN mit_b2 + 5× Unet tu-convnext_tiny` = 10 teacher komplementer!).
   - Latih **1 Student ONNX ringan** (`FPN + mit_b2` `99 MB / 168 ms` atau `Unet + efficientnet-b2` `36 MB / 98 ms`) pada seluruh `LUTSeg/train.txt` (`111` gambar) dengan:
     $$\mathcal{L}_{S2} = (1 - \alpha)\,\mathcal{L}_{\text{HybridGT}}(z_s, y) + \alpha\,T_{\text{kd}}^2\,\text{KL}\!\left(\text{softmax}(\bar{z}_t / T_{\text{kd}}) \,\|\, \text{softmax}(z_s / T_{\text{kd}})\right)$$
   - *(Opsional Research Track `--unlabeled-manifest data/stage1_train.csv`)*: Tambahkan **Semi-Supervised Knowledge Distillation** pada 500 gambar ROI `DFUC2022 + FUSeg` menggunakan pseudo-soft-targets dari Teacher Ensemble hanya pada piksel dengan `confidence >= 0.75`! Default **OFF** agar build produksi Stage 2 tetap 100% murni `CC BY 4.0` kecuali diaktifkan eksplisit.

### Workstream B4 — Auto-Detect Runtime & ONNX Export (`inference.py`, `export_v6_onnx.py`)
1. **`scripts/export_v6_onnx.py`**:
   - Otomatis membaca `arch` (`Unet`/`FPN`/dst.), `encoder`, `in_channels` (`3` atau `4`), dan `image_size` langsung dari metadata checkpoint!
   - Mendukung ekspor baik V6 lama (fallback `arch="Unet", in_channels=3`) maupun V6.5 baru tanpa perubahan argumen wajib.
2. **`inference.py`**:
   - Otomatis mendeteksi **`in_channels` (`3` vs `4`)** dan **`image_size`** dari ONNX session input shape (`session.get_inputs()[0].shape`)!
   - Jika Stage 2 adalah **4-channel**, secara otomatis memotong & mem-pad peta probabilitas kontinu Stage 1 (`p1_orig` dengan padding `0.0`), menskalakan ke `[-1, +1]`, lalu menggabungkannya sebagai channel ke-4 ke Stage 2 — **100% zero config mismatch & 100% backward compatible dengan V6 3-channel!**
   - Tambahkan dukungan optional **ONNX Runtime INT8 dynamic quantization** (uji parity & speed di `export_v6_onnx.py --quantize-int8` bila ingin hemat RAM lebih jauh).

### Workstream B5 — Tests & 1-Click Colab Notebook (`notebooks/WoundVision_V6_5_Colab.ipynb`)
1. Tambahkan `tests/test_phase_b_v65.py`:
   - Uji `build_seg_model` (`FPN + mit_b1`, `FPN + mit_b2 4-ch`, `Unet + efficientnet-b2 4-ch`, `Unet + tu-convnext_atto`), `split_encoder_decoder_params`.
   - Uji `BatchFocalTverskyLoss` (non-zero grad pada empty mask), `HybridTissueLoss(focal_gamma=1.5)`.
   - Uji `perturb_wound_prior` (range `[0, 1]`, shape parity, stochasticity).
   - Uji **4-Channel ONNX export + auto-detection di `inference.py`** end-to-end (mock/mini ONNX session 4-channel).
   - Uji `clinical_3_present_dice` fix di `calibrate_v6.py` + `calibrated_best_threshold` Stage 1.
   - Uji `distill_v6_5.py` KL distillation loss finite & decreasing step check.
2. Buat **`notebooks/WoundVision_V6_5_Colab.ipynb`** (1-klik Run All di T4 GPU, ~30–40 menit, auto-resume Google Drive):
   - Stage 1 Two-Phase 5-Fold CV (`FPN + mit_b1`) → Stage 1 Distillation ke 1 student ONNX
   - Stage 2 4-Channel 5-Fold CV (`FPN + mit_b2` + opsional `Unet + tu-convnext_tiny`) → Stage 2 5-Fold Distillation ke 1 student ONNX (`FPN + mit_b2` dan/atau `Unet + efficientnet-b2`)
   - Post-Hoc Calibration ($T_1, T_2$ + `clinical_3_present_dice` threshold guide)
   - Holdout Verification & Go/No-Go Gate V6.5 + Google Drive backup!

---

## 5. Checklist Eksekusi Phase B

- [x] Tambahkan `colab/` ke `.gitignore`
- [x] Benchmark ONNX CPU & parity untuk kandidat arsitektur modern (`mit_b1`, `mit_b2`, `convnext_atto/tiny`, `efficientnet-b2`)
- [x] Upgrade `src/woundvision/model.py`, `src/woundvision/losses.py`, `scripts/calibrate_v6.py` (Workstream B0)
- [x] Upgrade `scripts/train_v6_stage1.py` dengan Two-Phase Domain Adaptation + synthetic LUTSeg hard-negative crops + `FPN`/`mit_b1` (Workstream B1)
- [x] Upgrade `scripts/train_v6_stage2.py` dengan 4-channel wound prior + realistic prior perturbation + discriminative LR + `ema_decay=0.92` + class-balanced sampler + `clinical_3_present_dice` (Workstream B2)
- [x] Buat `scripts/distill_v6_5.py` untuk 5-Fold Ensemble Knowledge Distillation Stage 1 & Stage 2 (Workstream B3)
- [x] Upgrade `scripts/export_v6_onnx.py` & `inference.py` dengan auto-detect `arch` & `4-channel` input (Workstream B4)
- [x] Tulis `tests/test_phase_b_v65.py`, buat `notebooks/WoundVision_V6_5_Colab.ipynb`, verifikasi semua unit test (`20/20` pass) + end-to-end smoke test (Workstream B5)
- [ ] Jalankan training penuh V6.5 di Colab T4 GPU & verifikasi Go/No-Go Gate!
