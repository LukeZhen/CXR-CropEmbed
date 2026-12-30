# CXR-CropEmbed

**Crop-then-Embed: tối ưu phân loại 14 bệnh trên NIH ChestX-ray14 bằng pipeline gọi API
(crop vùng phổi + embedding từ foundation model) và so sánh với fine-tuning end-to-end.**

## Đề tài (bản làm lại)

Bản cũ (PRISM-CXR, segmentation SIIM, Dice 0.15) được thay bằng bài toán rõ hơn, dễ so sánh:

- **Task**: multi-label classification 14 bệnh, NIH ChestX-ray14, **split chính thức**
  (`test_list.txt`, 25,596 ảnh); val = 10% bệnh nhân của `train_val_list.txt`.
- **Metric**: mean AUROC trên 14 nhãn + AUROC từng nhãn, kèm 95% CI bootstrap.
- **Pipeline "API"** (`src/cxr_api.py`):
  1. **Crop API**: `LungCropper` (torchxrayvision ChestX-Det PSPNet) → bbox phổi trái ∪ phải
     + margin 8%, fallback ảnh gốc nếu mask hỏng. Chạy 1 lần, cache `boxes.csv`.
  2. **Embedding API**: `get_embedder(name)` → backbone đóng băng, cache `{name}_{full|crop}.npy`.
  3. **Head**: linear / MLP trên embedding cache → train vài phút thay vì vài giờ.

### Câu hỏi nghiên cứu

- **RQ1**: Crop phổi có tăng AUROC so với ảnh gốc không? Với backbone nào?
  (Crop có thể bất lợi cho nhãn nằm ngoài phổi như Hernia → có thêm biến thể `full+crop` concat.)
- **RQ2**: Loại embedding nào tốt nhất: ImageNet chung / CXR có giám sát / CXR tự giám sát /
  vision-language y sinh?
- **RQ3**: Embedding cache + head nhẹ có bằng fine-tuning end-to-end không, và tốn bao nhiêu
  thời gian train so với nó?

### Các model so sánh

| Nhóm | Model | Ghi chú |
|---|---|---|
| Embedding API | `imagenet_densenet121` | DenseNet-121 ImageNet đóng băng (baseline chung) |
| Embedding API | `xrv_chex` | torchxrayvision DenseNet-121, supervised trên **CheXpert** (cố ý không dùng weights `all`/`nih` để tránh rò nhãn NIH) |
| Embedding API | `rad_dino` | Microsoft RAD-DINO, DINOv2 ViT-B/14, SSL trên ~880k CXR (**có ảnh NIH, không có nhãn** → ghi rõ trong báo cáo) |
| Embedding API | `biomedclip` | Microsoft BiomedCLIP ViT-B/16, CLIP trên PubMed |
| Fine-tune | DenseNet-121 end-to-end (full / crop) | Kiểu CheXNet, chạy trên cùng split |
| Đã công bố | Wang 2017 (0.745), Baltruschat 2019 (0.785), Guendel 2018 (0.807) | Cùng split chính thức. **Kiểm tra lại số trong paper gốc trước khi trích.** CheXNet (0.841) dùng split ngẫu nhiên → không so trực tiếp. |

Mỗi backbone × {full, crop, full+crop} × {linear, MLP} = 24 cấu hình head + 2 run fine-tune.

## Cách chạy (Kaggle, GPU T4/P100, Internet ON)

Input chung: dataset Kaggle **`nih-chest-xrays/data`**. Notebook sinh từ `build_notebooks.py`
— **sửa `src/cxr_api.py` rồi chạy lại `python build_notebooks.py`**, không sửa tay notebook.

| Bước | Notebook | Input thêm | Output | Ước tính |
|---|---|---|---|---|
| 1 | `01_lung_crop` | — | `boxes.csv`, `crop_qc.png` | 4.3 h (đo thực tế) |
| 2 | `02a`–`02d_embed_*` (4 notebook) | output 01 | `*_full.npy`, `*_crop.npy` | RAD-DINO 4.6 h (đo thực tế) |
| 3 | `03_train_heads` | output 02a–d | `results_heads.csv` | ~30 min |
| 4 | `04a`/`04b_finetune_densenet121_*` | output 01 (04b) | `results_finetune.csv` | ~1.5 h mỗi cái |
| 5 | `05_compare` | output 03, 04a, 04b | bảng + `crop_vs_full.png` + `per_label_auroc.csv` | CPU |
| 6 | `06_analysis` | NIH + output 01, 02a–d, 04a, 04b | `paired_bootstrap.csv`, `operating_point_*.csv`, `cosine_full_vs_crop.csv`, `preds_val_test.npz` | ~30 min GPU |
| 7 | `07_external_vindr` | NIH + output 01, 02c, 04a, 04b + VinDr (xem dưới) | `results_external.csv`, `external_per_label.csv`, `vindr_qc.png` | ~1 h GPU |
| 10 | `10_embed_rad_dino_tokens` | — | `rad_dino_tokens8_full.npy` (CLS + patch token gộp 8×8, ~11 GB), `index.csv` | ~2.5 h GPU |
| 11 | `11_attn_head` | output 10; tuỳ chọn output 06 (`preds_val_test.npz`) | `results_attn.csv`, `paired_bootstrap_attn.csv`, `per_label_auroc_attn.csv`, `attn_maps.png`, `attn_head.pt` | 35 min GPU (đo thực tế), ~15 GB RAM |
| 12 | `12_rad_dino_seeds_vindr` | output 10, 11, 04a + VinDr (như 07) | `results_seeds_rad_dino.csv`, `paired_bootstrap_vindr_rad_dino.csv`, `per_label_vindr_rad_dino.csv`, `preds_rad_dino_seeds.npz`, `vindr_index.csv` | ~1–1.5 h GPU |
| 13 | `13_embed_chexfound_tokens` (**GPU T4 x2**) | VinDr (như 07) | `chexfound_tokens8_full.npy` (~15 GB), `vindr_chexfound_tokens8.npy`, `index.csv`, `vindr_index.csv`, `chexfound_pca_check.png` | vài giờ GPU (log in img/s) |
| 14 | `14_chexfound_vs_rad_dino` | output 12, 13 | `results_chexfound.csv`, `paired_bootstrap_chexfound.csv`, `per_label_*_chexfound.csv`, `attn_maps_chexfound.png` | ~1 h GPU, ~20 GB RAM |

**Input VinDr-CXR cho 07**: (1) competition `vinbigdata-chest-xray-abnormalities-detection`
(bấm Join/Late Submission một lần để được dùng `train.csv`) và (2) một dataset bản PNG/JPG
của ảnh train (tìm "vinbigdata png" trên Kaggle, độ phân giải nào cũng được). Notebook tự dò
`train.csv` theo cột `image_id/class_name/rad_id` và tìm ảnh theo `image_id`; DICOM không
đọc. Xem `vindr_qc.png`: phổi phải **tối** trên nền thân **sáng** (nếu ngược → bản PNG đó
chưa xử lý MONOCHROME1, đổi dataset khác). 06 và 07 chạy song song được.

Tổng ~10–11 h GPU, nằm trong quota 30 h/tuần của Kaggle. Bước 2 và 4 có thể chạy song song
(mỗi notebook một session). Mẹo: đặt `LIMIT = 200` trong cell setup để chạy thử nhanh trước.
Notebook 02 bị timeout thì chạy lại — view đã xong sẽ được bỏ qua.

### Thí nghiệm bổ sung: head attention trên patch token (10, 11)

Head của 03 chỉ thấy token CLS (cả ảnh nén thành 1 vector) — nghi là lý do thua fine-tune ở bệnh tổn thương nhỏ
(Emphysema, Hernia). `api.AttnHead`: mỗi nhãn có 1 query học được, cross-attention lên 64 patch token (RAD-DINO
37×37 gộp về 8×8) + nhánh tắt tuyến tính từ CLS — kiểu ML-Decoder / GLoRI của CheXFound. Backbone vẫn đóng băng.
11 so sánh trên **cùng file token**: MLP trên CLS (= 03), MLP trên [CLS, trung bình patch], và head attention;
nếu gắn output 06 thì so thêm với fine-tune và thử ensemble (trọng số chọn trên val). Đã smoke-test local
(RTX 3050 Ti, RAD-DINO thật, dữ liệu giả): chạy hết, CLS trong file token trùng khớp embedding của 02c.

**Kết quả thật (Kaggle 2026-11-19, NIH test chính thức, 1 seed; file trong `results/attn/`):**

| Model | Mean AUROC [95% CI] | Train |
|---|---|---|
| RAD-DINO + MLP, CLS (= 03) | 0.8015 [0.797, 0.806] | 9 s |
| RAD-DINO + MLP, [CLS, mean patch] | 0.8150 [0.811, 0.819] | 2 s |
| **RAD-DINO + attention head** | **0.8260 [0.822, 0.830]** | 158 s |
| DenseNet-121 fine-tune (06) | 0.8080 | 1.9 h |
| Ensemble attn + fine-tune (w = 0.7 chọn trên val) | 0.8337 [0.830, 0.838] | — |

Paired bootstrap: attn − CLS +0.0245, attn − mean patch +0.0110, attn − fine-tune +0.0180 (đều p < 0.001).
Attn hơn fine-tune ở cả 14/14 nhãn (lớn nhất Emphysema, Pneumothorax). 158 s chỉ tính train head; trích token
(10) tốn ~2.5 h một lần. Chưa có: nhiều seed, VinDr → 12; so với CheXFound cùng head → 13, 14.
Không viết "state of the art": EVA-X-B (0.835) và RayDINO (0.838) báo cáo cao hơn.

## Demo (`demo/`)

App Gradio chạy offline: ảnh X-quang → khung phổi + attention + 14 xác suất. Cần `demo_head.pt` và
`demo_samples/` xuất từ notebook `08_export_demo` (Kaggle). Xem `demo/README.md`.

## Bài nộp (`report/`)

| File | Nội dung | Build lại |
|---|---|---|
| `CropEmbed_paper_YZU.docx` / `.pdf` | Paper theo template YZU IBPI (bìa có advisor, 2 cột, 13 hình, 8 bảng) | `python report/make_figures_arxiv.py` (env `xray_env`, 1 lần), rồi `python report/build_paper_yzu.py`, xuất PDF bằng Word |
| `CropEmbed_arxiv.docx` / `.pdf` | Cùng nội dung, format arXiv (1 cột) | `python report/build_paper_arxiv.py`, xuất PDF bằng Word |
| `CropEmbed_overleaf.zip`, `overleaf/` | Cùng paper dạng LaTeX để upload Overleaf (pdfLaTeX) | `python report/make_overleaf.py` |
| `CropEmbed_slides_YZU.pptx` / `.pdf` | 24 slide theo style slide mẫu YZU (xanh lá / đen) | `python report/build_slides_yzu.py` |
| `CropEmbed_poster_YZU.pptx` / `.pdf` | Poster A0 theo style poster mẫu YZU (navy / vàng, logo YZU) | `python report/build_poster_yzu.py` |
| `figures/*.png`, `figures_green/`, `figures_navy/` | Hình dùng chung (300 dpi), 3 bảng màu | `THEME=default\|green\|navy python report/make_figures.py` (env `xray_env`) |

Các script build dùng Python hệ thống (có `python-pptx`, `python-docx`). Thông tin nhóm (tên, MSSV, email,
advisor) nằm ở phần `# ---- fill these in` đầu mỗi script `build_*_yzu.py`.

## Kiểm tra local

`src/cxr_api.py` đã được smoke-test trên GPU local (RTX 3050 Ti) với dữ liệu NIH giả
(load_nih, crop, 4 embedder, train head, evaluate, fine-tune, notebook 03/04/05). Weights thật
của RAD-DINO/BiomedCLIP chưa được tải về local (mạng chậm) — lần chạy Kaggle đầu tiên với
`LIMIT = 200` là bước xác nhận cuối.

## Kết quả (Kaggle, 2026-10-24)

File gốc trong `results/` (`results_heads.txt`, `results_finetune.txt`, `per_label_auroc.txt`,
`crop_vs_full.png`). Test = official split (25,596 ảnh), CI = bootstrap 95% (1000 mẫu, không ghép cặp).

### Bảng chính

| Method | View | Test mean AUROC | 95% CI | Thời gian train |
|---|---|---|---|---|
| DenseNet-121 fine-tune end-to-end | full | **0.8080** | 0.8040–0.8122 | 1.9 h |
| DenseNet-121 fine-tune end-to-end | crop | 0.8072 | 0.8026–0.8114 | 5.4 h ¹ |
| Guendel 2018 (công bố) | full | 0.807 | | |
| **RAD-DINO + MLP** (API) | full+crop | **0.8021** | 0.7973–0.8070 | 2 s ² |
| RAD-DINO + MLP | full | 0.8014 | 0.7970–0.8060 | 2 s ² |
| RAD-DINO + linear | full+crop | 0.7920 | 0.7869–0.7966 | 5 s ² |
| Baltruschat 2019 (công bố) | full | 0.785 | | |
| BiomedCLIP + MLP | full+crop | 0.7559 | 0.7505–0.7609 | 3 s ² |
| ImageNet DenseNet-121 + MLP | crop | 0.7469 | 0.7421–0.7518 | 2 s ² |
| Wang 2017 (công bố) | full | 0.745 | | |
| xrv CheXpert DenseNet + MLP | full+crop | 0.7108 | 0.7048–0.7163 | 3 s ² |

¹ Cùng số epoch và cùng code với bản full; chênh thời gian nhiều khả năng do môi trường
Kaggle (GPU/CPU khác nhau giữa các session), không phải do crop — không dùng con số này để
kết luận crop chậm hơn. Kết quả 04a nằm ở `results/results_finetune1.txt`.
² Chỉ tính thời gian train head. Chi phí một lần (T4, 112k ảnh NIH, từ log Kaggle): crop
PSPNet 4.3 h (7.2 ảnh/s, fallback 320 ảnh = 0.29%, box trung bình 65% diện tích ảnh);
embedding RAD-DINO 4.6 h cho 2 view (~2.3 h/view, 13.5 ảnh/s). Full+crop cần ~8.9 h trước head
đầu tiên; RAD-DINO chỉ ảnh gốc (~2.3 h) cho kết quả ngang full+crop (p = 0.50).

### Crop vs full (mean AUROC, head trên embedding)

| Backbone | Head | full | crop | full+crop | crop − full |
|---|---|---|---|---|---|
| imagenet_densenet121 | linear | 0.6834 | 0.7048 | 0.7272 | **+0.021** |
| imagenet_densenet121 | mlp | 0.7368 | 0.7469 | 0.7455 | **+0.010** |
| biomedclip | linear | 0.7284 | 0.7197 | 0.7275 | −0.009 |
| biomedclip | mlp | 0.7500 | 0.7511 | 0.7559 | +0.001 |
| rad_dino | linear | 0.7746 | 0.7740 | 0.7920 | −0.001 |
| rad_dino | mlp | 0.8014 | 0.8012 | 0.8021 | −0.000 |
| xrv_chex | linear | 0.6709 | 0.6635 | 0.6634 | −0.007 |
| xrv_chex | mlp | 0.6992 | 0.7042 | 0.7108 | +0.005 |
| DenseNet-121 fine-tune | end2end | 0.8080 | 0.8072 | — | −0.001 |

### Nhận xét theo câu hỏi nghiên cứu

- **RQ1 — Crop**: crop phổi chỉ giúp rõ với backbone ImageNet chung (+0.010 đến +0.021),
  gần như không đổi với RAD-DINO và fine-tune, lẫn lộn với BiomedCLIP/xrv. Ghép `full+crop`
  ổn định hơn crop đơn (tốt nhất ở 5/8 cấu hình; RAD-DINO linear +0.018). Giả thuyết cho
  RAD-DINO: DINO được train để CLS bất biến với crop toàn cục → cần kiểm tra bằng cosine
  similarity giữa `rad_dino_full.npy` và `rad_dino_crop.npy`.
- **RQ2 — Embedding**: RAD-DINO (CXR self-supervised) vượt xa các loại còn lại
  (0.80 vs ≤0.76). Bất ngờ: xrv CheXpert-supervised **thấp nhất** (0.71), dưới cả ImageNet.
  MLP luôn hơn linear (+0.02 đến +0.05).
- **RQ3 — API vs fine-tune**: head tốt nhất kém fine-tune ~0.006 mean AUROC (CI gần chạm
  nhau), ngang Guendel 2018 và vượt Wang 2017 / Baltruschat 2019, trong khi train head mất vài
  giây so với 1.9–5.4 h fine-tune mỗi run. Theo nhãn, RAD-DINO head thắng fine-tune ở
  Pneumothorax (0.875 vs 0.849), Infiltration, Mass, Pleural_Thickening; thua rõ ở
  Emphysema (0.864 vs 0.898), Hernia (0.871 vs 0.908), Effusion.
- **Hạn chế**: RAD-DINO và PSPNet có thấy ảnh NIH khi pretrain (không nhãn).

### Notebook 06 — kiểm định (paired bootstrap, 1000 lần)

| So sánh (A − B) | Chênh lệch | 95% CI | p |
|---|---|---|---|
| Fine-tune (full) − RAD-DINO+MLP (full+crop) | +0.0059 | +0.0025 … +0.0094 | 0.002 |
| ImageNet+linear: crop − full | +0.0214 | +0.0160 … +0.0267 | < 0.001 |
| ImageNet+MLP: crop − full | +0.0101 | +0.0063 … +0.0139 | < 0.001 |
| RAD-DINO+MLP: crop − full | −0.0002 | −0.0008 … +0.0004 | 0.44 |
| Fine-tune: crop − full | −0.0008 | −0.0039 … +0.0018 | 0.56 |
| RAD-DINO+linear: full+crop − full | +0.0175 | +0.0128 … +0.0221 | < 0.001 |
| RAD-DINO+MLP: full+crop − full | +0.0007 | −0.0013 … +0.0027 | 0.50 |
| RAD-DINO − BiomedCLIP (MLP, full+crop) | +0.0463 | +0.0410 … +0.0515 | < 0.001 |

Cosine full vs crop (trung vị): RAD-DINO 0.994, xrv 0.933, BiomedCLIP 0.833, ImageNet 0.714 →
xác nhận RAD-DINO gần như bất biến với crop. Tại ngưỡng max-F1 (val): fine-tune sens 0.385 /
spec 0.908 / F1 0.320; RAD-DINO head sens 0.399 / spec 0.894 / F1 0.306 (trung bình 14 nhãn).

### Notebook 07 — external validation VinDr-CXR (9 lớp chung, nhãn ≥ 2/3 bác sĩ)

| Method | NIH test (9 lớp) | VinDr-CXR |
|---|---|---|
| RAD-DINO + MLP (full+crop) | 0.795 | **0.878** |
| Fine-tune (full) | 0.794 | 0.873 |
| Fine-tune (crop) | 0.793 | **0.878** |

15,000 ảnh VinDr (train của cuộc thi, PNG 1024), crop fallback 0/15,000. Không suy giảm khi
sang dữ liệu Việt Nam; AUROC VinDr cao hơn chủ yếu vì nhãn sạch hơn (bác sĩ đọc, đồng thuận
≥ 2/3), không phải vì mô hình tốt hơn. Paired bootstrap trên VinDr: fine-tune (full) − RAD-DINO
head = −0.0049 (CI −0.0123 … +0.0025, p = 0.20) → khác biệt trên NIH không còn trên dữ liệu ngoài.
Atelectasis (62 ca) và Pneumothorax (58 ca) ít ca dương tính → AUROC từng lớp dao động lớn.
