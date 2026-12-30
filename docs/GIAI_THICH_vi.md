# Giải thích toàn bộ project CXR-CropEmbed (tiếng Việt)

## 1. Một câu tóm tắt

Cho máy đọc ảnh X-quang ngực và đoán 14 bệnh. Thay vì dạy lại cả một mạng lớn từ đầu (tốn hàng giờ GPU mỗi
lần thử), project **mượn một model đã học sẵn rất nhiều ảnh X-quang (RAD-DINO), giữ nguyên nó**, chỉ dùng nó để
"tóm tắt" mỗi ảnh thành một bảng số, rồi **dạy một model nhỏ (head) đọc bảng số đó** để đoán bệnh.

## 2. Bài toán

- **Dữ liệu train/test**: NIH ChestX-ray14 — 112,120 ảnh X-quang ngực của ~30,000 bệnh nhân (Mỹ).
- **Nhãn**: 14 bệnh (Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax,
  Consolidation, Edema, Emphysema, Fibrosis, Pleural Thickening, Hernia). Một ảnh có thể có nhiều bệnh cùng
  lúc → **multi-label** (không phải chọn 1 trong 14).
- **Chia dữ liệu**: dùng **split chính thức** của NIH: test = 25,596 ảnh trong `test_list.txt`. Phần còn lại tách
  10% bệnh nhân làm val (kiểm tra trong lúc train), 90% làm train. Tách **theo bệnh nhân** để một người không vừa
  ở train vừa ở test.
- **Kiểm định ngoài**: VinDr-CXR — 15,000 ảnh của 2 bệnh viện ở Hà Nội, do bác sĩ đọc (≥ 2/3 bác sĩ đồng ý mới
  tính là có bệnh). Model **không học trên ảnh này**, chỉ đem ra thi.

## 3. Pipeline từ đầu đến cuối

```
Ảnh X-quang
   │
   ├─(1) Crop API: PSPNet tìm 2 lá phổi → cắt khung phổi (+8% lề)     [notebook 01]
   │
   ├─(2) Embedding API: RAD-DINO (đóng băng) biến ảnh → token          [notebook 02, 10, 13]
   │        lưu ra file .npy (chỉ làm 1 lần)
   │
   ├─(3) Head: model nhỏ học từ file .npy → 14 xác suất                 [notebook 03, 11, 12, 14]
   │        (linear / MLP / attention head)
   │
   └─(4) Đánh giá: AUROC + khoảng tin cậy + so sánh cặp + VinDr         [notebook 05, 06, 07, 12]
```

### Bước 1 — Crop API (cắt vùng phổi)

- Model **PSPNet** (đã train sẵn, của thư viện torchxrayvision) tô vùng phổi trái và phải → lấy khung chữ nhật bao
  cả hai, nới thêm 8%. Nếu tô hỏng (vùng quá nhỏ) thì dùng ảnh gốc.
- Ý tưởng: bỏ chữ, dây điện, vùng bụng… để model tập trung vào phổi.
- Kết quả thật: **crop chỉ giúp model ImageNet** (+0.01 đến +0.02). Với RAD-DINO thì **không giúp**, vì embedding
  của ảnh full và ảnh crop gần như giống hệt (cosine 0.994) — RAD-DINO được train để "không quan tâm" việc bị cắt.
  → Các thí nghiệm sau (10–14) chỉ dùng ảnh full.

### Bước 2 — Embedding API (biến ảnh thành số)

- **Embedding** = một dãy số đại diện cho nội dung ảnh. Hai ảnh giống nhau về bệnh → hai dãy số gần nhau.
- **Encoder/backbone** = mạng sinh ra embedding. Ta **đóng băng** (frozen) nó: không sửa trọng số, chỉ chạy
  xuôi (forward) để lấy số.
- RAD-DINO là một **ViT**: cắt ảnh 518×518 px thành lưới 37×37 ô vuông (mỗi ô 14×14 px), mỗi ô thành một
  **token** 768 số. Thêm một token đặc biệt **CLS** tóm tắt cả ảnh.
  - Bản đầu (notebook 02): chỉ lưu CLS → mỗi ảnh = 768 số.
  - Bản mới (notebook 10): lưu CLS + các patch token, gộp lưới 37×37 xuống 8×8 cho vừa RAM →
    mỗi ảnh = 65 × 768 số (1 CLS + 64 patch). Cả NIH = ~11 GB.
- Chạy 1 lần (~2.5 h GPU) rồi lưu file `.npy`. Sau đó mọi thí nghiệm chỉ đọc file này → **train vài phút**.
- Các encoder đã thử: ImageNet DenseNet-121, xrv CheXpert DenseNet, **RAD-DINO**, BiomedCLIP, CheXFound.
  RAD-DINO tốt nhất.

### Bước 3 — Head (phần duy nhất được train)

- **Head** = mạng nhỏ đặt "trên đầu" encoder, biến embedding → 14 xác suất bệnh.
- 3 loại đã thử:
  1. **Linear**: 1 phép nhân ma trận. Đơn giản nhất.
  2. **MLP**: 2 lớp có hàm phi tuyến. Đọc token CLS → 0.802.
  3. **Attention head** (đóng góp chính): mỗi bệnh có **một "câu hỏi" (query)** riêng mà model tự học. Query của
     bệnh X "nhìn" khắp 64 ô patch, chọn ô nào quan trọng với bệnh X (ví dụ query Cardiomegaly nhìn vào tim),
     gom thông tin các ô đó lại → ra xác suất bệnh X. Cộng thêm một nhánh tắt từ CLS. → **0.827**.
  Vì sao tốt hơn: CLS nén cả ảnh vào 1 vector nên mất thông tin vị trí; bệnh nhỏ, khu trú (Emphysema,
  Pneumothorax, Nodule) bị chìm. Attention head giữ lại thông tin từng vùng.
- Cách train: loss **BCE**, optimizer **AdamW**, learning rate giảm dần kiểu **cosine**, dừng sớm (**early stopping**)
  khi AUROC trên val không tăng 5 epoch.

### Bước 4 — Đánh giá

- **AUROC** từng bệnh, rồi lấy trung bình 14 bệnh = **mean AUROC** (con số chính).
- **Bootstrap 95% CI**: lấy mẫu lại tập test 1000 lần → khoảng mà kết quả thật có thể dao động.
- **Paired bootstrap**: so 2 model trên **cùng** các mẫu lấy lại → biết chênh lệch có thật hay do may (p-value).
- **Ensemble**: trộn xác suất 2 model (w·A + (1−w)·B), w chọn trên val.
- **Seeds**: train lại 3 lần với 3 khởi tạo ngẫu nhiên khác nhau → xem kết quả có ổn định không.
- **External validation**: đem model sang VinDr (9 bệnh trùng với NIH) mà không train lại.

## 4. Kết quả chính

| Model | NIH test (14 bệnh) | VinDr (9 bệnh) | Thời gian train |
|---|---|---|---|
| DenseNet-121 fine-tune toàn bộ | 0.808 | 0.873 | 1.9 h mỗi lần |
| RAD-DINO + MLP (CLS) | 0.802 | 0.878 | vài giây |
| **RAD-DINO + attention head** (3 seed) | **0.827 ± 0.001** | **0.906 ± 0.003** | ~2.6 phút |

- Attention head hơn fine-tune **+0.018** trên NIH (p < 0.001), ở **cả 14/14 bệnh**; trên VinDr hơn ~+0.03.
- Ngang các foundation model fine-tune toàn bộ (EVA-X-S 0.828), thấp hơn EVA-X-B (0.835) → **không** gọi là SOTA.
- Chi phí thật: trích token 1 lần ~2.5 h + mỗi lần train head ~2.6 phút (fine-tune: 1.9 h **mỗi lần**).

## 5. Chống "ăn gian" (để số liệu đáng tin)

- Dùng split chính thức, tách val theo bệnh nhân, chỉ đụng test 1 lần.
- Không dùng model nào đã học **nhãn** NIH (bỏ weights `all`/`nih` của torchxrayvision).
- RAD-DINO và CheXFound có thấy **ảnh** NIH lúc pretrain (không có nhãn) → ghi rõ là hạn chế.
- Mọi lựa chọn (epoch, trọng số ensemble, ngưỡng) đều chọn trên val.

## 6. Bảng từ viết tắt và thuật ngữ

### Dữ liệu và bài toán

| Từ | Viết đầy đủ | Nghĩa |
|---|---|---|
| CXR | Chest X-Ray | X-quang ngực |
| NIH | National Institutes of Health | Viện Y tế Quốc gia Mỹ; ở đây là bộ NIH ChestX-ray14 |
| ChestX-ray14 | — | Bộ 112k ảnh, 14 nhãn của NIH |
| VinDr-CXR | Vingroup Big Data Institute – CXR | Bộ ảnh X-quang Việt Nam, nhãn do bác sĩ đọc |
| Multi-label | — | Một ảnh có thể mang nhiều nhãn cùng lúc |
| Split | — | Cách chia train / val / test |
| Train / Val / Test | training / validation / test | Học / chỉnh trong lúc học / thi cuối (chỉ 1 lần) |
| External validation | — | Thi trên dữ liệu nơi khác, model chưa từng thấy |
| Label leakage | rò nhãn | Model vô tình đã thấy đáp án của tập test |

### Model và kiến trúc

| Từ | Viết đầy đủ | Nghĩa |
|---|---|---|
| CNN | Convolutional Neural Network | Mạng tích chập — loại mạng ảnh "cổ điển" |
| DenseNet-121 | Densely Connected Network, 121 lớp | CNN nổi tiếng; CheXNet dùng nó. Là baseline fine-tune của mình |
| ImageNet | — | Bộ 1.2 triệu ảnh đời thường (chó, mèo, xe…) dùng để pretrain model |
| PSPNet | Pyramid Scene Parsing Network | Mạng phân vùng ảnh (segmentation); ở đây tô vùng phổi |
| Segmentation | — | Tô từng pixel thuộc vật thể nào (ở đây: phổi hay không) |
| ViT | Vision Transformer | Mạng Transformer cho ảnh: cắt ảnh thành ô, xử lý như chuỗi từ |
| ViT-B/14, ViT-L/16 | Base / Large, ô 14 / 16 px | Cỡ mạng (B ~86 triệu, L ~300 triệu tham số) và kích thước ô |
| Patch | — | Một ô vuông nhỏ của ảnh (14×14 px với RAD-DINO) |
| Token | — | Vector số đại diện cho một patch (hoặc cho cả ảnh nếu là CLS) |
| CLS token | classification token | Token đặc biệt tóm tắt toàn bộ ảnh |
| Register token | — | Token phụ ViT dùng làm "bộ nhớ nháp"; CheXFound có 4, ta bỏ qua |
| DINO | self-**DI**stillation with **NO** labels | Cách train tự giám sát của Meta: model học bằng cách so 2 góc nhìn của cùng 1 ảnh, không cần nhãn |
| DINOv2 | DINO version 2 | Bản cải tiến của DINO (Meta, 2023) |
| RAD-DINO | RADiology + DINO | DINOv2 ViT-B/14 do Microsoft train trên ~880k ảnh X-quang |
| CheXFound | Chest X-ray Foundation model | DINOv2 ViT-L/16, train trên ~1 triệu ảnh X-quang (paper bạn đọc ban đầu) |
| GLoRI | Global and Local Representations Integration | Head của CheXFound: query theo nhãn + token toàn cục — gần giống attention head của mình |
| BiomedCLIP | Biomedical CLIP | Model ảnh–chữ của Microsoft train trên hình + chú thích từ bài báo PubMed |
| CLIP | Contrastive Language–Image Pre-training | Cách train ghép ảnh với câu mô tả (OpenAI) |
| EVA-X | — | Foundation model X-quang (2024), fine-tune toàn bộ, 0.835 trên NIH |
| xrv | torchxrayvision | Thư viện model X-quang; `xrv_chex` = DenseNet train có nhãn trên CheXpert |
| Foundation model | — | Model rất lớn, train trên dữ liệu khổng lồ, dùng lại cho nhiều việc |
| Encoder / backbone | — | Phần mạng biến ảnh thành embedding |
| Embedding | — | Dãy số tóm tắt nội dung ảnh |
| Frozen / đóng băng | — | Giữ nguyên trọng số, không train |
| Head | — | Mạng nhỏ đặt trên encoder, ra kết quả cuối |
| Linear head | — | Head 1 lớp nhân ma trận |
| MLP | Multi-Layer Perceptron | Mạng vài lớp fully-connected + hàm phi tuyến |
| Attn / attention | — | Cơ chế cho model "chú ý" vào phần quan trọng của đầu vào |
| Cross-attention | — | Query của nhãn nhìn vào các token ảnh (khác self-attention: token nhìn lẫn nhau) |
| Query | — | "Câu hỏi" học được; mỗi bệnh 1 query |
| Multi-head attention (8 heads) | — | Chạy 8 phép attention song song, mỗi cái nhìn theo một kiểu |
| FFN | Feed-Forward Network | Khối MLP nhỏ sau attention |
| LayerNorm | Layer Normalization | Chuẩn hoá giá trị để train ổn định |
| ML-Decoder | Multi-Label Decoder | Paper 2021 đề xuất head query-theo-nhãn — ý tưởng gốc của attention head |
| Fine-tune (end-to-end) | — | Train lại toàn bộ mạng trên dữ liệu mới |
| Pretrain | — | Giai đoạn train trước trên dữ liệu lớn |
| Self-supervised (SSL) | tự giám sát | Học từ ảnh không cần nhãn |
| Supervised | có giám sát | Học có nhãn |
| Parameters | tham số | Các con số bên trong mạng được học |

### Train

| Từ | Viết đầy đủ | Nghĩa |
|---|---|---|
| BCE | Binary Cross-Entropy | Hàm loss cho bài toán có/không từng nhãn |
| Loss | — | Độ sai; train = làm loss nhỏ lại |
| AdamW | Adam with decoupled Weight decay | Thuật toán cập nhật trọng số phổ biến |
| LR | Learning rate | Bước học — mỗi lần sửa trọng số bao nhiêu |
| Cosine schedule | — | LR giảm dần theo đường cong cos |
| Weight decay (wd) | — | Phạt trọng số lớn, chống overfit |
| Dropout | — | Tắt ngẫu nhiên một số nơ-ron khi train, chống overfit |
| Epoch | — | Một lượt đi hết tập train |
| Batch | — | Nhóm ảnh xử lý cùng lúc |
| Early stopping / patience | — | Dừng khi val không cải thiện sau N epoch (N = patience = 5) |
| Overfit | — | Học thuộc tập train, kém trên dữ liệu mới |
| Seed | — | Số khởi tạo ngẫu nhiên; đổi seed để kiểm tra độ ổn định |
| fp16 / autocast | 16-bit floating point | Tính bằng số 16-bit cho nhanh, đỡ tốn bộ nhớ |
| Cache | — | Lưu kết quả để khỏi tính lại |
| `.npy` | NumPy array file | File lưu mảng số |
| Memmap | memory-mapped file | Đọc file lớn từng phần mà không nạp hết vào RAM |

### Đánh giá

| Từ | Viết đầy đủ | Nghĩa |
|---|---|---|
| AUROC / AUC | Area Under the ROC Curve | Xác suất model chấm điểm ảnh có bệnh cao hơn ảnh không bệnh. 0.5 = đoán bừa, 1.0 = hoàn hảo |
| ROC | Receiver Operating Characteristic | Đường cong độ nhạy vs (1 − độ đặc hiệu) khi đổi ngưỡng |
| Mean AUROC | — | Trung bình AUROC 14 bệnh — con số chính để so |
| CI | Confidence Interval | Khoảng tin cậy (95%) |
| Bootstrap | — | Lấy mẫu lại có hoàn lại nhiều lần để ước lượng độ dao động |
| Paired bootstrap | — | Bootstrap trên cùng ảnh cho cả 2 model → so sánh công bằng |
| p-value | — | Xác suất thấy chênh lệch này nếu thật ra 2 model bằng nhau; < 0.05 = có ý nghĩa |
| Sensitivity (sens) | độ nhạy, recall | Trong người có bệnh, bắt được bao nhiêu % |
| Specificity (spec) | độ đặc hiệu | Trong người không bệnh, nói đúng "không bệnh" bao nhiêu % |
| PPV | Positive Predictive Value | Trong các ca model báo bệnh, bao nhiêu % thật sự có bệnh |
| F1 | — | Trung bình điều hoà của precision và recall |
| Threshold | ngưỡng | Xác suất ≥ ngưỡng thì báo "có bệnh" |
| Ensemble | — | Trộn dự đoán nhiều model |
| SOTA | State Of The Art | Tốt nhất hiện tại — mình **không** claim |
| Cosine similarity | — | Độ giống nhau giữa 2 vector (1 = giống hệt) |
| PCA | Principal Component Analysis | Nén vector nhiều chiều xuống 3 chiều để vẽ màu (dùng kiểm tra CheXFound load đúng) |

### Công cụ

| Từ | Nghĩa |
|---|---|
| API (trong project này) | Mỗi bước tốn kém đóng gói thành 1 hàm gọi được, chạy 1 lần, lưu cache (Crop API, Embedding API) |
| Kaggle notebook | Môi trường chạy code miễn phí có GPU (quota 30 h/tuần) |
| T4 / T4 x2 | GPU NVIDIA Tesla T4 (16 GB); x2 = 2 GPU |
| Hugging Face (HF) | Kho lưu model; RAD-DINO, CheXFound tải từ đây |
| torch.hub | Cơ chế tải code model từ GitHub (dùng để dựng kiến trúc DINOv2 cho CheXFound) |
| DataParallel | Chia batch cho nhiều GPU chạy song song |
| Gradio | Thư viện làm giao diện web cho demo |
| papermill | Công cụ Kaggle dùng để chạy notebook khi Save Version |

## 7. Thứ tự notebook

| # | Làm gì |
|---|---|
| 01 | Crop phổi bằng PSPNet cho 112k ảnh NIH |
| 02a–d | Trích embedding (CLS) của 4 encoder, ảnh full và crop |
| 03 | Train head linear/MLP cho mọi cấu hình |
| 04a/b | Fine-tune DenseNet-121 (ảnh full / crop) |
| 05 | Gom bảng so sánh |
| 06 | Paired bootstrap, ngưỡng, cosine full vs crop |
| 07 | Kiểm định ngoài trên VinDr |
| 08, 09 | Xuất model và ảnh mẫu cho demo |
| 10 | Trích patch token RAD-DINO |
| 11 | Attention head (1 seed) |
| 12 | Attention head 3 seed + VinDr |
| 13 | Trích token CheXFound (NIH + VinDr) |
| 14 | So CheXFound vs RAD-DINO với cùng head |
