"""Nội dung tiếng Việt của tài liệu tóm tắt dự án + ôn bảo vệ (dựng bằng build_study_guide.py)."""

BLOCKS = [
    ("title", "Crop-then-Embed", "Tóm tắt dự án và tài liệu ôn bảo vệ",
     ["Token của foundation model đóng băng và head Label-Query Attention",
      "cho phân loại đa nhãn ảnh X-quang ngực", "",
      "Duong Bao Loc  ·  Hoang Vy Khang", "Giáo viên hướng dẫn: Prof. Naeem Ul Islam",
      "International Bachelor's Program for Informatics, Yuan Ze University", "Tháng 11/2026"]),
    ("pagebreak",),

    # =============================================================================================
    ("h1", "Phần A — Tụi mình đã làm gì"),
    ("h2", "A1. Dự án trong một phút"),
    ("p", "Tụi mình làm một hệ thống đọc ảnh X-quang ngực thẳng và trả về xác suất của **14 bệnh** (Atelectasis – "
          "xẹp phổi, Cardiomegaly – tim to, Effusion – tràn dịch màng phổi, Infiltration – thâm nhiễm, Mass – khối "
          "u, Nodule – nốt, Pneumonia – viêm phổi, Pneumothorax – tràn khí màng phổi, Consolidation – đông đặc, "
          "Edema – phù phổi, Emphysema – khí phế thũng, Fibrosis – xơ hoá, Pleural thickening – dày màng phổi, "
          "Hernia – thoát vị). Thay vì fine-tune cả một mạng, tụi mình **giữ nguyên (đóng băng) một foundation "
          "model có sẵn là RAD-DINO**, chạy nó **một lần** cho mỗi ảnh để lưu lại các patch token, rồi chỉ train "
          "một **head label-query attention (LQA)** nhỏ, 0,76 triệu tham số. Trong head này, mỗi bệnh có một "
          "query riêng tự đi tìm bằng chứng ở đúng vùng ảnh liên quan."),
    ("box", "Kết quả chính", [
        "**NIH ChestX-ray14, tập test chính thức (25.596 ảnh):** mAUROC 0,827 ± 0,001, so với 0,808 khi "
        "fine-tune DenseNet-121 (+0,018, CI 95% 0,015–0,021, p < 0,001); hơn ở cả 14 bệnh.",
        "**VinDr-CXR, Việt Nam (15.000 ảnh, không train lại):** 0,906 ± 0,003 so với 0,873 (+0,031, p < 0,001) — "
        "ra dữ liệu ngoài thì khoảng cách còn lớn hơn.",
        "**Ghép hai encoder đóng băng (RAD-DINO + CheXFound):** 0,834 trên NIH và 0,915 trên VinDr-CXR.",
        "**Giải thích được:** mỗi bệnh có một bản đồ attention; nhờ đó phát hiện model dùng “mẹo” ống dẫn lưu "
        "để đoán tràn khí màng phổi."]),
    ("h2", "A2. Bài toán và động lực"),
    ("bullets", [
        "**Cách làm phổ biến** (CheXNet và các nghiên cứu sau): fine-tune toàn bộ một CNN pretrained trên "
        "ImageNet. Mỗi lần đổi tiền xử lý, head hay loss là phải train lại cả mạng.",
        "**Một vector chung:** CNN kết thúc bằng global average pooling, nên cả bức ảnh bị gom thành một vector. "
        "Bệnh nhỏ (nốt phổi, tràn khí ít, góc sườn hoành tù) dễ bị “pha loãng”.",
        "**Foundation model** như RAD-DINO, CheXFound được pretrain trên rất nhiều ảnh X-quang không cần nhãn. "
        "Có thể dùng đóng băng, nhưng đa số chỉ đọc CLS token (vector tổng quát).",
        "**Bản đầu tiên của tụi mình** (RAD-DINO đóng băng + MLP trên CLS) chỉ được 0,802 — *thấp hơn* fine-tune "
        "(0,808, p = 0,002). Cắt phổi cũng không cứu được. Từ đó nảy ra ý đọc patch token theo từng bệnh."]),
    ("h2", "A3. Dữ liệu"),
    ("table", ["Tập", "Số ảnh", "Nhãn", "Dùng để"],
     [["NIH train", "78.235", "14, trích từ báo cáo (NLP)", "train head / fine-tune"],
      ["NIH validation", "8.289", "14, trích từ báo cáo", "early stopping, chọn trọng số ensemble"],
      ["NIH test (test_list.txt chính thức)", "25.596", "14, trích từ báo cáo", "đánh giá cuối, dùng 1 lần"],
      ["VinDr-CXR (2 bệnh viện Hà Nội)", "15.000", "9, dương tính nếu ≥ 2/3 bác sĩ", "chỉ để test ngoài"]],
     [2.0, 0.8, 1.9, 1.75]),
    ("bullets", [
        "NIH: 112.120 ảnh của 30.805 bệnh nhân. Train và validation chia **theo bệnh nhân** (10% bệnh nhân cho "
        "validation, seed 0), không bệnh nhân nào nằm ở hai tập.",
        "VinDr-CXR có 9 bệnh trùng với NIH. Với Nodule/Mass, điểm = max(Nodule, Mass). Pneumonia, Edema, "
        "Emphysema, Hernia không có bên VinDr.",
        "Nhãn NIH có nhiễu (trích từ chữ trong báo cáo); nhãn VinDr sạch hơn (bác sĩ đọc), nên AUROC trên VinDr "
        "cao hơn — chỉ so các model trong cùng một dataset, không so giá trị tuyệt đối giữa hai dataset."]),
    ("h2", "A4. Phương pháp"),
    ("fig", "diagrams/fig1_overview_v2.png", 6.4, "Pipeline hai giai đoạn: Stage I đóng băng, chạy một lần; Stage II "
            "là phần duy nhất được train."),
    ("numbered", [
        "**Stage I — token cache (đóng băng, chạy 1 lần mỗi dataset).** Ảnh → resize 518×518 → RAD-DINO "
        "(ViT-B/14) → CLS token (768 chiều) + 37×37 patch token → lấy trung bình xuống 8×8 = 64 patch token → lưu "
        "thành ma trận 65×768 (half precision) cho mỗi ảnh.",
        "**Stage II — head LQA (được train).** LayerNorm → chiếu patch 768→256 + position embedding (key = value) "
        "→ 14 query học được làm cross-attention (8 head) → Add & Norm → FFN (256→512→256) → mỗi bệnh một "
        "classifier riêng + đường tắt tuyến tính từ CLS → sigmoid → 14 xác suất.",
        "**Loss và huấn luyện.** Binary cross-entropy trên 14 bệnh; AdamW (lr 5×10⁻⁴, weight decay 0,05), "
        "cosine schedule, tối đa 30 epoch, batch 256, early stopping theo mAUROC validation (patience 5), dropout "
        "0,1, seed 0, 1, 2.",
        "**Cắt phổi (tuỳ chọn).** PSPNet của TorchXRayVision tách vùng phổi; khung được nới 8% và làm vuông. Đã "
        "thử crop / full / full+crop và bỏ crop vì không thay đổi gì với RAD-DINO.",
        "**Baseline.** MLP trên CLS; MLP trên CLS + trung bình patch; các encoder đóng băng khác (ImageNet "
        "DenseNet, CheXpert DenseNet, BiomedCLIP); fine-tune DenseNet-121 toàn bộ (6,97 triệu tham số); các head "
        "giống hệt trên CheXFound (ViT-L/16)."]),
    ("fig", "diagrams/fig2_head_v2.png", 6.4, "Head label-query attention."),
    ("h2", "A5. Thí nghiệm — năm câu hỏi nghiên cứu"),
    ("table", ["Câu hỏi", "Thí nghiệm", "Trả lời"],
     [["RQ1 Độ chính xác", "LQA so với fine-tune và số đã công bố trên NIH", "0,827 vs 0,808; cao hơn mọi CNN đã "
       "công bố trên split chính thức, thấp hơn EVA-X-B (0,835)"],
      ["RQ2 Tổng quát hoá", "Mang model train trên NIH sang VinDr-CXR, không train lại", "0,906 vs 0,873 (+0,031)"],
      ["RQ3 Ổn định", "3 seed; mức đồng thuận giữa các model", "std giữa seed 0,001; các model sai khác nhau → "
       "ensemble +0,007"],
      ["RQ4 Ablation", "Thiết kế head, cắt phổi, encoder", "CLS 0,801 → +mean 0,815 → LQA 0,827; crop không tác "
       "dụng; CheXFound cũng chạy tốt (0,818)"],
      ["RQ5 Giải thích", "Bản đồ attention của 14 query", "nhìn đúng vùng hợp lý; phát hiện mẹo ống dẫn lưu"]],
     [1.3, 2.4, 2.75]),
    ("fig", "fig_results_v2.png", 6.4, "Kết quả chính: (a) NIH, (b) NIH so với VinDr-CXR, (c) ablation head."),
    ("h2", "A6. Bảng kết quả chính (NIH test)"),
    ("table", ["Phương pháp", "Encoder", "mAUROC"],
     [["CheXpert DenseNet + MLP (full+crop)", "đóng băng", "0,711"],
      ["ImageNet DenseNet + MLP (crop)", "đóng băng", "0,747"],
      ["BiomedCLIP + MLP (full+crop)", "đóng băng", "0,756"],
      ["RAD-DINO + MLP, CLS (bản đầu)", "đóng băng", "0,801–0,802"],
      ["DenseNet-121 fine-tune (baseline)", "train", "0,808"],
      ["RAD-DINO + MLP, CLS + mean patch", "đóng băng", "0,815"],
      ["CheXFound + head LQA", "đóng băng", "0,818 ± 0,001"],
      ["RAD-DINO + head LQA", "đóng băng", "0,827 ± 0,001"],
      ["Ensemble RAD-DINO LQA + fine-tune", "—", "0,834"],
      ["Ensemble RAD-DINO LQA + CheXFound LQA", "đóng băng", "0,834"]],
     [3.6, 1.2, 1.65], (7,)),
    ("h2", "A7. Đóng góp"),
    ("bullets", [
        "**Token cache dùng lại được:** encoder đóng băng chạy một lần; mọi thí nghiệm sau (seed mới, head mới, bộ "
        "nhãn mới) chỉ đọc cache.",
        "**Head label-query attention:** mỗi bệnh một query học được, đọc các patch token, có thêm đường tắt từ "
        "CLS; 0,76 triệu tham số, mỗi bệnh một bản đồ attention.",
        "**Đánh giá chặt chẽ:** split chính thức, validation chia theo bệnh nhân, 3 seed, CI bootstrap, paired "
        "bootstrap test, test ngoài trên VinDr-CXR, và thử thêm encoder thứ hai (CheXFound)."]),
    ("h2", "A8. Quá trình làm"),
    ("table", ["Phiên bản", "Đã làm", "Kết quả"],
     [["v1", "Cắt phổi bằng PSPNet; 4 encoder đóng băng × 3 kiểu ảnh (full, crop, full+crop); head linear/MLP "
       "trên CLS; fine-tune DenseNet-121; test ngoài VinDr-CXR", "tốt nhất (đóng băng) 0,802 < fine-tune 0,808; "
       "crop chỉ giúp ImageNet"],
      ["v2", "Cache patch token của RAD-DINO; head LQA; 3 seed; token CheXFound; ensemble; bản đồ attention; "
       "paired test trên NIH và VinDr", "0,827 NIH, 0,906 VinDr — đóng băng giờ thắng fine-tune"],
      ["Sản phẩm", "Paper (YZU, arXiv, Overleaf), poster A0, slide, repo GitHub, app demo", "—"]],
     [1.0, 3.6, 1.85]),
    ("h2", "A9. Hạn chế và hướng phát triển"),
    ("bullets", [
        "Nhãn NIH có nhiễu; VinDr chỉ có 9/14 bệnh, Atelectasis và Pneumothorax có dưới 70 ca dương tính.",
        "RAD-DINO và CheXFound đã thấy ảnh NIH (không có nhãn) lúc pretrain — có thể có lợi thế “quen dữ liệu”; "
        "không encoder nào dùng nhãn NIH.",
        "Bản đồ attention thô (8×8), mang tính định tính, không phải phân vùng tổn thương.",
        "Fine-tune chỉ chạy 1 seed; tham số head LQA chưa tinh chỉnh; CheXFound chỉ dùng layer cuối.",
        "Hướng tới: token nhiều layer, lưới mịn hơn, DeLong test, hiệu chỉnh xác suất trên dữ liệu ngoài, đối chiếu "
        "bản đồ attention với bounding box của VinDr."]),
    ("pagebreak",),

    # =============================================================================================
    ("h1", "Phần B — Kiến thức để bảo vệ"),
    ("h2", "B1. Khái niệm cốt lõi"),
    ("h3", "Bài toán và dữ liệu"),
    ("bullets", [
        "**Phân loại đa nhãn (multi-label):** một ảnh có thể có nhiều bệnh cùng lúc (hoặc không có bệnh nào). Mỗi "
        "bệnh là một bài toán có/không riêng → mỗi bệnh một sigmoid, không dùng softmax giữa các bệnh.",
        "**Chia theo bệnh nhân (patient-wise split):** ảnh của một bệnh nhân chỉ nằm ở một tập; nếu không, model "
        "có thể “nhận ra bệnh nhân” thay vì nhận ra bệnh (rò rỉ dữ liệu – data leakage).",
        "**Nhiễu nhãn (label noise):** nhãn NIH được trích tự động từ báo cáo bằng NLP nên có cái sai hoặc thiếu.",
        "**Kiểm định ngoài / domain shift:** test trên dữ liệu bệnh viện khác, máy chụp khác, dân số khác "
        "(VinDr-CXR) để xem model có tổng quát hoá không."]),
    ("h3", "Mô hình"),
    ("bullets", [
        "**CNN / DenseNet-121:** mạng tích chập với kết nối dày đặc, kết thúc bằng global average pooling. Đây là "
        "baseline fine-tune của tụi mình (6,97 triệu tham số, ảnh 224×224).",
        "**Fine-tune và đóng băng (frozen):** fine-tune cập nhật mọi trọng số cho bài toán; đóng băng giữ encoder cố "
        "định, chỉ train head. **Linear probing** = encoder đóng băng + classifier tuyến tính trên vector tổng quát.",
        "**Vision Transformer (ViT):** chia ảnh thành các ô (14×14 pixel với RAD-DINO), biến mỗi ô thành một "
        "**token** (vector), rồi xử lý tất cả bằng self-attention. **CLS token** đặc biệt tóm tắt cả ảnh.",
        "**Học tự giám sát / DINO / DINOv2:** học đặc trưng không cần nhãn bằng *self-distillation*: mạng học sinh "
        "phải cho ra kết quả giống mạng giáo viên trên các phần cắt / góc nhìn khác nhau của cùng một ảnh. Hệ quả: "
        "CLS token gần như không đổi khi cắt ảnh — giải thích vì sao cắt phổi không giúp RAD-DINO (cosine 0,994).",
        "**Foundation model:** model lớn pretrain trên dữ liệu rộng, dùng lại cho nhiều bài toán. **RAD-DINO** "
        "(Microsoft): DINOv2 ViT-B/14 train trên ảnh X-quang ngực từ 5 dataset công khai. **CheXFound:** ViT-L/16, "
        "512 px, lớn hơn. **BiomedCLIP:** model ảnh–chữ train trên hình trong bài báo PubMed."]),
    ("h3", "Attention và head"),
    ("bullets", [
        "**Query, Key, Value:** query hỏi *mình đang tìm gì*, key cho biết *mỗi vị trí chứa gì*, value là *thứ "
        "được lấy ra*. Trọng số attention = độ giống (query, key), chuẩn hoá bằng softmax.",
        "**Self-attention và cross-attention:** self-attention trộn các token trong cùng một chuỗi; "
        "**cross-attention** cho một tập (14 label query) đọc một tập khác (64 patch token).",
        "**Label query:** ý tưởng từ DETR / Query2Label / ML-Decoder — một tập vector học được cố định, mỗi vector "
        "chuyên về một đầu ra (ở đây là một bệnh).",
        "**Multi-head attention:** 8 head, mỗi head rộng 32, nhìn các ô theo những cách khác nhau; kết quả được "
        "nối lại.",
        "**LayerNorm, residual, FFN, GELU, dropout:** các thành phần chuẩn của transformer — chuẩn hoá, kết nối tắt "
        "giúp train ổn định, MLP nhỏ cho từng token, hàm kích hoạt mượt, và tắt ngẫu nhiên một phần để chống "
        "overfit.",
        "**Đường tắt CLS (CLS skip):** một lớp tuyến tính đi thẳng từ CLS token ra 14 logit, cho một ước lượng "
        "toàn cục để các query tinh chỉnh thêm."]),
    ("h3", "Huấn luyện và đánh giá"),
    ("bullets", [
        "**Binary cross-entropy (BCE):** loss chuẩn cho các đầu ra có/không độc lập.",
        "**AdamW:** Adam với weight decay tách riêng. **Cosine schedule:** learning rate giảm theo đường cosine. "
        "**Early stopping:** giữ epoch có mAUROC validation tốt nhất; dừng sau 5 epoch không cải thiện.",
        "**Seed:** khởi tạo ngẫu nhiên và thứ tự dữ liệu; tụi mình train 3 seed, báo cáo trung bình ± độ lệch chuẩn.",
        "**Đường ROC / AUROC:** vẽ tỉ lệ dương tính thật theo tỉ lệ dương tính giả ở mọi ngưỡng; diện tích dưới "
        "đường = xác suất một ca bệnh ngẫu nhiên được chấm cao hơn một ca không bệnh ngẫu nhiên. Không cần chọn "
        "ngưỡng, hợp với dữ liệu mất cân bằng. **mAUROC:** trung bình không trọng số qua các bệnh.",
        "**CI bootstrap:** lấy mẫu lại ảnh test có hoàn lại 1.000 lần, tính lại chỉ số, lấy phân vị 2,5–97,5. "
        "**Paired bootstrap:** chấm cả hai model trên cùng mẫu → hiệu → p-value.",
        "**Ensemble:** trung bình có trọng số xác suất của hai model; trọng số chọn trên validation.",
        "**Học mẹo (shortcut learning):** model dựa vào dấu hiệu không liên quan (ví dụ ống dẫn lưu đặt để điều trị "
        "tràn khí) thay vì chính tổn thương.",
        "**Tương quan Spearman:** tương quan giữa thứ hạng; dùng để đo hai model xếp hạng ảnh test giống nhau đến "
        "đâu."]),

    ("h2", "B2. Giải thích từng công thức"),
    ("p", "**(1) Token cache** — một ảnh thành 65 vector: CLS token và 64 patch token đã gộp."),
    ("eq", r"\mathbf{T} = \left[\mathbf{c};\, \bar{\mathbf{P}}_{1,1};\, \dots;\, \bar{\mathbf{P}}_{8,8}\right] "
           r"\in \mathbb{R}^{65 \times 768}"),
    ("p", "37×37 patch token được lấy trung bình về lưới 8×8; mỗi token gộp đại diện 1/64 bức ảnh. Lưới này vẫn "
          "tách tim, rốn phổi, đỉnh phổi và góc sườn hoành ra các token khác nhau."),
    ("p", "**(2) Key và value** — LayerNorm, chiếu 768→256, cộng position embedding học được."),
    ("eq", r"\mathbf{K} = \mathbf{V} = \tilde{\mathbf{P}}\mathbf{W}_p + \mathbf{b}_p + \mathbf{E}_h"),
    ("p", "**(3) Trọng số attention** — mỗi bệnh nhìn vào từng vùng trong 64 vùng mạnh đến đâu."),
    ("eq", r"\mathbf{A}_h = \mathrm{softmax}\left(\frac{\mathbf{Q}\mathbf{W}_h^{Q}\left(\mathbf{K}\mathbf{W}_h^{K}"
           r"\right)^{\top}}{\sqrt{d_k}}\right)"),
    ("bullets", [
        "Q (14×256) là tham số học được — mỗi bệnh một query, không tính từ ảnh.",
        "Chia cho √dₖ (dₖ = 32) để tích vô hướng không phình to theo số chiều; nếu không softmax bị bão hoà và "
        "gradient gần như bằng 0.",
        "Mỗi hàng của A (14×64) cộng lại bằng 1. Trung bình qua 8 head rồi reshape về 8×8 là ra bản đồ attention."]),
    ("p", "**(4) Gom bằng chứng** — trung bình có trọng số của value, nối các head rồi trộn."),
    ("eq", r"\mathbf{O} = \left[\mathbf{A}_1\mathbf{V}\mathbf{W}_1^{V};\, \dots;\, \mathbf{A}_H\mathbf{V}"
           r"\mathbf{W}_H^{V}\right]\mathbf{W}^{O}"),
    ("p", "Nếu mọi trọng số đều bằng 1/64 thì đây chính là mean pooling — nên head LQA là **dạng tổng quát** của "
          "baseline “CLS + mean patch”. Ablation cho thấy mean pooling được +0,014 và attention theo từng bệnh "
          "thêm +0,011."),
    ("p", "**(5) Add & Norm và feed-forward** — kết nối tắt, chuẩn hoá, MLP nhỏ cho từng bệnh."),
    ("eq", r"\mathbf{H} = \mathrm{LN}(\mathbf{Q} + \mathbf{O}), \quad \mathbf{H}' = \mathbf{H} + "
           r"\mathrm{FFN}(\mathbf{H})"),
    ("p", "**(6) Điểm của bệnh c** — classifier riêng của bệnh cộng với ước lượng toàn cục từ CLS; sigmoid ra xác "
          "suất."),
    ("eq", r"s_c = \mathbf{w}_c^{\top}\mathbf{h}'_c + b_c + \left(\mathbf{W}_s\tilde{\mathbf{c}} + "
           r"\mathbf{b}_s\right)_c, \quad p_c = \sigma(s_c)"),
    ("p", "**(7) Binary cross-entropy** — 14 bài toán có/không độc lập, lấy trung bình trên ảnh và bệnh."),
    ("eq", r"\mathcal{L} = -\frac{1}{NC}\sum_{i,c}\left[y_{ic}\log p_{ic} + (1-y_{ic})\log(1-p_{ic})\right]"),
    ("p", "Không dùng class weighting: AUROC chỉ phụ thuộc thứ hạng điểm số. Chọn model theo mAUROC validation, "
          "không theo loss."),
    ("p", "**(8) AUROC** — tỉ lệ cặp (có bệnh, không bệnh) được xếp đúng thứ tự; 0,5 = đoán bừa, 1 = hoàn hảo."),
    ("eq", r"\mathrm{AUROC}_c = \frac{1}{n_c^{+} n_c^{-}}\sum_{i,j}\mathrm{I}\left[p_{ic} > p_{jc}\right]"),
    ("p", "**(9) p-value paired bootstrap** — trên 1.000 mẫu lấy lại chung, tính Δ = m_A − m_B; kiểm định hai phía."),
    ("eq", r"p = 2\min\left(\hat{P}\left[\Delta^{(b)} \leq 0\right],\, \hat{P}\left[\Delta^{(b)} \geq 0\right]"
           r"\right)"),
    ("p", "*Paired* (ghép cặp) quan trọng vì: hai model được chấm trên cùng ảnh, nên phần nhiễu chung triệt tiêu "
          "nhau, so sánh chính xác hơn so với đặt hai khoảng CI riêng cạnh nhau."),

    ("h2", "B3. Các con số cần nhớ"),
    ("table", ["Mục", "Giá trị"],
     [["NIH: số ảnh / bệnh nhân / bệnh", "112.120 / 30.805 / 14"],
      ["Chia tập (train / val / test)", "78.235 / 8.289 / 25.596 (chính thức)"],
      ["VinDr-CXR", "15.000 ảnh, 9 bệnh trùng, ≥ 2/3 bác sĩ"],
      ["RAD-DINO", "ViT-B/14, 518 px, D = 768, 37×37 ô → 8×8"],
      ["Head LQA", "759.324 tham số (14 query = 3.584); d = 256, 8 head, FFN 512, dropout 0,1"],
      ["Kết quả NIH", "0,827 ± 0,001 (các seed: 0,826 / 0,828 / 0,828) vs fine-tune 0,808"],
      ["Chênh lệch với fine-tune", "+0,018 (CI 95% 0,015–0,021), p < 0,001, hơn 14/14 bệnh"],
      ["Kết quả VinDr", "0,906 ± 0,003 vs 0,873 (+0,031, CI 0,024–0,039)"],
      ["NIH-9 (cùng 9 bệnh)", "0,813 vs 0,794"],
      ["Ablation", "CLS 0,801 → CLS + mean 0,815 → LQA 0,827"],
      ["Cắt phổi với RAD-DINO", "−0,000 (p = 0,44); cosine full vs crop 0,994"],
      ["CheXFound", "MLP CLS 0,790, + mean 0,803, LQA 0,818 ± 0,001; VinDr 0,890"],
      ["Ensemble", "0,834 trên NIH; 0,914–0,915 trên VinDr"],
      ["Bệnh tăng nhiều nhất (NIH)", "Emphysema 0,941 vs 0,898; Pneumothorax 0,889 vs 0,849"],
      ["Đã công bố (split chính thức)", "Wang 0,745 · Guendel 0,807 · SDFN 0,815 · DualCheXNet 0,823 · EVA-X-B 0,835"]],
     [2.4, 4.05]),

    ("h2", "B4. Câu hỏi thường gặp và cách trả lời"),
    ("qa", [
        ("Encoder là model của người khác — vậy em đóng góp gì?",
         "Dùng encoder pretrained là chuyện bình thường (ai cũng dùng trọng số ImageNet). Đóng góp của tụi em là "
         "cách đọc đặc trưng (head label-query), pipeline hai giai đoạn có cache, và cách đánh giá chặt chẽ. Cùng "
         "một encoder đóng băng: head trên CLS được 0,801 (thua fine-tune); head của tụi em được 0,827 (thắng)."),
        ("Sao không fine-tune luôn RAD-DINO mà giữ đóng băng?",
         ["Mọi thí nghiệm dùng chung một bộ đặc trưng, nên so sánh các head rất sạch.",
          "Chỉ 0,76 triệu tham số học trên NIH nên ít bị “học thuộc” nhãn nhiễu của NIH — ra VinDr khoảng cách còn "
          "lớn hơn (+0,031 so với +0,018).",
          "Fine-tune RAD-DINO là bước tiếp theo hợp lý, nằm ngoài phạm vi lần này."]),
        ("Vì sao mỗi bệnh một query?",
         "Mỗi bệnh nằm ở vùng khác nhau: tim to nhìn bóng tim, tràn dịch nhìn góc sườn hoành, tràn khí nhìn rìa "
         "phổi. Một vector chung không thể ưu tiên đúng vùng cho cả 14 bệnh cùng lúc. Bản đồ attention cho thấy các "
         "query đúng là nhìn những chỗ khác nhau."),
        ("Đường tắt CLS để làm gì?",
         "Thêm một ước lượng toàn cục từ CLS token, giúp các bệnh phụ thuộc cả lồng ngực và giúp train ổn định; các "
         "query bổ sung bằng chứng cục bộ."),
        ("Sao lại gộp về 8×8?",
         "Vẫn tách các vùng giải phẫu chính ra token riêng mà cache vẫn gọn. Lưới mịn hơn là hướng phát triển."),
        ("Sao dùng sigmoid và BCE, không dùng softmax?",
         "Bài toán đa nhãn: một ảnh có thể có nhiều bệnh. Softmax bắt các bệnh phải “cạnh tranh” nhau."),
        ("Dữ liệu mất cân bằng sao không dùng class weight hay focal loss?",
         "AUROC chỉ phụ thuộc thứ hạng điểm số nên cân lại trọng số không đổi bản chất thứ được đo; chọn model theo "
         "mAUROC validation. Focal loss có thể thử thêm sau."),
        ("Sao dùng AUROC mà không dùng accuracy?",
         "Mất cân bằng nặng (Hernia chỉ có 227 ca trong 112 nghìn ảnh): model luôn nói “không bệnh” cũng có "
         "accuracy cao. AUROC không cần ngưỡng và là chỉ số chuẩn của benchmark này."),
        ("+0,018 có ý nghĩa thống kê không?",
         "Có: paired bootstrap p < 0,001, CI 95% (0,015–0,021) không chứa 0, độ lệch giữa các seed chỉ 0,001, và "
         "head hơn ở cả 14 bệnh."),
        ("Có rò rỉ dữ liệu không?",
         "Không encoder nào dùng nhãn NIH; tập test chỉ dùng một lần; mọi lựa chọn làm trên validation; chia theo "
         "bệnh nhân. RAD-DINO và CheXFound có thấy ảnh NIH (không nhãn) khi pretrain — đã ghi ở phần hạn chế; kết "
         "quả trên VinDr cho thấy khoảng cách không chỉ do quen dữ liệu NIH."),
        ("Sao AUROC trên VinDr lại cao hơn NIH?",
         "Nhãn VinDr do bác sĩ đọc (≥ 2/3 đồng ý) nên sạch hơn nhãn NIH trích từ báo cáo. Chỉ so các model trong "
         "cùng dataset, không so giá trị tuyệt đối giữa hai dataset."),
        ("Sao có crop và full? Sao lại bỏ crop?",
         "Tụi em thử cả full, crop và full+crop. Với RAD-DINO chênh lệch bằng 0 (p = 0,44; full+crop +0,001, "
         "p = 0,50) vì embedding của ảnh gốc và ảnh cắt gần như giống hệt (cosine 0,994). Crop chỉ giúp đặc trưng "
         "ImageNet. Nên pipeline cuối chỉ dùng ảnh gốc."),
        ("CheXFound lớn hơn sao lại kém RAD-DINO?",
         "Chỉ đúng trong pipeline của tụi em: chỉ dùng layer cuối của CheXFound (head gốc của họ dùng 4 layer), và "
         "gộp 32×32 → 8×8 làm mất nhiều thông tin hơn. Nó vẫn thắng fine-tune (+0,010), chứng tỏ head không phụ "
         "thuộc một encoder cụ thể."),
        ("Bản đồ attention có phải là khoanh vùng bệnh không?",
         "Không. Nó thô (8×8), lấy trung bình qua các head và mang tính định tính: cho biết head lấy đặc trưng từ "
         "đâu, không phải đường viền tổn thương. Nó hữu ích để phát hiện mẹo như ống dẫn lưu."),
        ("Đây có phải state of the art không?",
         "Tụi em không claim. EVA-X-B fine-tune được 0,835. Ý chính là đạt mức của các foundation model đã "
         "fine-tune toàn bộ mà không cần fine-tune encoder."),
        ("Sao ensemble lại tăng điểm?",
         "Các model xếp hạng ảnh khác nhau (Spearman giữa LQA và fine-tune chỉ 0,71), nên lỗi của chúng phần nào "
         "độc lập, cộng trung bình thì triệt tiêu bớt (+0,007)."),
        ("Chọn hyper-parameter thế nào?",
         "Tham số của head LQA được cố định trước lần chạy đầu và không tinh chỉnh thêm; early stopping và trọng số "
         "ensemble chỉ dùng tập validation."),
        ("Bước tiếp theo là gì?",
         "Token nhiều layer, lưới mịn hơn, fine-tune encoder, DeLong test, hiệu chỉnh xác suất trên VinDr, và đối "
         "chiếu bản đồ attention với bounding box của VinDr."),
    ]),

    ("h2", "B5. Mọi thứ nằm ở đâu trong code"),
    ("table", ["Cái gì", "Ở đâu"],
     [["Đọc dữ liệu, chia theo bệnh nhân", "src/cxr_api.py: load_nih, load_vindr, nih_to_vindr_scores"],
      ["Cắt phổi", "src/cxr_api.py: LungCropper (PSPNet, nới 8%, fallback 15%)"],
      ["Các encoder", "src/cxr_api.py: RadDino, CheXFound, BiomedCLIP, XRVDenseNet, TorchvisionDenseNet"],
      ["Token cache", "src/cxr_api.py: extract_tokens, load_token_cache"],
      ["Head LQA + huấn luyện", "src/cxr_api.py: AttnHead, train_attn_head"],
      ["Head MLP / linear", "src/cxr_api.py: Head, train_head"],
      ["Baseline fine-tune", "src/cxr_api.py: finetune_densenet"],
      ["Chỉ số, kiểm định", "src/cxr_api.py: evaluate, paired_bootstrap, rowwise_cosine"],
      ["Notebook (sinh từ build_notebooks.py)", "01 cắt phổi · 02a–d embedding · 03 head · 04a/b fine-tune · "
       "07 VinDr · 10 token RAD-DINO · 11 head LQA · 12 seed + VinDr · 13 token CheXFound · 14 so sánh"],
      ["Paper, poster, hình", "report/build_paper_yzu.py, build_paper_arxiv.py, build_poster_yzu.py, "
       "make_figures_arxiv.py"]],
     [2.2, 4.25]),

    ("h2", "B6. Đoạn trình bày ngắn để luyện"),
    ("box", "Pitch 30 giây (nói bằng tiếng Anh khi bảo vệ)", "Fine-tuning a whole CNN reduces each X-ray to one "
            "vector and must be repeated for every experiment. We freeze a chest-X-ray foundation model, cache its "
            "patch tokens once, and train a small head in which each of the 14 findings has its own query that "
            "looks for evidence in the image. It beats fine-tuning on NIH (0.827 vs 0.808) and even more on "
            "Vietnamese hospital data (0.906 vs 0.873), and shows where each finding was detected."),
    ("box", "Cách đi qua Hình 2 (sơ đồ head)", [
        "Bắt đầu bên trái: 64 patch token đã cache → chiếu thành key/value (công thức 2).",
        "Ở giữa: 14 label query nhìn vào chúng (công thức 3–4) — chỉ vào ma trận attention 14×64.",
        "Bên phải: Add & Norm, FFN (công thức 5), classifier riêng mỗi bệnh + đường tắt CLS, sigmoid (công thức 6).",
        "Phía dưới: bản đồ attention thật — mỗi bệnh nhìn một vùng khác nhau."]),
]
