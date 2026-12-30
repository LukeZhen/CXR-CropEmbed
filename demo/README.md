# Demo: Crop-then-Embed

Đưa một ảnh X-quang ngực vào, app chạy **model cuối cùng của bài báo** (RAD-DINO đóng băng + head label-query
attention) và trả về:
1. **Xác suất 14 bệnh** (3 bệnh khả năng cao nhất tô cam).
2. **Bản đồ attention của bệnh được chọn** — query của bệnh đó “nhìn” vào vùng nào trên ảnh (lưới 8×8, không
   phải khoanh vùng tổn thương). Chọn bệnh ở ô *Attention map for finding*.
3. **Lưới 14 bản đồ** — mỗi bệnh một bản đồ; khung cam = bệnh có trong nhãn thật của ảnh.
4. Nhãn thật (với ảnh mẫu), thời gian xử lý, số tham số và AUROC test của model.

Chạy hoàn toàn offline trên laptop (vài trăm ms/ảnh trên GPU; CPU vẫn chạy được, chậm hơn).

## File cần có

| File | Là gì |
|---|---|
| `demo/lqa_head.pt` | head LQA đã train (notebook 11, seed 0, NIH test mAUROC 0.826), 759,324 tham số |
| `demo/demo_samples/` | 10 ảnh NIH test + `samples.csv` (nhãn NIH) |
| `demo/demo_head.pt` | *(tuỳ chọn)* model bản đầu: crop phổi + CLS + MLP |

Lần chạy đầu cần Internet để tải trọng số RAD-DINO (`microsoft/rad-dino`) từ Hugging Face; sau đó chạy offline.

## Chạy

Từ thư mục gốc của repo, trong môi trường Python đã cài `requirements.txt`:

```bash
python demo/app.py
```

Mở trình duyệt tại http://127.0.0.1:7860 → chọn ảnh mẫu hoặc kéo thả ảnh → **Analyse** → đổi bệnh ở ô
*Attention map for finding* để xem query của bệnh khác nhìn vào đâu.

Các tuỳ chọn khác:

```bash
python demo/app.py --head demo/demo_head.pt   # model bản đầu (crop + CLS + MLP)
python demo/app.py --dev                      # chỉ thử giao diện, head chưa train
```

## Thêm bộ ảnh VinDr-CXR (ảnh Việt Nam, model chưa từng thấy)

1. **Kaggle**: import `notebooks/09_export_vindr_samples.ipynb`, thêm input **bản PNG VinDr** + dataset
   **`train.csv`**. Không cần GPU. **Save & Run All**.
2. Tải thư mục `vindr_samples/` (50 ảnh + `samples.csv`) về `CXR-CropEmbed/demo/`.
3. Mở lại app: sẽ có thêm bộ ảnh **"VinDr-CXR, Vietnam — never seen in training"**, kèm nhãn của bác sĩ.

VinDr chỉ được dùng cho nghiên cứu: chiếu trong demo được, không đăng ảnh công khai.

## Khi demo / quay video

- Mở app **trước** (nạp model mất ~10–20 s).
- Ảnh mẫu được chọn **ngẫu nhiên** từ NIH test, không chọn ảnh model đoán đúng — nói rõ nếu có ảnh đoán sai.
- Bản đồ attention cho biết head lấy đặc trưng từ đâu; nó thô (8×8) và không phải phân vùng tổn thương.
- App không dùng cho chẩn đoán lâm sàng (đã ghi trên giao diện).
