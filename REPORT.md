# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO). Mọi vòng dùng cùng cấu hình: 50 epoch, `imgsz=640`, `freeze=23`, seed 19.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh, 110 box: car 87, truck 9, pedestrian 14.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42` và giữ nguyên danh sách gợi ý: 20 ảnh trải đều các đoạn ghi, hai ảnh cùng đoạn cách nhau ít nhất 3 giây. Nhãn vòng 0: car 38, truck 8, pedestrian 5. Lý do: frame liên tiếp gần giống nhau nên ít thông tin mới, còn nhiều đoạn ghi cho nhiều ánh sáng, góc nhìn và mật độ xe hơn.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) không có, chỉ follow theo cảnh báo, xóa các box dưới 16 px.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.543 | 0.765 | 0.682 | 0.721 | 0.778 | 0.187 | 0.663 |
| round0 | 20 | 0.578 | 0.828 | 0.745 | 0.785 | 0.871 | 0.406 | 0.456 |
| round1 | 35 | 0.604 | 0.804 | 0.709 | 0.754 | 0.858 | 0.372 | 0.583 |
| round2 | 50 | 0.593 | 0.833 | 0.773 | 0.802 | 0.875 | 0.287 | 0.619 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 71 / 0 / 1 / 11 / 2 | `d19_243` (0,953), `d19_271` (0,948): nhiều xe nhỏ ở xa, xe che nhau |
| round2 | 15 / 15 | 49 / 0 / 0 / 6 / 2 | `d19_207` (0,868), `d19_237` (0,780): nhiều xe nhỏ ở xa, xe che nhau |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** 
so với baseline. Số liệu để so (AP50, từ baseline đến round2):
- car: 0.778 → 0.875, tăng 0.10
- truck: 0.187 → 0.287, tăng 0.10 nhưng đạt đỉnh 0.406 ở round0
- pedestrian: 0.663 → 0.619, vẫn dưới baseline, có lúc tụt xuống 0.456 ở round0
- mAP50: 0.543 → 0.593
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? 
- Tổng box train qua 3 vòng: car 152, truck 24, pedestrian 13. Lớp có nhiều dữ liệu học tốt nhất.
- Truck kém nhất và giảm sau round0. Ở round2, truck có 6 box nhận nhầm trên 9 box thật, nhiều ca nhầm với car. Giả thuyết: ranh giới car/truck mơ hồ, có thể do nhãn chưa nhất quán, và quá ít mẫu.
- Pedestrian ít mẫu train nhất, người lại nhỏ và mảnh. Vì freeze=23 chỉ train đầu phát hiện, model phải học lại lớp này từ rất ít box.
- **Lỗi theo ID ảnh** 
- Bỏ sót: d19_084. Ảnh có 2 pedestrian rất mảnh (rộng 5–6 px, cao 19–25 px) và 2 truck không được phát hiện.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? 
- Vòng 0 (người chọn): 2,6 box/ảnh
- Vòng 1 (model chọn): 5,5 box/ảnh
- Vòng 2 (model chọn): 3,7 box/ảnh

Ảnh model chọn đông vật và khó hơn. Số box bạn phải thêm giảm từ 11 xuống 6, nghĩa là nhãn gợi ý tốt dần. Nhưng cả hai vòng đều không có box nào cần chỉnh: nhận xét xem box model vẽ đã đủ sát hay bạn đã soát chưa kỹ.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? 
- Bộ test chỉ có 9 box truck, nên mỗi box đúng hay sai làm recall của truck đổi khoảng 11 điểm.
- mAP50 giảm từ 0.604 xuống 0.593 là quá nhỏ để kết luận vòng 2 tệ hơn, trong khi recall tăng 0.709 → 0.773 và F1 tăng 0.754 → 0.802.
- 30 ảnh chỉ đến từ 3 đoạn ghi, nên không đại diện cho đêm, mưa hay đường khác.
- Mỗi vòng chỉ train một seed, nên không có khoảng dao động để so sánh.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? 
Dừng ở round2 vì rubric chấm đến đó. chạy round3, thêm ảnh có truck và pedestrian để cân lớp, train nhiều seed rồi lấy trung bình, thử bỏ freeze, mở rộng bộ test. Không dùng điểm test để chọn cấu hình.
