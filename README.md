# Thông tin đề tài

- **Học phần:** Các hệ thống thông minh
- **Lớp học phần:** Nhóm 22Nh10
- **Tên đề tài:** Tái lập một phần BERT-base trên SST-2 và SQuAD v1.1 dưới giới hạn tài nguyên Colab miễn phí
- **Bài báo nền tảng:** *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* — Devlin et al. (2019)

## Thành viên nhóm

| Thành viên | GitHub ID |
| --- | --- |
| Nguyễn Đắc Nguyên Tâm | [@naeatammy](https://github.com/naeatammy) |
| Lê Tôn Thanh An | [@Thanhan0409](https://github.com/Thanhan0409) |
| Trần Anh Đức | [@Duc123-Tran](https://github.com/Duc123-Tran) |

## Tổng quan

Kho lưu trữ này tập hợp mã fine-tune BERT, các quyết định thực nghiệm, thông tin bộ dữ liệu, kế hoạch, kết quả và báo cáo của nhóm. Các thí nghiệm đã hoàn thành sử dụng checkpoint công khai `google-bert/bert-base-uncased` cho các tác vụ hạ nguồn; nhóm không huấn luyện BERT từ đầu.

## Các thí nghiệm

| Tác vụ | Trạng thái | Kết quả chính |
| --- | --- | --- |
| Phân loại cảm xúc SST-2 | Đã hoàn thành: một lượt baseline, bốn lượt thử learning rate và năm seed cuối | Accuracy trung bình trên validation qua năm seed: **92,96% ± 0,33 điểm phần trăm**; mô hình seed 100 được xuất: **93,46%** |
| Hỏi đáp trích xuất SQuAD v1.1 | Đã hoàn thành một lượt, seed 42 | Tập dev gồm 10.570 câu hỏi: **EM 80,68 / F1 88,37** |
| Trắc nghiệm SWAG | Hiện chỉ có notebook; chưa tìm thấy kết quả thực nghiệm trong các tệp hiện có | Chưa được tính là thí nghiệm đã hoàn thành |

Xem [kế hoạch thực nghiệm](docs/experiment-plan.md), [nhật ký quyết định](docs/decisions.md) và [ghi chú bộ dữ liệu](docs/datasets.md) để biết phạm vi và phương pháp. Kết quả được lưu trong `results/`; mã nguồn báo cáo tiếng Việt và bản PDF nằm trong `report/`.

## Cấu trúc kho lưu trữ

- `notebooks/` — Notebook Google Colab cho SST-2 và SQuAD; notebook SWAG được giữ lại nhưng chưa có kết quả chạy.
- `docs/` — Kế hoạch, các quyết định và ghi chú về nguồn gốc, cách xử lý bộ dữ liệu.
- `results/sst2/` — Metric tổng hợp, dự đoán trên tập test GLUE (không có nhãn) và lịch sử/tóm tắt từng lượt chạy.
- `results/squad/` — Cấu hình huấn luyện, trạng thái và log của Trainer, metric cùng dự đoán trên tập dev.
- `report/` — Mã nguồn LaTeX, hình minh họa và báo cáo PDF.

Dữ liệu gốc và checkpoint mô hình không được chép vào kho lưu trữ này. Khi chạy, các notebook sẽ tải bộ dữ liệu và checkpoint BERT công khai. Kết quả thực nghiệm được tập hợp từ các tệp hiện có của nhóm; chạy lại notebook có thể cho metric hơi khác do môi trường và phiên bản thư viện.

## Cách chạy notebook

Mở notebook bằng Google Colab, chọn môi trường chạy GPU và thực thi các ô theo thứ tự từ trên xuống. Mỗi notebook sẽ cài các thư viện cần thiết và lưu checkpoint/kết quả vào Google Drive. Hãy xem cấu hình trong notebook trước khi chạy: SST-2 mặc định chỉ chạy baseline; các giai đoạn dò learning rate và chạy năm seed được bật tùy chọn bằng cờ cấu hình. SQuAD chạy một cấu hình cố định.

Notebook SST-2 tải bộ dữ liệu `nyu-mll/glue` với cấu hình `sst2`; notebook SQuAD dùng bộ dữ liệu `squad` trên Hugging Face. Xem [ghi chú bộ dữ liệu](docs/datasets.md) để biết thêm chi tiết và các giới hạn về phiên bản.

## Biên dịch báo cáo

Biên dịch báo cáo bằng pdfLaTeX trong thư mục `report/` (chạy hai lần để cập nhật tham chiếu):

```bash
cd report
pdflatex main.tex
pdflatex main.tex
```

Trước khi nộp, hãy thay các thông tin mẫu về sinh viên, khoa/trường, học phần và email liên hệ trong `report/main.tex`.
