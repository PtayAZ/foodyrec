# FoodyRec

Multimodal restaurant and cafe recommender: a Playwright crawler with SQLite storage, versioned datasets, text and image features, six recommenders behind one command line, and a Streamlit demo.

Repo này chỉ chứa mã nguồn. Không kèm dữ liệu thu thập, ảnh, checkpoint hay kết quả chạy; các thư mục `data/`, `artifacts/` và `reports/` được tạo khi chạy và nằm ngoài Git.

## Thành phần

| Thư mục | Vai trò |
|---|---|
| `foodyrec/collection` | Crawler đăng nhập thủ công, chạy tiếp được khi bị dừng |
| `foodyrec/data` | Làm sạch, chia tập, tạo version dataset theo mã băm, đặc trưng văn bản (E5) và ảnh (CLIP) |
| `foodyrec/models`, `foodyrec/graph` | Popularity, đồ thị 3 bước, cosine nội dung, BPR-MF, BM3, TMLP |
| `foodyrec/evaluation`, `foodyrec/analysis` | Recall/nDCG, kiểm định cặp, khóa cấu hình, đánh giá test một lần |
| `foodyrec/serving`, `app`, `web-demo` | Gợi ý qua dòng lệnh, demo Streamlit, bản web tĩnh |
| `config`, `configs` | Danh sách quận, phiên bản encoder, kế hoạch huấn luyện và so sánh |
| `tests` | Kiểm thử; mọi fixture đều là dữ liệu giả lập |

## Cài đặt (Windows, Python 3.12)

```powershell
.\commands\setup_models.cmd                  # môi trường .venv-models cho huấn luyện và kiểm thử
python commands\fetch_third_party.py         # tải mã BM3 và TMLP từ repo của tác giả, kiểm SHA-256
```

Crawler dùng môi trường riêng:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements\collection.txt
```

Demo cần thêm `requirements\demo.txt` trong `.venv-models`.

## Lệnh chính

```powershell
.\run.cmd --help
.\commands\run_crawl.cmd --district-id 12 --no-images --no-gallery
.\run.cmd status --district-id 12
.\run.cmd prepare --district-id 12
.\run.cmd features --help
.\run.cmd train --model tmlp --district-id 12 --images-per-item 5 --seed 42 --epochs 300 --disable-early-stopping
.\run.cmd compare --spec configs\comparisons\validation_i5_3seeds.json
.\run.cmd recommend --user 5 --model popularity --k 10
.\run.cmd demo
```

## Thêm quận

Thêm một mục vào `config/districts.json` với `district_id` lấy từ tham số `dtids` trên URL danh sách của Foody. Không cần sửa mã. Dùng `--district-ids 12,13` để gộp nhiều quận.

## Quy tắc dữ liệu

- Định danh người dùng chỉ lưu dưới dạng HMAC; khóa nằm trong `data/`, ngoài Git.
- Review và ảnh của cặp validation/test không được dùng làm đặc trưng.
- Nhãn test chỉ đọc được qua `final-test` với cấu hình đã khóa bằng `lock-selection`.
- Crawler dừng khi nguồn yêu cầu đăng nhập hoặc từ chối truy cập, không vượt chặn. Người dùng tự chịu trách nhiệm tuân thủ điều khoản của nguồn dữ liệu.

## Kiểm thử

```powershell
.\.venv-models\Scripts\python.exe -X utf8 -m unittest discover -s tests
```

## Mã bên thứ ba

BM3 (GPL-3.0) và TMLP (repo gốc không có file giấy phép) không được đăng lại ở đây. `third_party/*/UPSTREAM.json` ghi repo, commit và SHA-256 của từng file.
