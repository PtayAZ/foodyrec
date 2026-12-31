# Dependency theo chức năng

Xử lý, EDA, split, Popularity, graph, so sánh/thống kê, lock-selection và pipeline chỉ dùng Python standard library.

| File | Môi trường | Dùng cho |
|---|---|---|
| `collection.txt` | `.venv` | Playwright cho crawler đăng nhập thủ công. |
| `models-lock.txt` | `.venv-models` | **Phiên bản chính xác đã chạy thí nghiệm** (torch 2.14.1+cpu qua extra index). `commands/setup_models.cmd` cài từ file này rồi `pip check`. |
| `models.txt` | — | Dependency trực tiếp (tham khảo khi nâng cấp có chủ đích). |
| `test.txt` | `.venv-models` | Pytest. Được cài cùng môi trường mô hình bằng `commands/setup_models.cmd`. |
| `demo.txt` | `.venv-models` (tuỳ chọn) | Streamlit cho `run.cmd demo`. Không cài mặc định. |

`run.cmd` chọn `.venv-models` cho `features`, `train`, `verify-runs`, `final-test`, `recommend`, `demo`, `experiment`; các lệnh khác dùng `.venv`. Phiên bản dependency thực tế của mỗi run được ghi trong `run.json` → `experiment.dependencies`. Không cài nguyên requirements Python 3.7/Torch 1.11 của upstream vào env hiện tại.
