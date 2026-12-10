# AutoEdit Studio

Tool auto-edit video độc lập cho Windows (chạy bằng 1 file `AutoEditStudio.exe` trên mọi máy, không cần cài Python hay FFmpeg):

- **Học theo mẫu gốc**: Tải lên video mẫu (hoặc nhập trực tiếp từ dự án **CapCut Pro** có sẵn) để học nhịp cắt cảnh, tỷ lệ khung hình (9:16, 16:9...), kiểu chuyển cảnh và vị trí/màu sắc/cỡ chữ của phụ đề.
- **Thumbnail mở đầu giống clip gốc**: Tự chọn khung hình nét nhất từ source gốc (hoặc dùng ảnh riêng) + chèn tiêu đề tiếng Nhật nổi bật; xuất thẳng làm đoạn mở đầu & ảnh bìa `draft_cover.jpg` trong CapCut Pro lẫn MP4.
- **Cắt gọt phần thừa & bỏ sub gốc**: Tự động cắt bỏ viền đen, vùng hardsub dưới đáy source, intro/outro thừa và các đoạn đứng hình/màn hình đen.
- **Khóa cứng quy tắc `< 8 giây` & chống lặp cảnh tối đa**: Mọi đoạn cắt từ source gốc luôn `< 8s`, chấm điểm đa dạng màu sắc (HSV) + phân bổ thời gian để ưu tiên 0% lặp cảnh trừ khi source ngắn hơn MP3.
- **Tự động tạo phụ đề tiếng Nhật (Whisper ASR)**: Nhận diện giọng nói từ file MP3 tiếng Nhật chuẩn word-timing, tự ngắt dòng theo dấu câu tiếng Nhật, chỉnh sửa trực tiếp trên Web UI và tải `.srt`.
- **Liên kết 2 chiều với CapCut Pro (9.x) & Render MP4 FFmpeg**.
- **Tự động cập nhật (Auto-Update)**: Khi có bản Release mới trên GitHub (`duynguyendnhhb08/auto-edit`), `AutoEditStudio.exe` tự kiểm tra, tải bản mới, tự thay thế và khởi động lại mà vẫn giữ nguyên toàn bộ mẫu & dữ liệu của bạn.

## Tải & Chạy Ngay (Bản Portable EXE)

1. Vào trang [GitHub Releases](https://github.com/duynguyendnhhb08/auto-edit/releases/latest) và tải **`AutoEditStudio.exe`**.
2. Nhấp đúp **`AutoEditStudio.exe`** — trình duyệt sẽ tự mở giao diện Web UI.

## Cách phát hành bản mới (để các máy tự động cập nhật)

1. Tăng phiên bản `APP_VERSION` trong `backend/version.py` (ví dụ `"1.0.1"`).
2. Commit, tạo tag và push lên GitHub:
   ```bash
   git add .
   git commit -m "Release v1.0.1"
   git tag v1.0.1
   git push origin main --tags
   ```
3. GitHub Actions sẽ tự động chạy test, build `AutoEditStudio.exe` mới và đăng lên **GitHub Releases**. Mọi máy đang chạy bản cũ sẽ tự động nhận thông báo và tự cài bản cập nhật mới!

## Tự build EXE trên máy local

```powershell
.\.venv\Scripts\python.exe build_exe.py
```
File hoàn chỉnh sẽ nằm tại `dist\AutoEditStudio.exe`.
