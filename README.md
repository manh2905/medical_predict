# Hệ Thống Hỗ Trợ Chẩn Đoán Hình Ảnh Phổi (Medical_App)

> **Đồ án môn Khai Phá Dữ Liệu**  
> Ứng dụng hỗ trợ chẩn đoán bệnh phổi từ ảnh X-quang sử dụng kỹ thuật Machine Learning (Random Forest + K-Means Clustering).

---

## Mục lục

1. [Giới thiệu](#1-giới-thiệu)
2. [Tính năng](#2-tính-năng)
3. [Kiến trúc dự án (MVC)](#3-kiến-trúc-dự-án-mvc)
4. [Yêu cầu hệ thống](#4-yêu-cầu-hệ-thống)
5. [Cài đặt thư viện](#5-cài-đặt-thư-viện)
6. [Chuẩn bị mô hình AI](#6-chuẩn-bị-mô-hình-ai)
7. [Cách chạy ứng dụng](#7-cách-chạy-ứng-dụng)
8. [Hướng dẫn sử dụng](#8-hướng-dẫn-sử-dụng)
9. [Giải thích thuật toán](#9-giải-thích-thuật-toán)
10. [Lưu ý quan trọng](#10-lưu-ý-quan-trọng)

---

## 1. Giới thiệu

**Medical_App** là ứng dụng desktop được xây dựng bằng Python, sử dụng mô hình Machine Learning đã huấn luyện sẵn để:

- **Phân loại bệnh phổi** từ ảnh X-quang (Random Forest)
- **Phân cụm mức độ bệnh** để xác định độ nặng (K-Means Clustering)
- **Phát hiện vùng tổn thương** và áp dụng quy tắc kết hợp Apriori để cảnh báo nguy cơ lan rộng
- **Xuất báo cáo y khoa** có cấu trúc 7 mục hiển thị trực quan theo từng thẻ

Các bệnh có thể phát hiện:

| Nhãn              | Mô tả                          |
|-------------------|--------------------------------|
| Bình thường       | Không có tổn thương bất thường |
| COVID-19          | Tổn thương do SARS-CoV-2       |
| Mờ phổi           | Vùng mờ đông đặc trên X-quang  |
| Viêm phổi do Virus| Viêm phổi do các virus khác    |

---

## 2. Tính năng

- Giao diện đồ họa hiện đại (CustomTkinter – Dark Mode)
- Hiển thị ảnh X-quang với **khung đỏ đánh dấu vùng tổn thương**
- Báo cáo y khoa **7 thẻ** riêng biệt:
  - **Chẩn Đoán** – Tên bệnh, mức độ, nhóm phân cụm, nguy cơ
  - **Lâm Sàng** – Biểu hiện lâm sàng tương ứng
  - **Xét Nghiệm** – Các xét nghiệm khuyến nghị
  - **Điều Trị** – Phác đồ điều trị từng bước
  - **Vùng Tổn Thương** – Thanh mật độ 4 góc phổi
  - **Cảnh Báo** – Kết quả phân tích Apriori
  - **Theo Dõi** – Kế hoạch tái khám
- Nhận diện tiếng Việt đầy đủ (Unicode)
- Màu sắc theo mức độ nguy cơ (Xanh / Vàng / Đỏ)

---

## 3. Kiến trúc dự án (MVC)

```
Medical_App/
│
├── models/                     # [Model] Chứa file mô hình AI đã huấn luyện
│   ├── random_forest_medical.pkl   ← Mô hình phân loại bệnh
│   └── kmeans_medical.pkl          ← Mô hình phân cụm mức độ
│
├── core/                       # [Controller] Logic xử lý AI – Backend
│   ├── __init__.py
│   └── ai_engine.py            ← Class MedicalAIEngine: tiền xử lý, phân tích, xuất báo cáo
│
├── gui/                        # [View] Giao diện người dùng – Frontend
│   ├── __init__.py
│   └── main_window.py          ← Class MedicalApp: CTkTabview, hiển thị kết quả
│
├── main.py                     # Điểm khởi chạy duy nhất
└── README.md                   # Tài liệu dự án (file này)
```

### Luồng dữ liệu

```
Người dùng chọn ảnh
        │
        ▼
gui/main_window.py  ──gọi──►  core/ai_engine.py
        │                           │
        │                      1. Tiền xử lý ảnh (CLAHE + GaussianBlur)
        │                      2. Random Forest → phân loại bệnh
        │                      3. K-Means       → phân cụm mức độ
        │                      4. Phân tích vùng mật độ (4 góc)
        │                      5. Apriori rules → cảnh báo
        │                      6. Tra cứu Knowledge Base
        │                           │
        │◄──────── report_dict ──────┘
        │
  Render 7 thẻ báo cáo + ảnh có khung đỏ
```

---

## 4. Yêu cầu hệ thống

| Yêu cầu        | Phiên bản tối thiểu |
|----------------|---------------------|
| Python         | 3.9+                |
| Hệ điều hành   | Windows 10/11, macOS, Linux |
| RAM            | 4 GB (khuyến nghị 8 GB) |
| Ổ cứng         | ~500 MB (bao gồm mô hình) |

---

## 5. Cài đặt thư viện

Mở terminal, điều hướng vào thư mục `Medical_App` và chạy lệnh sau:

```bash
pip install customtkinter opencv-python numpy joblib Pillow scikit-learn
```

**Chi tiết các thư viện:**

| Thư viện         | Mục đích                                        |
|------------------|-------------------------------------------------|
| `customtkinter`  | Giao diện đồ họa hiện đại (Dark Mode)           |
| `opencv-python`  | Đọc ảnh, tiền xử lý (CLAHE, Gaussian Blur)     |
| `numpy`          | Tính toán mảng số học                           |
| `joblib`         | Load file mô hình `.pkl`                        |
| `Pillow`         | Chuyển đổi ảnh để hiển thị trên GUI             |
| `scikit-learn`   | Thư viện ML (RandomForest, KMeans)              |

---

## 6. Chuẩn bị mô hình AI

Trước khi chạy, bạn cần **copy 2 file mô hình** đã huấn luyện vào thư mục `models/`:

```
Medical_App/
└── models/
    ├── random_forest_medical.pkl   ← Copy vào đây
    └── kmeans_medical.pkl          ← Copy vào đây
```

> **Lưu ý:** Các file `.pkl` này được tạo ra từ quá trình huấn luyện (training notebook).  
> Nếu chưa có, hãy chạy notebook huấn luyện trước và lưu mô hình bằng `joblib.dump()`.

**Ví dụ lưu mô hình từ notebook:**
```python
import joblib

# Sau khi huấn luyện xong
joblib.dump(rf_model,     'models/random_forest_medical.pkl')
joblib.dump(kmeans_model, 'models/kmeans_medical.pkl')
```

**Yêu cầu về mô hình:**

| File                          | Loại mô hình      | Input shape        | Output             |
|-------------------------------|-------------------|--------------------|--------------------|
| `random_forest_medical.pkl`   | RandomForestClassifier | `(1, 50176)`  | Class index [0–3]  |
| `kmeans_medical.pkl`          | KMeans            | `(1, 50176)`       | Cluster index [0–2]|

> Input là ảnh grayscale 224×224 = 50.176 pixel, flatten thành vector 1D.

---

## 7. Cách chạy ứng dụng

### Bước 1: Mở terminal và di chuyển vào thư mục dự án

```bash
cd đường/dẫn/đến/Medical_App
```

Ví dụ trên Windows:
```bash
cd e:\WorkSpace\Python\khai_pha_DPT\Cuoiky\App\Medical_App
```

### Bước 2: Chạy ứng dụng

```bash
python main.py
```

Hoặc trên Windows nếu dùng `py`:
```bash
py main.py
```

### Bước 3: Sử dụng giao diện

1. Nhấn nút **"Chọn ảnh X-Quang"**
2. Chọn file ảnh `.jpg`, `.jpeg` hoặc `.png`
3. Hệ thống tự động phân tích và hiển thị kết quả trên **7 thẻ báo cáo**

---

## 8. Hướng dẫn sử dụng

```
┌─────────────────────────────────────────────────────────────┐
│         HỆ THỐNG HỖ TRỢ CHẨN ĐOÁN HÌNH ẢNH PHỔI           │
├──────────────────┬──────────────────────────────────────────┤
│  HÌNH ẢNH        │  BÁO CÁO Y KHOA                         │
│  X-QUANG         │  ┌──────────────────────────────────┐   │
│                  │  │ Chẩn  │ Lâm   │ Xét  │ Điều  │...│   │
│  [Chọn ảnh]      │  │ Đoán  │ Sàng  │ Nghiệm│ Trị  │   │   │
│                  │  └──────────────────────────────────┘   │
│  ┌────────────┐  │  ┌──────────────────────────────────┐   │
│  │  Ảnh X-    │  │  │                                  │   │
│  │  quang có  │  │  │    Nội dung thẻ được chọn        │   │
│  │  khung đỏ  │  │  │                                  │   │
│  └────────────┘  │  └──────────────────────────────────┘   │
│                  │                                          │
│  Kết quả: ...    │                                          │
└──────────────────┴──────────────────────────────────────────┘
```

**Ý nghĩa màu sắc:**

| Màu   | Ý nghĩa                  |
|-------|--------------------------|
| Xanh lá | Bình thường / An toàn  |
| Vàng  | Cảnh báo / Trung bình    |
| Đỏ    | Nguy hiểm / Nguy kịch    |

---

## 9. Giải thích thuật toán

### Random Forest – Phân loại bệnh
- Ảnh X-quang được tiền xử lý: **CLAHE** (tăng tương phản) → **Gaussian Blur** (giảm nhiễu) → resize về **224×224**
- Flatten thành vector 50.176 chiều, đưa vào mô hình Random Forest để phân loại 4 nhãn bệnh

### K-Means – Phân cụm mức độ
- Cùng vector ảnh được đưa vào K-Means (k=3) để xác định nhóm mức độ: **0 (nhẹ)**, **1 (trung bình)**, **2 (nặng)**

### Phân tích vùng mật độ
- Ảnh được chia thành **4 góc**: Đỉnh Trái, Đỉnh Phải, Đáy Trái, Đáy Phải
- Mỗi vùng tính giá trị mật độ pixel trung bình; nếu > **0.55** → vùng đó bị tổn thương

### Apriori – Quy tắc kết hợp
| Quy tắc | Ý nghĩa |
|---------|---------|
| Đáy Trái bị ảnh hưởng, Đáy Phải chưa | Nguy cơ lan sang Đáy Phải > 80% |
| Tổn thương ≥ 3 vùng | Nguy cơ ARDS tiến triển nhanh |

---

## 10. Lưu ý quan trọng

> ⚠️ **CẢNH BÁO Y TẾ**  
> Ứng dụng này chỉ mang tính **hỗ trợ chẩn đoán tự động** và được xây dựng cho mục đích **học thuật**.  
> Kết quả **KHÔNG** thay thế chẩn đoán của bác sĩ chuyên khoa.  
> Mọi quyết định điều trị phải do bác sĩ có thẩm quyền đưa ra.

---

## Tác giả

Đồ án môn **Khai Phá Dữ Liệu** – Cuối kỳ  
Công nghệ: Python · CustomTkinter · OpenCV · Scikit-learn · Joblib · Pillow

---

*README cập nhật lần cuối: 05/2026*
