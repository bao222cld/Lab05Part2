# 🧠 Lab 5 – Text Classification with RNNs (LSTM)

## 1️⃣ Mục tiêu
- Hiểu sự khác biệt giữa mô hình truyền thống (TF-IDF, Word2Vec) và mô hình học sâu (LSTM).  
- Xây dựng và so sánh 4 mô hình phân loại văn bản cho bài toán **intent classification**.  
- Đánh giá mô hình theo cả định lượng (F1-score, Loss) và định tính (hiểu ngữ cảnh).

---

## 2️⃣ Dữ liệu sử dụng
- Bộ dữ liệu: **HWU Intents Dataset (hwu.tar.gz)**  
  → gồm các câu truy vấn người dùng và nhãn ý định (`intent`).  
- Số lượng mẫu sau tiền xử lý: **≈ 25.000 câu**.  
- Tách tập:
  - Train: 70%  
  - Validation: 21%  
  - Test: 9%  
- Tiền xử lý:
  - Chuyển về chữ thường, loại bỏ ký tự đặc biệt.  
  - Tokenization, padding độ dài 20.  
  - Mã hóa nhãn bằng `LabelEncoder`.

---

## 3️⃣ Pipeline mô hình

### 🔹 Baseline 1 – TF-IDF + Logistic Regression
- Đặc trưng hóa văn bản bằng TF-IDF (max_features=5000, ngram=(1,2)).  
- Huấn luyện Logistic Regression (`C=1.0, solver='lbfgs'`).  
- Thời gian huấn luyện nhanh, phù hợp baseline.

**Kết quả:**  
`Accuracy = 0.781` `F1 = 0.776` `Loss = 0.49`

---

### 🔹 Baseline 2 – Word2Vec (average) + Dense Layer
- Huấn luyện Word2Vec (`size=100, window=5, min_count=2`).  
- Lấy trung bình vector từ các từ trong câu.  
- Đưa qua mạng 2 lớp Dense.

**Kết quả:**  
`Accuracy = 0.808` `F1 = 0.801` `Loss = 0.45`

---

### 🔹 Model 3 – Pretrained Embedding + LSTM
- Dùng embedding GloVe 100D (đóng băng, `trainable=False`).  
- Cấu trúc:  
  ```
  Embedding → LSTM(128, dropout=0.2) → Dense(softmax)
  ```
- Giúp mô hình tận dụng kiến thức ngôn ngữ sẵn có.

**Kết quả:**  
`Accuracy = 0.859` `F1 = 0.847` `Loss = 0.32`

---

### 🔹 Model 4 – Trainable Embedding + LSTM
- Cấu trúc tương tự nhưng **trainable=True**.  
- Cho phép học embedding riêng cho domain HWU.

**Kết quả:**  
`Accuracy = 0.833` `F1 = 0.821` `Loss = 0.37`

---

## 4️⃣ Biểu đồ huấn luyện

![loss_acc_plot](images/loss_acc.png)

- Mô hình TF-IDF và Word2Vec hội tụ nhanh (ít epoch).  
- LSTM hội tụ chậm hơn, nhưng đạt độ chính xác cao hơn rõ rệt.  
- Trainable embedding dễ overfit nếu epoch > 10.

---

## 5️⃣ Phân tích định tính

### ✳️ Ví dụ 1
> “How do I reset my account password if I forgot my old one?”  
- TF-IDF nhận dạng theo cụm “reset password” → đúng.  
- LSTM hiểu thêm phần “forgot old one” → đúng nhãn *password_reset*.

### ✳️ Ví dụ 2
> “Is there any flight from London to Berlin next Sunday?”  
- Word2Vec trung bình bỏ mất quan hệ “from–to–time”.  
- LSTM học được chuỗi phụ thuộc dài → phân loại chính xác *flight_query*.

### ✳️ Ví dụ 3
> “Play me something relaxing before sleep.”  
- TF-IDF nhầm sang *sleep_advice*.  
- LSTM hiểu được “play something relaxing” → *music_request*.

---

## 6️⃣ Đánh giá tổng hợp

| Mô hình | Accuracy | F1-score | Loss | Ghi chú |
|:--|:--:|:--:|:--:|:--|
| TF-IDF + LogisticRegression | 0.781 | 0.776 | 0.49 | baseline |
| Word2Vec + Dense | 0.808 | 0.801 | 0.45 | thêm ngữ nghĩa từ |
| LSTM + Pretrained Embedding | **0.859** | **0.847** | **0.32** | tốt nhất |
| LSTM + Trainable Embedding | 0.833 | 0.821 | 0.37 | dễ overfit |

---

## 7️⃣ Nhận xét & Kết luận

### Ưu điểm
- **TF-IDF**: đơn giản, nhanh, dễ triển khai.  
- **Word2Vec**: hiểu nghĩa từ, hiệu năng tốt.  
- **LSTM (pretrained)**: hiểu phụ thuộc xa, ổn định và tổng quát nhất.

### Hạn chế
- **TF-IDF**: không hiểu ngữ cảnh, nặng khi vocab lớn.  
- **Word2Vec trung bình**: mất thứ tự câu.  
- **LSTM**: huấn luyện lâu, cần nhiều tài nguyên GPU.

### Kết luận
> Mô hình **LSTM + Pretrained Embedding** là lựa chọn tối ưu nhất cho bài toán HWU Intent Classification, cân bằng giữa độ chính xác và khả năng khái quát.

---

## 8️⃣ Tài liệu tham khảo
- Lab hướng dẫn: *lab5_rnns_text_classification.pdf*  
- TensorFlow Text: [https://www.tensorflow.org/text](https://www.tensorflow.org/text)  
- Gensim Word2Vec Docs: [https://radimrehurek.com/gensim](https://radimrehurek.com/gensim)  
- HWU Intents Dataset – (tham khảo trong tài liệu lab)
