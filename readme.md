# Chatbot Tra cứu Thông tin Trường Đại học (University FAQ Chatbot)

Hệ thống trợ lý ảo hỏi – đáp tự động bằng tiếng Việt, hỗ trợ sinh viên và thí sinh tra cứu nhanh các thông tin hành chính, học vụ, tuyển sinh, học phí, học bổng và đời sống sinh viên.

Dự án sử dụng kiến trúc học máy truyền thống gọn nhẹ (**TF-IDF kết hợp từ & ký tự + LinearSVC + Cosine Confidence Gate**) giúp đạt tốc độ huấn luyện và phản hồi dưới 1 giây trên CPU, đồng thời xử lý tốt ngôn ngữ tự nhiên đặc thù của sinh viên như viết tắt, gõ không dấu hoặc sai chính tả nhẹ.

---

# Tính năng nổi bật

* **Hiểu ngôn ngữ tự nhiên của sinh viên:** Tự động chuẩn hóa chữ viết thường, loại bỏ dấu tiếng Việt (NFD), lọc từ đệm giao tiếp và giải mã hơn 30 từ viết tắt phổ biến (`ko`, `dc`, `dk`, `sv`, `ktx`, `cntt`, `hp`, `hb`, `tkb`, `gpa`,...).
* **Trích xuất đặc trưng đa cấp độ:** Kết hợp `Word N-grams (1, 2)` để nắm bắt ngữ nghĩa cụm từ và `Character N-grams (2, 5)` để chống chịu lỗi gõ phím, thiếu dấu.
* **Cơ chế ra quyết định 3 tầng (Three-tier Decision):** Hạn chế tối đa tình trạng trả lời sai lệch đối với các câu hỏi mơ hồ hoặc nằm ngoài phạm vi tri thức của nhà trường.
* **Giao diện web tương tác trực quan:** Tích hợp sẵn giao diện trò chuyện hiện đại trên **Gradio**, kèm các câu hỏi gợi ý mẫu và thông tin gỡ lỗi độ tin cậy (confidence score).
* **Dễ dàng mở rộng tri thức:** Toàn bộ dữ liệu hỏi đáp được lưu trữ tập trung trong một tệp `faq_data.json` duy nhất, không yêu cầu cơ sở dữ liệu phức tạp hay GPU.

---

# Cấu trúc dự án

```text
university-faq-chatbot/
├── chatbot_faq_dai_hoc.ipynb   # Mã nguồn chính (tiền xử lý, huấn luyện, kiểm thử & giao diện Gradio)
├── faq_data.json               # Cơ sở dữ liệu tri thức gồm 53 chủ đề FAQ thuộc 16 nhóm ý định
└── README.md                   # Tài liệu hướng dẫn dự án
```

---

# Cơ sở dữ liệu tri thức (`faq_data.json`)

Tệp `faq_data.json` bao gồm **53 mục FAQ** được phân loại thành **16 nhóm ý định (intents)** cốt lõi:

| Nhóm chủ đề | Nội dung chính |
| :--- | :--- |
| **Tuyển sinh & Ngành học** | Phương thức xét tuyển, điểm chuẩn, danh mục ngành đào tạo, chương trình chất lượng cao |
| **Học phí & Học bổng** | Mức thu học phí theo tín chỉ, hạn nộp, học bổng khuyến khích học tập, học bổng tài trợ |
| **Học vụ & Đăng ký môn** | Đăng ký học phần, hủy/rút học phần, xem thời khóa biểu, lịch thi |
| **Quy chế & Điểm số** | Thang điểm 10/4, cách tính GPA, điều kiện cảnh báo học vụ, học cải thiện |
| **Giấy tờ & Thủ tục** | Xin giấy xác nhận sinh viên, bảng điểm, thẻ sinh viên, bảo lưu kết quả |
| **Tốt nghiệp & Thực tập** | Điều kiện xét tốt nghiệp, chuẩn đầu ra ngoại ngữ/tin học, thực tập doanh nghiệp |
| **Đời sống & Tiện ích** | Đăng ký ký túc xá (KTX), thư viện, câu lạc bộ sinh viên, hỗ trợ tài khoản cổng thông tin |
| **Liên hệ & Chào hỏi** | Thông tin phòng Công tác sinh viên, phòng Đào tạo, các mẫu câu giao tiếp cơ bản |

Mỗi mục trong `faq_data.json` tuân theo cấu trúc chuẩn gồm 1 câu hỏi chính, 4 câu hỏi biến thể đồng nghĩa và 1 câu trả lời chính thức:

```json
{
  "id": "HP_01",
  "intent": "hoc_phi",
  "question": "Học phí một tín chỉ hiện nay là bao nhiêu?",
  "variants": [
    "Mức thu học phí năm nay tính như thế nào?",
    "1 tín chỉ bao nhiêu tiền vậy ạ?",
    "Cho em hỏi đơn giá học phí",
    "Hoc phi 1 tin chi la bao nhieu"
  ],
  "answer": "Mức học phí được tính theo số tín chỉ đăng ký thực tế..."
}
```

---

# Kiến trúc & Cơ chế hoạt động

1. **Tiền xử lý (`preprocess_text`):**
   * Chuyển về chữ thường, tách từ và mở rộng từ viết tắt theo từ điển ánh xạ.
   * Chuẩn hóa Unicode NFD để đưa văn bản về dạng không dấu, giúp đồng nhất truy vấn có dấu và không dấu.
   * Loại bỏ các từ đệm dư thừa (`ạ`, `nhé`, `cho em hỏi`, `ad ơi`,...).
2. **Huấn luyện mô hình (`UniversityFAQChatbot`):**
   * Kết hợp `TfidfVectorizer` mức từ và mức ký tự thông qua `FeatureUnion`.
   * Huấn luyện bộ phân loại `LinearSVC(C=1.0)` trên tập dữ liệu được làm giàu từ câu hỏi gốc và các biến thể.
3. **Cổng kiểm soát độ tin cậy 3 tầng:**
   Sử dụng hai ngưỡng quyết định $\tau_{lo} = 0.48$ và $\tau_{hi} = 0.70$ kết hợp giữa dự đoán của `LinearSVC` và độ tương đồng `Cosine Similarity`:
   * **Trả lời trực tiếp (`ANSWER`):** Khi độ tin cậy $s \ge 0.70$ và hai bộ đánh giá đồng thuận — hệ thống trả về câu trả lời chính thức.
   * **Gợi ý làm rõ (`SUGGEST`):** Khi $0.48 \le s < 0.70$ hoặc hai bộ đánh giá chưa đồng thuận — hệ thống hiển thị 3 câu hỏi gần nhất để sinh viên lựa chọn.
   * **Từ chối ngoài phạm vi (`REJECT`):** Khi $s < 0.48$ — hệ thống thông báo câu hỏi nằm ngoài dữ liệu hỗ trợ và hướng dẫn liên hệ phòng ban chuyên trách.

---

# Hướng dẫn cài đặt và chạy chương trình

### Cách 1: Chạy trên Google Colab (Khuyên dùng)
1. Mở tệp mã nguồn `.ipynb` bằng **Google Colab**.
2. Tải lên tệp **`faq_data.json`** vào thư mục làm việc hiện tại (`/content/faq_data.json`).
3. Chọn **Runtime $\rightarrow$ Run all** để chạy toàn bộ các ô mã.
4. Truy cập đường dẫn giao diện **Gradio** xuất hiện ở cuối notebook để bắt đầu trò chuyện.

### Cách 2: Chạy trên máy tính cá nhân (Local)

**1. Cài đặt các thư viện cần thiết:**
```bash
pip install numpy scikit-learn gradio jupyter
```

**2. Khởi chạy Jupyter Notebook:**
```bash
jupyter notebook chatbot_faq_dai_hoc.ipynb
```
*(Đảm bảo tệp `faq_data.json` nằm cùng thư mục với tệp notebook trước khi chạy).*

---

# Tùy chỉnh & Mở rộng

* **Thêm câu hỏi mới:** Mở `faq_data.json`, thêm một đối tượng mới với `id` duy nhất, kèm từ 3–5 câu `variants` tự nhiên và chạy lại bước huấn luyện (`bot.train()`).
* **Bổ sung từ viết tắt:** Cập nhật từ điển `ABBREVIATIONS` trong notebook để hệ thống nhận diện thêm các từ lóng hoặc ký hiệu viết tắt mới của sinh viên.
* **Điều chỉnh độ nhạy:** Thay đổi hai tham số `tau_lo` và `tau_hi` khi khởi tạo `UniversityFAQChatbot` nếu muốn hệ thống trả lời chặt chẽ hơn hoặc cởi mở hơn.