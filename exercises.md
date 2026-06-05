# Day 7 — Exercises
## Data Foundations: Embedding & Vector Store | Lab Worksheet

---

## Part 1 — Warm-up (Cá nhân)

### Exercise 1.1 — Cosine Similarity in Plain Language

No math required — explain conceptually:

- What does it mean for two text chunks to have high cosine similarity?
- Give a concrete example of two sentences that would have HIGH similarity and two that would have LOW similarity.
- Why is cosine similarity preferred over Euclidean distance for text embeddings?

> **Ghi kết quả vào:** Report — Section 1 (Warm-up)

---

### Exercise 1.2 — Chunking Math

- A document is 10,000 characters. You chunk it with `chunk_size=500`, `overlap=50`. How many chunks do you expect?
- Formula: `num_chunks = ceil((doc_length - overlap) / (chunk_size - overlap))`
- If overlap is increased to 100, how does this change the chunk count? Why would you want more overlap?

> **Ghi kết quả vào:** Report — Section 1 (Warm-up)

---

## Part 2 — Core Coding (Cá nhân)

Implement all TODOs in `src/chunking.py`, `src/store.py`, và `src/agent.py`. `Document` dataclass và `FixedSizeChunker` đã được implement sẵn làm ví dụ — đọc kỹ để hiểu pattern trước khi implement phần còn lại.

Run `pytest tests/` to check progress.

### Checklist
- [x] `Document` dataclass — ĐÃ IMPLEMENT SẴN
- [x] `FixedSizeChunker` — ĐÃ IMPLEMENT SẴN
- [x] `SentenceChunker` — split on sentence boundaries, group into chunks
- [x] `RecursiveChunker` — try separators in order, recurse on oversized pieces
- [x] `compute_similarity` — cosine similarity formula with zero-magnitude guard
- [x] `ChunkingStrategyComparator` — call all three, compute stats
- [x] `EmbeddingStore.__init__` — initialize store (in-memory or ChromaDB)
- [x] `EmbeddingStore.add_documents` — embed and store each document
- [x] `EmbeddingStore.search` — embed query, rank by dot product
- [x] `EmbeddingStore.get_collection_size` — return count
- [x] `EmbeddingStore.search_with_filter` — filter by metadata, then search
- [x] `EmbeddingStore.delete_document` — remove all chunks for a doc_id
- [x] `KnowledgeBaseAgent.answer` — retrieve + build prompt + call LLM

> **Nộp code:** `src/`
> **Ghi approach vào:** Report — Section 4 (My Approach)

---

## Part 3 — So Sánh Retrieval Strategy (Nhóm)

### Exercise 3.0 — Chuẩn Bị Tài Liệu (Giờ đầu tiên)

Mỗi nhóm chọn một domain và chuẩn bị bộ tài liệu:

**Step 1 — Chọn domain:** Văn bản pháp luật Việt Nam (Bảo hiểm xã hội, Hôn nhân gia đình, Lao động).
*Lý do chọn:* Đây là loại dữ liệu có cấu trúc chương, mục, điều, khoản rõ ràng nhưng lại khó tra cứu thủ công khi người dùng hỏi bằng ngôn ngữ tự nhiên. Phù hợp để kiểm thử embedding, vector store, metadata filtering và RAG agent.

**Step 2 — Thu thập 5-10 tài liệu.** Lưu dưới dạng `.txt` hoặc `.md` vào thư mục `data/`.

> **Tip chuyển PDF sang Markdown:**
> - `pip install marker-pdf` → `marker_single input.pdf output/` (chất lượng cao, giữ cấu trúc)
> - `pip install pymupdf4llm` → `pymupdf4llm.to_markdown("input.pdf")` (nhanh, đơn giản)
> - Hoặc copy-paste nội dung từ PDF/web vào file `.txt`

Ghi vào bảng:

| # | Tên tài liệu | Nguồn | Số ký tự | Metadata đã gán |
|---|--------------|-------|----------|-----------------|
| 1 | `luat_bhxh_I.txt` | `data/luat_bhxh_I.txt` | 17,256 | `domain=bao_hiem_xa_hoi`, `collection=legal`, `language=vi`, `source`, `file_name` |
| 2 | `luat_bhxh_V.txt` | `data/luat_bhxh_V.txt` | 72,778 | `domain=bao_hiem_xa_hoi`, `collection=legal`, `language=vi`, `source`, `file_name` |
| 3 | `luat_hon_nhan_III.txt` | `data/luat_hon_nhan_III.txt` | 18,360 | `domain=hon_nhan_gia_dinh`, `collection=legal`, `language=vi`, `source`, `file_name` |
| 4 | `luat_hon_nhan_V.txt` | `data/luat_hon_nhan_V.txt` | 25,573 | `domain=hon_nhan_gia_dinh`, `collection=legal`, `language=vi`, `source`, `file_name` |
| 5 | `luat_lao_dong_III.txt` | `data/luat_lao_dong_III.txt` | 40,176 | `domain=lao_dong`, `collection=legal`, `language=vi`, `source`, `file_name` |

**Step 3 — Thiết kế metadata schema:**

| Trường metadata | Kiểu | Ví dụ giá trị | Tại sao hữu ích cho retrieval? |
|---|---|---|---|
| `source` | string | `data/luat_bhxh_V.txt` | Giúp hiển thị nguồn tài liệu của chunk được retrieve và kiểm tra câu trả lời có căn cứ hay không. |
| `file_name` | string | `luat_lao_dong_III.txt` | Cho phép phân biệt các file/chương luật khác nhau khi debug hoặc export kết quả benchmark. |
| `domain` | string | `bao_hiem_xa_hoi`, `hon_nhan_gia_dinh`, `lao_dong` | Dùng để filter retrieval theo lĩnh vực pháp luật, giảm nhiễu giữa các bộ luật có thuật ngữ gần giống nhau. |
| `domain_label` | string | `Bảo hiểm xã hội` | Dùng cho UI/trace để người dùng đọc metadata dễ hơn thay vì chỉ thấy key kỹ thuật. |
| `language` | string | `vi` | Xác nhận toàn bộ corpus là tiếng Việt, hữu ích khi chọn embedding model hoặc xử lý prompt. |
| `collection` | string | `legal` | Đánh dấu nhóm dữ liệu thuộc corpus pháp luật, thuận tiện nếu sau này thêm domain khác. |
| `chunk_strategy` | string | `agentic`, `recursive`, `parent_child` | Cho phép so sánh chất lượng retrieval giữa các phương pháp chunking khác nhau trên cùng corpus. |
| `chunk_index` / `chunk_count` | integer | `12 / 80` | Giúp định vị chunk trong tài liệu gốc và kiểm tra ranh giới chunk khi phân tích kết quả. |

> **Ghi kết quả vào:** Report — Section 2 (Document Selection)

---

---

### Exercise 3.1 — Thiết Kế Retrieval Strategy (Mỗi người thử riêng)

Mỗi thành viên **tự chọn strategy riêng** để thử trên cùng bộ tài liệu nhóm.

**Step 1 — Baseline:** Chạy `ChunkingStrategyComparator().compare()` trên 2-3 tài liệu. Ghi kết quả.

| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |
|-----------|----------|-------------|------------|-------------------|
| `luat_bhxh_I.txt` | FixedSizeChunker (`fixed_size`) | 18 | 958.7 | Medium — giữ kích thước chunk ổn định nhưng có thể cắt ngang điều/khoản. |
| `luat_bhxh_I.txt` | SentenceChunker (`by_sentences`) | 43 | 399.0 | Medium — giữ nguyên câu nhưng tạo nhiều chunk ngắn, đôi khi thiếu bối cảnh pháp lý rộng hơn. |
| `luat_bhxh_I.txt` | RecursiveChunker (`recursive`) | 19 | 906.3 | High — ưu tiên tách theo đoạn/xuống dòng nên giữ cấu trúc văn bản luật tốt hơn. |

**Step 2 — Chọn hoặc thiết kế strategy của bạn:**
* **Chiến lược của mình:** `AgenticChunker`.
* **Rationale:** Các điều luật có cấu trúc chương, mục, điều, khoản có ý nghĩa pháp lý tự nhiên. Việc sử dụng LLM để cắt nhỏ văn bản dựa trên ý nghĩa trọn vẹn (bao gồm điều kiện và ngoại lệ) giúp chunk gắn kết ngữ cảnh tốt hơn.

```python
class AgenticChunker:
    """Agentic chunking strategy using an LLM to dynamically determine cohesive semantic boundaries."""
    def __init__(self, llm_fn=None, chunk_size=1600, max_input_chars=6000):
        self.llm_fn = llm_fn
        self.chunk_size = chunk_size
        self.max_input_chars = max_input_chars

    def chunk(self, text: str) -> list[str]:
        # Splits long document into window parts using RecursiveChunker
        # Calls LLM to identify semantic boundaries and outputs JSON structured chunks
        # Fallback to RecursiveChunker on failure or parsing errors.
        ...
```

**Step 3 — So sánh:** Custom/tuned strategy vs baseline trên cùng tài liệu.

* **Baseline (Recursive):** Chunk count = 19, Avg Length = 906.3. Giữ cấu trúc ranh giới đoạn khá tốt nhưng còn bị động về mặt ngữ nghĩa pháp lý.
* **Custom (Agentic):** Chunk count = 213 (cho toàn bộ corpus), Avg Length = 1319.1. Đạt độ chính xác tuyệt đối 15/15 trên benchmark nhờ gán thêm metadata đa dạng và summaries/titles cô đọng.

---

### Exercise 3.2 — Chuẩn Bị Benchmark Queries

Mỗi nhóm viết **đúng 5 benchmark queries** kèm **gold answers**.

| # | Query | Gold Answer (câu trả lời đúng) | Chunk nào chứa thông tin? |
|---|-------|-------------------------------|--------------------------|
| 1 | Điều kiện về thời gian đóng bảo hiểm xã hội để lao động nữ được hưởng chế độ thai sản khi sinh con là gì? | Lao động nữ sinh con phải đóng bảo hiểm xã hội bắt buộc từ đủ 06 tháng trở lên trong thời gian 12 tháng liền kề trước khi sinh con. Trường hợp lao động nữ đã đóng bảo hiểm xã hội bắt buộc từ đủ 12 tháng trở lên mà khi mang thai phải nghỉ việc để dưỡng thai theo chỉ định của người hành nghề khám bệnh, chữa bệnh thì phải đóng bảo hiểm xã hội bắt buộc từ đủ 03 tháng trở lên trong thời gian 12 tháng liền kề trước khi sinh con. | `luat_bhxh_I.txt` (Điều 50) |
| 2 | Mức hưởng trợ cấp ốm đau một tháng của người lao động làm việc trong điều kiện bình thường được tính như thế nào? | Mức hưởng trợ cấp ốm đau của người lao động làm việc trong điều kiện bình thường bằng 75% tiền lương làm căn cứ đóng bảo hiểm xã hội của tháng gần nhất trước tháng nghỉ việc hưởng chế độ ốm đau. Trường hợp phải nghỉ việc ngay trong tháng đầu tiên tham gia hoặc tháng tham gia trở lại thì tính trên tiền lương làm căn cứ đóng bảo hiểm xã hội của tháng đó. | `luat_bhxh_I.txt` (Điều 45) |
| 3 | Mức trợ cấp một lần khi nghỉ hưu được quy định như thế nào đối với người có số năm đóng bảo hiểm xã hội cao hơn mức tối đa hưởng lương hưu? | Khi nghỉ hưu, lao động nam có thời gian đóng bảo hiểm xã hội cao hơn 35 năm, lao động nữ có thời gian đóng cao hơn 30 năm thì ngoài lương hưu còn được hưởng trợ cấp một lần. Mức hưởng trợ cấp một lần cho mỗi năm đóng cao hơn bằng 0,5 lần của mức bình quân tiền lương làm căn cứ đóng bảo hiểm xã hội cho đến tuổi nghỉ hưu. Trường hợp người lao động đã đủ điều kiện hưởng lương hưu mà tiếp tục đóng bảo hiểm xã hội thì mức trợ cấp bằng 02 lần mức bình quân tiền lương cho mỗi năm đóng cao hơn kể từ sau thời điểm đủ tuổi nghỉ hưu đến thời điểm nghỉ hưu. | `luat_bhxh_I.txt` (Điều 68) |
| 4 | Công dân Việt Nam cần đáp ứng điều kiện gì để được hưởng trợ cấp hưu trí xã hội? | Công dân Việt Nam được hưởng trợ cấp hưu trí xã hội khi từ đủ 75 tuổi trở lên, không hưởng lương hưu hoặc trợ cấp bảo hiểm xã hội hằng tháng (trừ trường hợp Chính phủ quy định khác) và có văn bản đề nghị hưởng trợ cấp hưu trí xã hội. Đối với người từ đủ 70 tuổi đến dưới 75 tuổi thuộc hộ nghèo, hộ cận nghèo, nếu đáp ứng điều kiện không hưởng lương hưu, trợ cấp bảo hiểm xã hội hằng tháng và có văn bản đề nghị thì cũng được hưởng trợ cấp hưu trí xã hội. | `luat_bhxh_I.txt` (Điều 21) |
| 5 | Mức trợ cấp mai táng đối với thân nhân của người lao động tham gia bảo hiểm xã hội bắt buộc bị chết là bao nhiêu? | Mức trợ cấp mai táng bằng 10 lần mức tham chiếu tại tháng mà người lao động chết. Điều kiện để được nhận trợ cấp mai táng là người lao động có thời gian đóng bảo hiểm xã hội bắt buộc từ đủ 12 tháng trở lên; hoặc chết do tai nạn lao động, bệnh nghề nghiệp; hoặc đang hưởng, tạm dừng hưởng lương hưu, trợ cấp tai nạn lao động, bệnh nghề nghiệp hằng tháng đã nghỉ việc. | `luat_bhxh_I.txt` (Điều 85) |

---

### Exercise 3.3 — Cosine Similarity Predictions (Cá nhân)

Chạy `compute_similarity()` trên 5 cặp câu:

| Cặp | Câu A | Câu B | Dự đoán | Actual Score | Kết quả |
|---|---|---|---|---|---|
| 1 | Lao động nữ sinh con phải đóng bảo hiểm xã hội đủ 06 tháng trong 12 tháng trước khi sinh. | Điều kiện hưởng thai sản là người lao động nữ đã đóng BHXH từ đủ sáu tháng trong vòng một năm trước khi sinh con. | HIGH | 0.5831 | Đúng |
| 2 | Nam từ đủ 20 tuổi và nữ từ đủ 18 tuổi được kết hôn hợp pháp. | Mức trợ cấp mai táng bằng 10 lần mức tham chiếu tại tháng người lao động chết. | LOW | 0.3872 | Đúng |
| 3 | Con dưới 36 tháng tuổi khi ly hôn được giao cho mẹ trực tiếp nuôi, trừ trường hợp đặc biệt. | Sau khi ly hôn, trẻ dưới ba tuổi thường được ưu tiên giao cho người mẹ chăm sóc nếu mẹ đủ điều kiện. | HIGH | 0.4821 | Đúng |
| 4 | Người lao động được đơn phương chấm dứt hợp đồng không cần báo trước khi không được trả đủ lương. | Người sử dụng lao động phải báo trước ít nhất 45 ngày khi chấm dứt hợp đồng không xác định thời hạn. | MEDIUM | 0.6621 | Đúng |
| 5 | Tiền lương tính trợ cấp thôi việc là tiền lương bình quân của 06 tháng liền kề trước khi thôi việc. | Tài sản chung của vợ chồng gồm thu nhập do lao động và hoạt động sản xuất kinh doanh trong thời kỳ hôn nhân. | LOW | 0.3259 | Đúng |

* **Suy ngẫm:** Cặp 4 đạt điểm tương đồng cao nhất (0.6621) dù chủ thể hành động ngược nhau (một bên là quyền người lao động, một bên là nghĩa vụ của người sử dụng lao động). Điều này chỉ ra rằng mô hình embedding biểu diễn rất tốt similarity của ngữ cảnh/chủ đề lớn (chấm dứt hợp đồng lao động, báo trước) nhưng chưa phân biệt rõ ràng vai trò pháp lý/hướng nghĩa vụ.

---

### Exercise 3.4 — Chạy Benchmark & So Sánh Trong Nhóm

**Step 1 & 2 — So sánh các chiến lược trong nhóm:**
* **Lưu Thiện Việt Cường (Agentic Chunking):** 10/10 (15/15). Điểm mạnh: giữ bối cảnh pháp lý, có metadata phong phú. Điểm yếu: tốn API và thời gian index.
* **Nguyễn Anh Quân (Parent-Child Chunking):** 10/10 (15/15). Điểm mạnh: cân bằng tốt child chunk nhỏ để match và parent chunk lớn để lấy context.
* **Đinh Nhật Thành (Late Chunking):** 8.7/10 (13/15). Điểm mạnh: gán ngữ cảnh trước khi embed giúp liên kết ý nghĩa giữa các câu trong văn bản tốt hơn baseline.
* **Nguyễn Khánh Toàn (StructureChunker):** 3.3/10 (5/15). Điểm mạnh: bám sát cấu trúc heading. Điểm yếu: dễ mất thông tin nằm sâu trong văn bản.
* **Phạm Thị Linh Chi (LawChunker):** 3.3/10 (5/15). Điểm mạnh: chia theo Điều/Khoản. Điểm yếu: chưa tối ưu hóa cho các câu hỏi chi tiết.
* **Phạm Trung Hiếu (Baseline Tuning):** 2/10 (3/15). Điểm mạnh: cung cấp mốc so sánh cơ bản tốt cho nhóm.

**Step 3 — Bài học rút ra:**
Chiến lược chunking dựa trên cấu trúc ngữ nghĩa (Parent-Child, Agentic, Late Chunking) vượt trội hoàn toàn so với baseline ngắt cứng (Fixed-Size, Sentence) trong các ứng dụng luật pháp đòi hỏi tính toàn vẹn của ngữ cảnh. Metadata filtering đóng vai trò lọc nhiễu then chốt để thu hẹp phạm vi tìm kiếm theo đúng phân loại luật.

---

### Exercise 3.5 — Failure Analysis

* **Query thất bại:** *"Thời hạn báo trước của người sử dụng lao động khi đơn phương chấm dứt hợp đồng lao động không xác định thời hạn là bao nhiêu ngày?"* (Query 15)
* **Hiện tượng:** Khi sử dụng các baseline cơ học như `fixed_size` hoặc `by_sentences`, câu trả lời sinh ra chỉ nêu được ý chính là "ít nhất 45 ngày" mà hoàn toàn bỏ sót các trường hợp ngoại lệ đặc thù và các trường hợp không áp dụng nghĩa vụ báo trước nằm ở cuối Điều luật.
* **Nguyên nhân:**
  * **Precision & Chunk Coherence:** Do chunking baseline cắt thô bạo theo số ký tự/số câu, các phần ngoại lệ và lưu ý quan trọng bị tách sang một chunk khác hoàn toàn.
  * **Retrieval Limit:** Chunk chứa thông tin chính đạt cosine similarity cao hơn nên được xếp lên đầu, trong khi chunk chứa ngoại lệ bị đẩy xuống dưới và vượt quá giới hạn `top_k=3` được đưa vào prompt của LLM.
* **Đề xuất cải tiến:** Sử dụng **Parent-Child Chunking** (child nhỏ để matching, parent lớn để LLM đọc trọn vẹn ngữ cảnh) hoặc chuyển sang **Article-based Chunking** để gom toàn bộ nội dung của một Điều luật thành một đơn vị thông tin đồng nhất.

---

## Submission Checklist

- [x] All tests pass: `pytest tests/ -v`
- [x] `src/` updated (cá nhân)
- [x] Report completed (`report/REPORT.md` — 1 file/sinh viên)
