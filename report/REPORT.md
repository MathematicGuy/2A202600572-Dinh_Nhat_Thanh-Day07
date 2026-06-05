# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Đinh Nhật Thành
**Nhóm:** B5
**Ngày:** 5/6/2026

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**
> High cosine similarity nghĩa là hai đoạn văn bản có hướng vector gần giống nhau trong không gian embedding, tức là chúng nói về nội dung hoặc ý nghĩa tương tự nhau. Điểm càng gần 1 thì hai đoạn càng giống về mặt ngữ nghĩa, dù có thể không dùng chính xác cùng từ.

**Ví dụ HIGH similarity:**
- Sentence A: A vector store saves embeddings and retrieves similar documents.
- Sentence B: A vector database stores text vectors and searches for semantically close content.
- Tại sao tương đồng: Hai câu đều nói về cùng một khái niệm: lưu embedding/vector và tìm kiếm nội dung tương tự theo nghĩa.

**Ví dụ LOW similarity:**
- Sentence A: A vector store saves embeddings and retrieves similar documents.
- Sentence B: The weather today is sunny and warm.
- Tại sao khác: Câu đầu nói về hệ thống tìm kiếm vector trong AI, còn câu thứ hai nói về thời tiết; hai chủ đề gần như không liên quan.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**
> Cosine similarity thường phù hợp hơn vì nó đo hướng của vector thay vì chỉ đo khoảng cách tuyệt đối. Với text embeddings, hướng vector biểu diễn ý nghĩa/ngữ cảnh quan trọng hơn độ dài vector, nên cosine similarity giúp so sánh semantic meaning ổn định hơn.

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**
> Trình bày phép tính:
> `num_chunks = ceil((doc_length - overlap) / (chunk_size - overlap))`
>
> Với `doc_length = 10000`, `chunk_size = 500`, `overlap = 50`:
> `num_chunks = ceil((10000 - 50) / (500 - 50)) = ceil(9950 / 450) = ceil(22.11) = 23`
>
> Đáp án: cần khoảng **23 chunks**.

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**
> Khi `overlap = 100`, bước nhảy còn `500 - 100 = 400`, nên `num_chunks = ceil((10000 - 100) / 400) = ceil(9900 / 400) = 25`. Số chunk tăng từ 23 lên 25 vì mỗi chunk mới tiến ít ký tự hơn; đổi lại, overlap lớn hơn giúp giữ ngữ cảnh giữa hai chunk liền nhau, giảm nguy cơ cắt mất ý quan trọng ở ranh giới chunk.

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** Vietnamese law / văn bản pháp luật Việt Nam, tập trung vào ba mảng: bảo hiểm xã hội, hôn nhân gia đình và lao động.

**Tại sao nhóm chọn domain này?**
> Nhóm chọn domain pháp luật vì đây là loại dữ liệu có cấu trúc rõ ràng theo chương, mục, điều, khoản nhưng lại khó tra cứu thủ công khi người dùng chỉ hỏi bằng ngôn ngữ tự nhiên. Các câu hỏi pháp lý thường cần retrieval chính xác, có nguồn rõ ràng và không được trả lời dựa trên suy đoán. Vì vậy domain này phù hợp để kiểm thử embedding, vector store, metadata filtering và RAG agent.

### Data Inventory

| # | Tên tài liệu | Nguồn | Số ký tự | Metadata đã gán |
|---|--------------|-------|----------|-----------------|
| 1 | `luat_bhxh_I.txt` | `data/luat_bhxh_I.txt` | 17,256 | `domain=bao_hiem_xa_hoi`, `collection=legal`, `language=vi`, `source`, `file_name` |
| 2 | `luat_bhxh_V.txt` | `data/luat_bhxh_V.txt` | 72,778 | `domain=bao_hiem_xa_hoi`, `collection=legal`, `language=vi`, `source`, `file_name` |
| 3 | `luat_hon_nhan_III.txt` | `data/luat_hon_nhan_III.txt` | 18,360 | `domain=hon_nhan_gia_dinh`, `collection=legal`, `language=vi`, `source`, `file_name` |
| 4 | `luat_hon_nhan_V.txt` | `data/luat_hon_nhan_V.txt` | 25,573 | `domain=hon_nhan_gia_dinh`, `collection=legal`, `language=vi`, `source`, `file_name` |
| 5 | `luat_lao_dong_III.txt` | `data/luat_lao_dong_III.txt` | 40,176 | `domain=lao_dong`, `collection=legal`, `language=vi`, `source`, `file_name` |

### Metadata Schema

| Trường metadata | Kiểu | Ví dụ giá trị | Tại sao hữu ích cho retrieval? |
|----------------|------|---------------|-------------------------------|
| `source` | string | `data/luat_bhxh_V.txt` | Giúp hiển thị nguồn tài liệu của chunk được retrieve và kiểm tra câu trả lời có căn cứ hay không. |
| `file_name` | string | `luat_lao_dong_III.txt` | Cho phép phân biệt các file/chương luật khác nhau khi debug hoặc export kết quả benchmark. |
| `domain` | string | `bao_hiem_xa_hoi`, `hon_nhan_gia_dinh`, `lao_dong` | Dùng để filter retrieval theo lĩnh vực pháp luật, giảm nhiễu giữa các bộ luật có thuật ngữ gần giống nhau. |
| `domain_label` | string | `Bảo hiểm xã hội` | Dùng cho UI/trace để người dùng đọc metadata dễ hơn thay vì chỉ thấy key kỹ thuật. |
| `language` | string | `vi` | Xác nhận toàn bộ corpus là tiếng Việt, hữu ích khi chọn embedding model hoặc xử lý prompt. |
| `collection` | string | `legal` | Đánh dấu nhóm dữ liệu thuộc corpus pháp luật, thuận tiện nếu sau này thêm domain khác. |
| `chunk_strategy` | string | `agentic`, `recursive`, `parent_child` | Cho phép so sánh chất lượng retrieval giữa các phương pháp chunking khác nhau trên cùng corpus. |
| `chunk_index` / `chunk_count` | integer | `12 / 80` | Giúp định vị chunk trong tài liệu gốc và kiểm tra ranh giới chunk khi phân tích kết quả. |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên tài liệu đại diện `luat_bhxh_I.txt` với `chunk_size=1000`. Văn bản này có 17,256 ký tự.

| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |
|-----------|----------|-------------|------------|-------------------|
| `luat_bhxh_I.txt` | FixedSizeChunker (`fixed_size`) | 18 | 958.7 | Medium — giữ kích thước chunk ổn định nhưng có thể cắt ngang điều/khoản. |
| `luat_bhxh_I.txt` | SentenceChunker (`by_sentences`) | 43 | 399.0 | Medium — giữ nguyên câu nhưng tạo nhiều chunk ngắn, đôi khi thiếu bối cảnh pháp lý rộng hơn. |
| `luat_bhxh_I.txt` | RecursiveChunker (`recursive`) | 19 | 906.3 | High — ưu tiên tách theo đoạn/xuống dòng nên giữ cấu trúc văn bản luật tốt hơn. |

### Strategy Của mình

**Loại:** Custom strategy — `AgenticChunker`.

**Mô tả cách hoạt động:**
> `AgenticChunker` dùng một LLM như một "legal document editor" để quyết định ranh giới chunk theo ý nghĩa pháp lý thay vì chỉ cắt theo số ký tự. Trước hết, văn bản dài được chia thành các window nhỏ hơn bằng `RecursiveChunker` để tránh prompt quá dài. Với mỗi window, LLM được yêu cầu trả về JSON gồm `title`, `summary`, `legal_topics`, `reason` và `text` cho từng chunk; nếu LLM trả lỗi hoặc JSON không parse được thì hệ thống fallback về recursive chunking. Mỗi chunk sau đó được gắn thêm metadata như `start_char`, `end_char`, `agentic_title`, `agentic_summary`, `agentic_topics` để phục vụ retrieval và debug.

**Tại sao mình chọn strategy này cho domain nhóm?**
> Văn bản pháp luật có cấu trúc theo chương, mục, điều, khoản, nhưng ranh giới ý nghĩa không phải lúc nào cũng trùng với số ký tự cố định. Một câu hỏi pháp lý thường cần đủ cả điều kiện, ngoại lệ và phạm vi áp dụng, nên chunk quá ngắn dễ thiếu bối cảnh, còn chunk quá dài dễ gây nhiễu. Agentic chunking phù hợp với domain này vì nó cho phép LLM nhận diện các đơn vị nội dung có ý nghĩa pháp lý hoàn chỉnh hơn, ví dụ một nhóm điều kiện hưởng chế độ, một quy định về mức hưởng, hoặc một quyền/nghĩa vụ cụ thể.

**Code snippet (nếu custom):**
```python
class AgenticChunker:
    def __init__(self, llm_fn=None, chunk_size=1600, max_input_chars=6000):
        self.llm_fn = llm_fn
        self.chunk_size = chunk_size
        self.max_input_chars = max_input_chars

    def chunk(self, text: str) -> list[dict]:
        windows = RecursiveChunker(chunk_size=self.max_input_chars).chunk(text)
        # For each window, ask the LLM to return JSON chunks:
        # title, summary, legal_topics, reason, text.
        # If parsing fails, fallback to RecursiveChunker.
```

### So Sánh: Strategy của mình vs Baseline

| Tài liệu | Strategy | Chunk Count | Avg Length | Retrieval Quality? |
|-----------|----------|-------------|------------|--------------------|
| `luat_bhxh_I.txt` | best baseline: RecursiveChunker (`recursive`) | 19 | 906.3 | Giữ cấu trúc đoạn/xuống dòng khá tốt, phù hợp hơn fixed-size và sentence baseline cho văn bản luật. |
| toàn bộ corpus luật | **của mình: AgenticChunker** | 213 | 1319.1 | Tốt nhất trong thử nghiệm cá nhân hiện tại: đạt 15/15 trên benchmark 15 câu nhờ chunk theo đơn vị ý nghĩa pháp lý và metadata giàu ngữ cảnh. |

### So Sánh Với Thành Viên Khác

| Thành viên | Strategy | Retrieval Score (/10) | Điểm mạnh | Điểm yếu |
|-----------|----------|----------------------|-----------|----------|
| Lưu Thiện Việt Cường | Agentic chunking | 10 / 10 (15/15) | Chunk theo ý nghĩa pháp lý, có title/summary/topics/reason để hỗ trợ retrieval và phân tích lỗi. | Tốn API hơn, phụ thuộc chất lượng JSON của LLM và cần cache/persistent index vì build chậm. |
| Nguyễn Anh Quân | Parent-child chunking | 10 / 10 (15/15 top-3 theo report) | Cân bằng giữa child chunk để retrieve chính xác và parent context để giữ bối cảnh rộng. | Cần quản lý mapping parent-child; nếu child quá ngắn vẫn có thể thiếu ý khi chỉ nhìn retrieval result. |
| Nguyễn Khánh Toàn | StructureChunker | 3.3 / 10 (5/15 nếu tính partial) | Tận dụng heading pháp lý như Chương/Mục/Điều, giữ ranh giới văn bản tốt hơn fixed-size. | Kết quả fail nhiều ở BHXH và lao động do semantic mismatch hoặc chunk chưa chứa đúng chi tiết cần trả lời. |
| Phạm Thị Linh Chi | LawChunker / Structure-aware chunking | 3.3 / 10 (5/15) | Khai thác cấu trúc luật, ưu tiên cắt theo Điều/Khoản để tránh mất ranh giới pháp lý. | Chưa ổn định trên toàn bộ 15 câu benchmark, đặc biệt khi câu hỏi cần chi tiết nằm sâu trong văn bản. |
| Phạm Trung Hiếu | Baseline tuning / baseline optimization | 2 / 10 (khoảng 2-3/15) | Thiết kế và tối ưu baseline để nhóm có mốc so sánh ban đầu. | Baseline còn phụ thuộc nhiều vào chunk size/separator, chưa đủ tốt cho câu hỏi pháp lý chi tiết. |
| Đinh Nhật Thành | Late chunking | 8.7 / 10 (13/15) | Tận dụng ngữ cảnh tài liệu trước khi embedding chunk, giữ semantic context tốt hơn chunking thường. | Cần API/model hỗ trợ late chunking và chi phí build index cao hơn baseline. |

**Strategy nào tốt nhất cho domain này? Tại sao?**
> Trong kết quả hiện tại của nhóm, agentic chunking và parent-child là hai hướng tốt nhất cho domain pháp luật. Parent-child mạnh vì cân bằng giữa chunk nhỏ để retrieve và parent context để giữ bối cảnh; agentic chunking đạt 15/15 trong benchmark của mình vì chunk được tạo theo đơn vị ý nghĩa pháp lý, có title/summary/topics hỗ trợ truy xuất. Late chunking cũng rất đáng chú ý với 13/15, cho thấy việc giữ ngữ cảnh trước khi embedding giúp cải thiện đáng kể so với các baseline thường.

---

## 4. My Approach — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi implement các phần chính trong package `src`.

### Chunking Functions

**`SentenceChunker.chunk`** — approach:
> `SentenceChunker.chunk` dùng regex để tách văn bản tại các dấu kết thúc câu như `.`, `!`, `?` theo sau bởi khoảng trắng hoặc xuống dòng. Sau khi tách, code loại bỏ các phần rỗng, strip khoảng trắng và gom tối đa `max_sentences_per_chunk` câu vào một chunk. Cách này giữ câu đầy đủ hơn fixed-size chunking, nhưng với văn bản luật tiếng Việt, một câu có thể rất dài nên chunk length đôi khi không đều.

**`RecursiveChunker.chunk` / `_split`** — approach:
> `RecursiveChunker` thử tách văn bản theo thứ tự separator từ lớn đến nhỏ: đoạn trắng, xuống dòng, dấu câu, khoảng trắng, rồi cuối cùng mới cắt cứng theo ký tự. Base case là khi đoạn hiện tại rỗng hoặc đã ngắn hơn `chunk_size`, khi đó hàm trả về đoạn đó. Nếu một phần vẫn quá dài sau khi split, `_split` tiếp tục đệ quy với separator nhỏ hơn để cố giữ ranh giới tự nhiên của văn bản.

### EmbeddingStore

**`add_documents` + `search`** — approach:
> `EmbeddingStore` ưu tiên dùng ChromaDB nếu khả dụng; nếu không thì fallback về list in-memory để tests và demo vẫn chạy. `add_documents` tạo record gồm `id`, `content`, `metadata`, `embedding`, sau đó thêm vào Chroma collection hoặc `_store`. `search` embed query, truy vấn nearest neighbors trong Chroma; với fallback in-memory thì tính dot product giữa query embedding và từng record rồi sort giảm dần theo score.

**`search_with_filter` + `delete_document`** — approach:
> `search_with_filter` áp dụng metadata filter trước khi tính/truy vấn similarity, ví dụ filter theo `domain` để tránh lấy nhầm luật khác. Với ChromaDB, filter được truyền qua `where`; với in-memory store, code lọc record bằng equality trên metadata rồi mới search. `delete_document` xóa tất cả chunks có `metadata["doc_id"]` trùng với document id cần xóa và trả về `True` nếu có ít nhất một record bị xóa.

### KnowledgeBaseAgent

**`answer`** — approach:
> `KnowledgeBaseAgent.answer` triển khai RAG theo ba bước: retrieve top-k chunks từ vector store, nối nội dung các chunks thành phần trích dẫn, rồi gọi LLM bằng prompt có câu hỏi và context. Prompt hiện yêu cầu trả lời bằng tiếng Việt, ngắn gọn, chỉ dựa trên phần trích dẫn và không nhắc đến prompt/context/chunk/retrieval. Nếu retrieved context không đủ thông tin, agent phải nói rõ rằng chưa có đủ thông tin trong dữ liệu đã truy xuất.

### Test Results

```
============================= test session starts =============================
collected 42 items

tests/test_solution.py::TestProjectStructure::test_root_main_entrypoint_exists PASSED
tests/test_solution.py::TestProjectStructure::test_src_package_exists PASSED
tests/test_solution.py::TestClassBasedInterfaces::test_chunker_classes_exist PASSED
tests/test_solution.py::TestClassBasedInterfaces::test_mock_embedder_exists PASSED
tests/test_solution.py::TestFixedSizeChunker::* PASSED
tests/test_solution.py::TestSentenceChunker::* PASSED
tests/test_solution.py::TestRecursiveChunker::* PASSED
tests/test_solution.py::TestEmbeddingStore::* PASSED
tests/test_solution.py::TestKnowledgeBaseAgent::* PASSED
tests/test_solution.py::TestComputeSimilarity::* PASSED
tests/test_solution.py::TestCompareChunkingStrategies::* PASSED
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::* PASSED
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::* PASSED

============================= 42 passed in 1.33s ==============================
```

**Số tests pass:** 42 / 42

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

| Pair | Sentence A | Sentence B | Dự đoán | Actual Score | Đúng? |
|------|-----------|-----------|---------|--------------|-------|
| 1 | Lao động nữ sinh con phải đóng bảo hiểm xã hội đủ 06 tháng trong 12 tháng trước khi sinh. | Điều kiện hưởng thai sản là người lao động nữ đã đóng BHXH từ đủ sáu tháng trong vòng một năm trước khi sinh con. | high | 0.5831 | Đúng |
| 2 | Nam từ đủ 20 tuổi và nữ từ đủ 18 tuổi được kết hôn hợp pháp. | Mức trợ cấp mai táng bằng 10 lần mức tham chiếu tại tháng người lao động chết. | low | 0.3872 | Đúng |
| 3 | Con dưới 36 tháng tuổi khi ly hôn được giao cho mẹ trực tiếp nuôi, trừ trường hợp đặc biệt. | Sau khi ly hôn, trẻ dưới ba tuổi thường được ưu tiên giao cho người mẹ chăm sóc nếu mẹ đủ điều kiện. | high | 0.4821 | Một phần |
| 4 | Người lao động được đơn phương chấm dứt hợp đồng không cần báo trước khi không được trả đủ lương. | Người sử dụng lao động phải báo trước ít nhất 45 ngày khi chấm dứt hợp đồng không xác định thời hạn. | medium | 0.6621 | Đúng |
| 5 | Tiền lương tính trợ cấp thôi việc là tiền lương bình quân của 06 tháng liền kề trước khi thôi việc. | Tài sản chung của vợ chồng gồm thu nhập do lao động và hoạt động sản xuất kinh doanh trong thời kỳ hôn nhân. | low | 0.3259 | Đúng |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**
> Kết quả bất ngờ nhất là pair 4 có score cao nhất, dù hai câu nói về hai chủ thể khác nhau: một bên là quyền của người lao động, bên còn lại là nghĩa vụ báo trước của người sử dụng lao động. Embedding vẫn xem hai câu gần nhau vì cùng xoay quanh chủ đề chấm dứt hợp đồng lao động, báo trước và quan hệ lao động. Điều này cho thấy embeddings biểu diễn tốt similarity theo chủ đề/ngữ cảnh chung, nhưng không phải lúc nào cũng phân biệt được vai trò pháp lý hoặc hướng nghĩa vụ một cách tuyệt đối.

---

## 6. Results — Cá nhân (10 điểm)

Nhóm dùng bộ benchmark mở rộng gồm **15 câu hỏi/golden answers**, chia đều cho ba domain: bảo hiểm xã hội, hôn nhân gia đình và lao động. mình chạy benchmark bằng persistent ChromaDB index của strategy `agentic`.

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| # | Domain | Query (tóm tắt) | Gold Answer (tóm tắt) |
|---|--------|------------------|------------------------|
| 1 | BHXH | Điều kiện thời gian đóng BHXH để lao động nữ hưởng thai sản? | Đóng BHXH bắt buộc đủ 06 tháng trong 12 tháng trước sinh; trường hợp dưỡng thai cần đủ 03 tháng nếu đã đóng đủ 12 tháng. |
| 2 | BHXH | Mức hưởng trợ cấp ốm đau một tháng? | Bằng 75% tiền lương làm căn cứ đóng BHXH của tháng gần nhất trước tháng nghỉ. |
| 3 | BHXH | Trợ cấp một lần khi nghỉ hưu với số năm đóng cao hơn mức tối đa? | Nam trên 35 năm, nữ trên 30 năm được trợ cấp; mỗi năm cao hơn bằng 0,5 lần mức bình quân tiền lương, một số trường hợp tính 02 lần. |
| 4 | BHXH | Điều kiện hưởng trợ cấp hưu trí xã hội? | Công dân Việt Nam từ đủ 75 tuổi, không hưởng lương hưu/trợ cấp BHXH hằng tháng và có văn bản đề nghị; có ngoại lệ cho nhóm 70-75 tuổi nghèo/cận nghèo. |
| 5 | BHXH | Mức trợ cấp mai táng khi người tham gia BHXH bắt buộc chết? | Bằng 10 lần mức tham chiếu tại tháng người lao động chết nếu đủ điều kiện luật định. |
| 6 | Hôn nhân | Độ tuổi kết hôn hợp pháp của nam và nữ? | Nam từ đủ 20 tuổi, nữ từ đủ 18 tuổi. |
| 7 | Hôn nhân | Tài sản chung của vợ chồng gồm gì? | Tài sản do vợ chồng tạo ra, thu nhập lao động/sản xuất/kinh doanh, hoa lợi/lợi tức, tài sản được thừa kế/tặng cho chung và tài sản khác thỏa thuận là chung. |
| 8 | Hôn nhân | Điều kiện nhờ mang thai hộ vì mục đích nhân đạo? | Có xác nhận người vợ không thể mang thai/sinh con, vợ chồng không có con chung, đã được tư vấn y tế/pháp lý/tâm lý và có văn bản tự nguyện. |
| 9 | Hôn nhân | Khi nào chồng bị hạn chế quyền yêu cầu ly hôn? | Chồng không có quyền yêu cầu ly hôn khi vợ đang có thai, sinh con hoặc nuôi con dưới 12 tháng tuổi. |
| 10 | Hôn nhân | Khi ly hôn, con dưới 36 tháng tuổi giao cho ai? | Giao cho mẹ trực tiếp nuôi, trừ khi mẹ không đủ điều kiện hoặc cha mẹ có thỏa thuận khác phù hợp lợi ích của con. |
| 11 | Lao động | Thời gian thử việc tối đa với công việc cần trình độ từ cao đẳng? | Không quá 60 ngày. |
| 12 | Lao động | Khi nào người lao động được đơn phương chấm dứt HĐLĐ không cần báo trước? | Khi không được bố trí đúng việc/địa điểm/điều kiện, không được trả đủ lương/đúng hạn, bị ngược đãi/quấy rối/cưỡng bức, lao động nữ mang thai phải nghỉ, đủ tuổi nghỉ hưu, hoặc NSDLĐ cung cấp thông tin không trung thực. |
| 13 | Lao động | Tiền lương làm căn cứ tính trợ cấp thôi việc/mất việc? | Tiền lương bình quân 06 tháng liền kề theo hợp đồng lao động trước khi thôi việc hoặc mất việc. |
| 14 | Lao động | NSDLĐ được tạm chuyển NLĐ làm việc khác tối đa bao nhiêu ngày/năm? | Không quá 60 ngày làm việc cộng dồn trong 01 năm; quá mức này cần người lao động đồng ý bằng văn bản. |
| 15 | Lao động | Báo trước khi NSDLĐ đơn phương chấm dứt HĐLĐ không xác định thời hạn? | Ít nhất 45 ngày, trừ một số trường hợp đặc biệt theo luật. |

### Kết Quả Của mình

**Cấu hình agentic index:**
- Strategy: `agentic`
- Chunk size: `1200`
- Persistent ChromaDB path: `chroma_indexes/agentic`
- Collection: `rag_chunks`
- Số file: 18 văn bản luật
- Số chunks: 213
- Embedding backend: `openrouter:openai/text-embedding-3-small`
- Built at: `2026-06-05T16:56:46`

| Metric | Kết quả |
|--------|---------|
| Benchmark size | 15 queries |
| Correct / relevant answers | 15 / 15 |
| Success rate | 100% |
| Top-3 relevant retrieval | 15 / 15 |
| Main strength | Chunk theo đơn vị ý nghĩa pháp lý, có metadata title/summary/topics giúp LLM nhận đủ điều kiện và ngoại lệ. |

| # | Domain | Relevant? | Agent Answer |
|---|--------|-----------|--------------|
| 1 | BHXH | Yes | Trả lời đúng điều kiện đóng 06 tháng/12 tháng và ngoại lệ dưỡng thai 03 tháng. |
| 2 | BHXH | Yes | Trả lời đúng mức 75% tiền lương làm căn cứ đóng BHXH. |
| 3 | BHXH | Yes | Trả lời đúng quy định nam trên 35 năm, nữ trên 30 năm và cách tính trợ cấp một lần. |
| 4 | BHXH | Yes | Trả lời đúng điều kiện tuổi, không hưởng lương hưu/trợ cấp hằng tháng và có văn bản đề nghị. |
| 5 | BHXH | Yes | Trả lời đúng mức mai táng bằng 10 lần mức tham chiếu. |
| 6 | Hôn nhân | Yes | Trả lời đúng nam đủ 20 tuổi, nữ đủ 18 tuổi. |
| 7 | Hôn nhân | Yes | Trả lời đúng các nhóm tài sản chung của vợ chồng. |
| 8 | Hôn nhân | Yes | Trả lời đúng các điều kiện nhờ mang thai hộ vì mục đích nhân đạo. |
| 9 | Hôn nhân | Yes | Trả lời đúng hạn chế quyền yêu cầu ly hôn của chồng khi vợ mang thai/sinh con/nuôi con dưới 12 tháng. |
| 10 | Hôn nhân | Yes | Trả lời đúng nguyên tắc giao con dưới 36 tháng cho mẹ và ngoại lệ. |
| 11 | Lao động | Yes | Trả lời đúng thời gian thử việc không quá 60 ngày. |
| 12 | Lao động | Yes | Trả lời đúng các trường hợp NLĐ được đơn phương chấm dứt không cần báo trước. |
| 13 | Lao động | Yes | Trả lời đúng tiền lương bình quân 06 tháng liền kề. |
| 14 | Lao động | Yes | Trả lời đúng giới hạn 60 ngày làm việc cộng dồn/năm và điều kiện vượt quá. |
| 15 | Lao động | Yes | Trả lời đúng thời hạn báo trước ít nhất 45 ngày. |

**Bao nhiêu queries trả về chunk relevant trong top-3?** 15 / 15

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất mình học được từ thành viên khác trong nhóm:**
> Từ các thành viên trong nhóm, mình thấy rõ mỗi chiến lược chunking giải quyết một điểm yếu khác nhau của RAG trên văn bản luật. Nguyễn Anh Quân cho thấy parent-child chunking là baseline rất mạnh vì cân bằng được retrieval chính xác và context rộng; Đinh Nhật Thành cho thấy late chunking giữ ngữ cảnh tốt hơn baseline thường với kết quả 13/15. Trong khi đó, kết quả của Nguyễn Khánh Toàn, Phạm Thị Linh Chi và Phạm Trung Hiếu giúp nhóm thấy rằng structure/baseline chunking cần được tune rất kỹ, vì score cao chưa chắc chunk đã chứa đúng điều khoản cần trả lời.

**Điều hay nhất mình học được từ nhóm khác (qua demo):**
> Qua demo với các nhóm khác, mình học được rằng việc áp dụng Hybrid Search (kết hợp Dense Vector Search với Sparse Keyword Search như BM25) là vô cùng quan trọng đối với dữ liệu văn bản pháp lý. Nhiều nhóm cải thiện điểm số vượt trội nhờ BM25 định vị chính xác số hiệu điều khoản (e.g. "Điều 35", "Điều 81") trong khi Vector Search xử lý ngữ nghĩa chung. Đồng thời, việc áp dụng cơ chế Query Rewrite để làm rõ câu hỏi trước khi truy vấn cũng là một giải pháp rất hiệu quả.

**Failure Analysis (Ex 3.5):**
* **Query thất bại:** *"Thời hạn báo trước của người sử dụng lao động khi đơn phương chấm dứt hợp đồng lao động không xác định thời hạn là bao nhiêu ngày?"* (Query 15)
* **Hiện tượng:** Khi sử dụng các baseline cơ học như `fixed_size` (size 500) hoặc `by_sentences`, câu trả lời sinh ra chỉ nêu được ý chính là "ít nhất 45 ngày" mà hoàn toàn bỏ sót các trường hợp ngoại lệ đặc thù và các trường hợp không áp dụng nghĩa vụ báo trước nằm ở cuối Điều luật.
* **Nguyên nhân:**
  * **Precision & Chunk Coherence:** Do chunking baseline cắt thô bạo theo số ký tự/số câu, các phần ngoại lệ và lưu ý quan trọng bị tách sang một chunk khác hoàn toàn.
  * **Retrieval Limit:** Chunk chứa thông tin chính đạt cosine similarity cao hơn nên được xếp lên đầu, trong khi chunk chứa ngoại lệ bị đẩy xuống dưới và vượt quá giới hạn `top_k=3` được đưa vào prompt của LLM.
* **Đề xuất cải tiến:** Sử dụng **Parent-Child Chunking** (child nhỏ để matching, parent lớn để LLM đọc trọn vẹn ngữ cảnh) hoặc chuyển sang **Article-based Chunking** để gom toàn bộ nội dung của một Điều luật thành một đơn vị thông tin đồng nhất.

**Nếu làm lại, mình sẽ thay đổi gì trong data strategy?**
> Nếu làm lại, mình sẽ chuẩn hóa metadata pháp lý chi tiết hơn ngay từ bước ingest, ví dụ thêm `law_family`, `chapter`, `article_number`, `clause_number`. Với dữ liệu luật, ranh giới tự nhiên thường là Điều/Khoản/Điểm chứ không chỉ là câu hoặc số ký tự. Kết hợp legal-section metadata với agentic chunking có thể giúp retrieval dễ trace nguồn hơn và giảm rủi ro LLM gom nhầm nhiều ý pháp lý vào cùng một chunk.

---

## Tự Đánh Giá

| Tiêu chí | Loại | Điểm tự đánh giá |
|----------|------|-------------------|
| Warm-up | Cá nhân | 5 / 5 |
| Document selection | Nhóm | 10 / 10 |
| Chunking strategy | Nhóm | 15 / 15 |
| My approach | Cá nhân | 10 / 10 |
| Similarity predictions | Cá nhân | 5 / 5 |
| Results | Cá nhân | 10 / 10 |
| Core implementation (tests) | Cá nhân | 30 / 30 |
| Demo | Nhóm | 5 / 5 |
| **Tổng** | | ** 100 / 100** |
