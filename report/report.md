# BÁO CÁO LAB DAY 19: XÂY DỰNG HỆ THỐNG GRAPHRAG VỚI TECH COMPANY CORPUS

| Thông tin | Chi tiết |
|---|---|
| **Họ và tên** | Lưu Lượng Vi Nhân |
| **MSSV** | 2A202600120 |
| **Ngày thực hiện** | 05/05/2026 |

---

## 1. Phần Nghiên Cứu – Trả lời câu hỏi lý thuyết

### 1.1. Entity Extraction: LLM phân biệt Node và Attribute như thế nào?

LLM phân biệt **thực thể (Node)** và **thuộc tính (Attribute)** dựa trên ngữ cảnh ngữ nghĩa:

- **Node (thực thể):** Là những đối tượng có danh tính độc lập, có thể tồn tại và liên kết với các thực thể khác. Ví dụ: *OpenAI*, *Sam Altman*, *GPT-4*.
- **Attribute (thuộc tính):** Là tính chất mô tả của một thực thể, không có danh tính độc lập. Ví dụ: *năm thành lập = 2015*, *số nhân viên = 3000*.

Trong bài lab này, prompt yêu cầu LLM (gpt-4o-mini) trích xuất các **bộ ba quan hệ** `(Subject, Predicate, Object)` — chỉ giữ các **named entity** (tên công ty, tên người, tên sản phẩm) làm node, bỏ qua các thuộc tính dạng số/mô tả đơn thuần.

### 1.2. Graph Construction: Tại sao Deduplication quan trọng?

Trong đồ thị tri thức, **deduplication (khử trùng lặp)** quan trọng vì:

1. **Tránh node ảo:** Nếu "OpenAI" và "Open AI" được tạo thành 2 node riêng, các query sẽ không tìm thấy đầy đủ thông tin.
2. **Tránh bùng nổ cạnh:** Cùng một quan hệ bị insert nhiều lần → graph phình to, query chậm, kết quả bị nhiễu.
3. **Đảm bảo nhất quán:** Một thực thể nên có một điểm duy nhất trong đồ thị để các multi-hop query hoạt động đúng.

Trong Neo4j, deduplication được xử lý tự động bằng lệnh `MERGE` thay vì `CREATE` — đảm bảo mỗi node/edge chỉ tồn tại một lần dù được gọi nhiều lần.

### 1.3. Query Answering: BFS trên đồ thị vs. Vector Search khác nhau thế nào?

| Tiêu chí | BFS trên đồ thị (GraphRAG) | Vector Search (Flat RAG) |
|---|---|---|
| **Cơ chế** | Duyệt các cạnh quan hệ có hướng | Tìm kiếm độ tương đồng embedding |
| **Multi-hop** | Tự nhiên (1-hop, 2-hop, n-hop) | Không hỗ trợ trực tiếp |
| **Độ chính xác** | Cao với câu hỏi suy luận phức tạp | Thấp hơn khi cần nhiều bước suy luận |
| **Ảo giác (hallucination)** | Thấp (chỉ dùng dữ liệu trong graph) | Cao hơn (context có thể thiếu thông tin) |
| **Tốc độ index** | Chậm hơn (cần extraction) | Nhanh (chỉ cần embed) |
| **Ví dụ query** | "CEO của công ty mua GitHub?" | "GitHub được mua bởi ai?" |

---

## 2. Môi trường và Công cụ

| Thành phần | Công cụ / Version |
|---|---|
| Python | 3.12.3 |
| Graph Database | Neo4j 5.x (Docker) |
| LLM – Extraction | gpt-4o-mini |
| LLM – Answering | gpt-4o |
| Flat RAG – Embedding | sentence-transformers `all-MiniLM-L6-v2` |
| Flat RAG – Vector DB | ChromaDB (in-memory) |
| Visualization | Matplotlib + NetworkX layout |
| Notebook | Jupyter Notebook |

### Cài đặt

```bash
# Start Neo4j
docker run -d --name neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/password neo4j:5

# Cài thư viện
pip install -r requirements.txt

# Chạy notebook
export OPENAI_API_KEY="sk-..."
export NEO4J_PASSWORD="password"
jupyter notebook graphrag_lab.ipynb
```

---

## 3. Mô tả Pipeline

```
Corpus (10 đoạn văn)
        │
        ▼  [gpt-4o-mini]
Entity & Relation Extraction
→ Triples: (Subject, Predicate, Object)
        │
        ▼  [Neo4j MERGE]
Knowledge Graph
→ Nodes: Entity  |  Edges: RELATION_TYPE
        │
   ┌────┴────┐
   ▼         ▼
GraphRAG   Flat RAG
(Cypher    (ChromaDB
 2-hop)    vector search)
   │         │
   └────┬────┘
        ▼  [gpt-4o]
     Answer
```

### Cypher query 2-hop BFS (core của GraphRAG):

```cypher
MATCH (start:Entity {name: $name})
OPTIONAL MATCH (start)-[*1..2]-(neighbor:Entity)
WITH [start] + collect(DISTINCT neighbor) AS all_nodes
UNWIND all_nodes AS n
MATCH (n)-[r]->(m)
WHERE m IN all_nodes
RETURN DISTINCT n.name AS subject, type(r) AS predicate, m.name AS object
LIMIT 120
```

---

## 4. Corpus

10 đoạn văn tiếng Anh về các công ty:
**OpenAI, Google, Microsoft, Apple, Meta, Amazon, NVIDIA, Tesla, Samsung, Intel**

Tổng ~1.200 từ. Mỗi đoạn chứa thông tin về: người sáng lập, CEO, sản phẩm, quan hệ đầu tư/mua lại, đối tác.

---

## 5. Kết quả Benchmark (20 câu hỏi)

> *Chạy thực tế ngày 05/05/2026 — gpt-4o-mini (entity extraction) + gpt-4o (answering)*

### 5.1. Bảng so sánh

| No | Câu hỏi | Expected | Flat RAG | GraphRAG | Flat ✓ | Graph ✓ |
|---|---|---|---|---|---|---|
| 1 | Who is the CEO of the company that acquired GitHub? | Satya Nadella | Insufficient information. | **Satya Nadella** | ✗ | ✓ |
| 2 | Which company invested in OpenAI and what AI assistant did they release? | Microsoft / Copilot | Microsoft invested in OpenAI and released Microsoft Copilot. | Microsoft invested in OpenAI and released Microsoft Copilot. | ✓ | ✓ |
| 3 | Elon Musk is CEO of Tesla. What AI company did he co-found? | OpenAI | OpenAI | OpenAI | ✓ | ✓ |
| 4 | Which company owns DeepMind and who is CEO? | Google / Sundar Pichai | Google owns DeepMind, CEO is Sundar Pichai. | Google owns DeepMind, CEO is Sundar Pichai. | ✓ | ✓ |
| 5 | Whose GPUs train OpenAI models? | NVIDIA H100/A100 | NVIDIA's GPU hardware is primarily used. | NVIDIA GPUs | ✓ | ✓ |
| 6 | What messaging app was acquired by the company that owns Instagram? | WhatsApp (Meta) | WhatsApp | WhatsApp | ✓ | ✓ |
| 7 | Who founded Google and who is the current CEO? | Page & Brin / Pichai | Larry Page and Sergey Brin; Sundar Pichai is CEO. | Sergey Brin and Larry Page; Sundar Pichai is CEO. | ✓ | ✓ |
| 8 | What cloud platform does the company that invested in OpenAI operate? | Microsoft Azure | **Microsoft Azure** | Insufficient information. | ✓ | ✗ |
| 9 | What supercomputer did Tesla build for AI training? | Dojo | Dojo supercomputer | Dojo supercomputer | ✓ | ✓ |
| 10 | Which company developed the M1 chip and who is CEO? | Apple / Tim Cook | Insufficient information. | **Apple developed M1; Tim Cook is CEO.** | ✗ | ✓ |
| 11 | What video platform is owned by the company that owns DeepMind? | YouTube (Google) | YouTube | YouTube | ✓ | ✓ |
| 12 | Which AI company released the open-source LLaMA model? | Meta | **Meta** | Insufficient information. | ✓ | ✗ |
| 13 | What parallel computing framework was created by the GPU company? | NVIDIA CUDA | CUDA | CUDA | ✓ | ✓ |
| 14 | Who is CEO of Amazon and what cloud service do they operate? | Andy Jassy / AWS | Andy Jassy; AWS | Andy Jassy; AWS | ✓ | ✓ |
| 15 | What ARM chip did the company founded by Steve Jobs create? | Apple M1 | M1 chip | M1 chip | ✓ | ✓ |
| 16 | What networking platform is owned by the company that acquired GitHub? | LinkedIn (Microsoft) | LinkedIn | LinkedIn | ✓ | ✓ |
| 17 | Which phone maker partnered with Google for Google Assistant? | Samsung | Samsung | Samsung | ✓ | ✓ |
| 18 | What voice assistant was created by the company that founded AWS? | Alexa (Amazon) | Alexa | Alexa | ✓ | ✓ |
| 19 | Who leads the company that makes Galaxy phones and supplies chips to NVIDIA? | Lee Jae-yong / Samsung | Insufficient information. | Insufficient information. | ✗ | ✗ |
| 20 | What OLED manufacturer also produces chips for NVIDIA via its foundry? | Samsung | **Samsung** | Insufficient information. | ✓ | ✗ |
| | **TỔNG** | | | | **17/20** | **16/20** |

### 5.2. Trường hợp điển hình — so sánh hai hệ thống

| # | Câu hỏi | Flat RAG | GraphRAG | Nhận xét |
|---|---|---|---|---|
| Q1 | CEO của công ty mua GitHub? | ✗ "Insufficient information" | ✓ "Satya Nadella" | Graph nối `GitHub ← ACQUIRED_BY → Microsoft → CEO_OF → Satya Nadella` qua 2-hop; Flat RAG không tìm được chunk chứa đủ cả hai sự kiện. |
| Q10 | Ai phát triển M1 chip và CEO là ai? | ✗ "Insufficient information" | ✓ "Apple / Tim Cook" | Graph kết hợp quan hệ `DEVELOPED_BY` + `CEO_OF` trong một traversal; vector search không nối được hai câu trong corpus. |
| Q8 | Cloud platform của công ty đầu tư OpenAI? | ✓ "Microsoft Azure" | ✗ "Insufficient information" | Graph thiếu cạnh `Microsoft → OPERATES → Azure` (gpt-4o-mini extraction bỏ sót); Flat RAG tìm được đoạn văn nhắc đến Azure trực tiếp. |

---

## 6. Phân tích Chi phí

> *Số liệu thực tế từ lần chạy ngày 05/05/2026*

| Phase | Model | Input tokens | Output tokens | Cost (USD) | Time |
|---|---|---|---|---|---|
| Indexing (10 docs) | gpt-4o-mini | 2,116 | 3,689 | $0.0025 | 68.4s |
| Flat RAG (20 queries) | gpt-4o | 1,995 | 123 | $0.0118 | 17.9s (avg 0.90s/q) |
| GraphRAG (20 queries) | gpt-4o | 10,864 | 333 | $0.0593 | 33.2s (avg 1.66s/q) |
| **Tổng** | | **14,975** | **4,145** | **$0.0737** | **~119s** |

### Nhận xét chi phí:

- **GraphRAG tốn hơn Flat RAG ~5× về query cost** ($0.0593 vs $0.0118): mỗi GraphRAG query cần 2 lần gọi API (entity extraction bằng gpt-4o-mini + answering bằng gpt-4o), và context từ 2-hop graph thường dài hơn context từ Flat RAG (nhiều triples hơn 5 chunks văn bản).
- **Indexing chiếm chỉ 3.4% tổng chi phí** ($0.0025 / $0.0737): extraction bằng gpt-4o-mini rất rẻ. Chi phí này là **one-time** — graph build xong không cần extraction lại, chỉ query.
- **Trade-off:** GraphRAG đắt hơn và chậm hơn (1.66s vs 0.90s/query) nhưng xử lý tốt hơn các câu hỏi multi-hop cần nối nhiều thực thể (Q1, Q10). Flat RAG nhanh và rẻ hơn, phù hợp với câu hỏi tìm kiếm trực tiếp trong văn bản. Trong corpus nhỏ (10 docs), cả hai cho accuracy tương đương (17/20 vs 16/20); với corpus lớn, lợi thế của GraphRAG sẽ rõ hơn.

---

## 7. Kết luận

### Ưu điểm của GraphRAG so với Flat RAG:
1. Xử lý tốt các câu hỏi **multi-hop** (yêu cầu 2+ bước suy luận)
2. Giảm **hallucination** vì context được lấy từ đồ thị có cấu trúc
3. **Truy xuất có định hướng** (theo quan hệ) thay vì chỉ dựa vào độ tương đồng từ ngữ

### Nhược điểm:
1. Chi phí **indexing cao hơn** (cần LLM extraction)
2. **Thời gian build graph** lâu hơn setup Flat RAG
3. Phụ thuộc vào **chất lượng extraction** – nếu LLM trích xuất sai thì graph sai

### Khi nào nên dùng GraphRAG?
- Dữ liệu có **nhiều mối quan hệ phức tạp** (tri thức doanh nghiệp, y tế, pháp lý)
- Câu hỏi yêu cầu **suy luận nhiều bước**
- Độ chính xác quan trọng hơn tốc độ

---

## 8. Ảnh chụp màn hình

*(Đính kèm khi nộp)*

- [ ] `knowledge_graph.png` – Knowledge graph từ Matplotlib
- [ ] Ảnh chụp Neo4j Browser (`MATCH (n)-[r]->(m) RETURN n,r,m LIMIT 150`)
- [ ] Output benchmark 20 câu hỏi
- [ ] Biểu đồ `cost_analysis.png`
