Phase 1: Document Ingestion & Indexing (runs when clicking Index Documents)
Upload Multiple PDFs: The user uploads one or more PDF files in Streamlit (st.file_uploader with accept_multiple_files=True).

Per-File Validation & Deduplication: For each uploaded file, the app checks for:

Empty files (0 bytes).

Duplicate files (via SHA-256 content hash).

Corrupted/unreadable PDFs and password-protected PDFs (via PdfReader).

Write Temp File & Extract Pages (extract_pdf_documents): Each valid PDF is written to a Windows-safe temporary file and loaded with PyPDFLoader. For every non-empty page, the app creates a LangChain Document with:

Original filename stored in source_file (replacing the temp filename).

Human-readable 1-based page number stored in page_number (page + 1).

Blank or scanned/image-only pages are skipped with an OCR warning.

Repeat for All Uploaded PDFs (process_uploaded_pdfs): Steps 2–3 repeat across every uploaded file, collecting all extracted page Document objects into one combined list (all_documents) while keeping each page's metadata intact.

Chunking (split_documents_into_chunks): RecursiveCharacterTextSplitter (chunk_size=1000, chunk_overlap=200) splits the combined list into overlapping chunks. Every chunk automatically inherits its parent page's source_file and page_number metadata, plus a sequential chunk_id.

Embedding Generation & Single FAISS Store (generate_vector_store): OpenAIEmbeddings (text-embedding-3-small) embeds all chunks together in one batch and stores them in one unified FAISS vector database (linked to a docstore holding each chunk's text and metadata).

Save Index in Session State: The FAISS vector store, indexing statistics (PDFs processed, pages extracted, chunks created/indexed), and warnings are stored in st.session_state so they persist across Streamlit reruns.

Phase 2: Question Answering & Verification (runs when clicking Ask Question)
Validate & Retrieve Chunks (retrieve_relevant_chunks): The app validates the question and OPENAI_API_KEY, then runs vector_store.similarity_search(query, k=top_k) across the single FAISS index to retrieve the top k matching Document chunks with their metadata intact.

Format Context (_format_context): Each retrieved chunk is labeled with [Chunk X | Source: filename | Page: N] so the LLM can trace every excerpt back to its exact origin.

Generate Grounded Answer (build_rag_chain): ChatOpenAI (gpt-4o-mini, temperature=0) answers strictly from the retrieved context. If evidence is missing, it explicitly states there isn't enough information rather than hallucinating.

Contradiction Detection (detect_contradictions): A second ChatOpenAI call audits the same retrieved chunks (if 2 or more chunks exist) and returns structured JSON classifying them as:

conflict: Two or more excerpts make directly incompatible claims about the same fact or metric.

incomplete: One document contains details another omits, or evidence is insufficient to confirm a contradiction.

consistent: Excerpts agree or discuss distinct, non-conflicting details.

Store Result in Session State: The question, generated answer, retrieved Document chunks, and contradiction check output are saved in st.session_state["last_result"].

Render Output & Verified Sources (display_sources): Streamlit displays:

A contradiction warning banner and side-by-side comparison table (when conflict is detected) or an info note (when incomplete).

The grounded answer.

Deduplicated source citations and expandable verbatim excerpts read directly from chunk metadata—never from LLM assumptions.

************************************************************************************************************************
# 🚀 Building a Multi-PDF RAG Application using LangChain

I built a Multi-PDF RAG application using **Python, LangChain, Streamlit, OpenAI Embeddings and FAISS**.

The objective is to upload multiple PDFs, index them into a single vector database, ask questions across all documents, and get answers with accurate source references.

### Phase 1: Document Ingestion & Indexing

Triggered when clicking **Index Documents**.

1. **Multiple PDF Upload:** Upload multiple PDFs simultaneously using Streamlit.
2. **Validation:** Check empty files, duplicates (SHA-256), corrupted and password-protected PDFs.
3. **Text Extraction:** Use `PyPDFLoader` to extract text page by page.
4. **Metadata Preservation:** Maintain original filename and page number for every document.
5. **Chunking:** Use `RecursiveCharacterTextSplitter` (chunk size: 1000, overlap: 200).
6. **Embeddings:** Generate embeddings using `text-embedding-3-small`.
7. **Vector Database:** Store all document chunks in one unified FAISS database.
8. **Session State:** Store the vector database and indexing statistics in `st.session_state`.

### Phase 2: Question Answering & Verification

Triggered when clicking **Ask Question**.

1. **Retrieval:** Search the FAISS database using similarity search to retrieve relevant chunks across all PDFs.
2. **Context Preparation:** Include chunk ID, filename and page number in the retrieved context.
3. **Answer Generation:** Use LangChain `ChatOpenAI` (gpt-4o-mini, temperature=0) to generate grounded answers.
4. **Contradiction Detection:** Identify conflicting, incomplete or consistent information across retrieved documents.
5. **Source Attribution:** Display the original PDF filename, page number and supporting text for every answer.

### Overall Workflow

```text
Multiple PDF Upload
        |
        v
Text Extraction & Validation
        |
        v
Chunking + Metadata
        |
        v
OpenAI Embeddings
        |
        v
Single FAISS Vector DB
        |
        v
User Question
        |
        v
Similarity Search
        |
        v
LLM Answer + Contradiction Check
        |
        v
Answer with Verified Sources
```

### Key Learnings

- Multi-document RAG architecture.
- Chunking and metadata preservation.
- Embeddings and FAISS vector search.
- Grounded LLM responses.
- Source traceability.
- Contradiction detection.

**My key takeaway:** A good RAG application should not just generate answers. It should also explain where the information came from and identify when different documents disagree.

#RAG #LangChain #GenerativeAI #FAISS #Streamlit #Python #AIEngineering

************************************************************************************************************************

************************************************************************************************************************

