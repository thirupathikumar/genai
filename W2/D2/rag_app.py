"""
Multi-PDF RAG Application using LangChain, Streamlit, and FAISS.
Run with: streamlit run rag_app.py
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import openai
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain_community")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
DEFAULT_TOP_K = 5
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"


# ---------------------------------------------------------------------------
# 1. Session State Management
# ---------------------------------------------------------------------------
def initialize_session_state() -> None:
    """Initialize all required Streamlit session state variables."""
    defaults: Dict[str, Any] = {
        "vector_store": None,
        "indexed": False,
        "uploaded_files_info": [],
        "stats": {
            "num_pdfs": 0,
            "total_pages": 0,
            "total_chunks_created": 0,
            "total_chunks_indexed": 0,
            "empty_pages_skipped": 0,
            "duplicate_files_skipped": 0,
        },
        "indexing_warnings": [],
        "last_result": None,
        "indexed_collection_signature": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ---------------------------------------------------------------------------
# 2. Environment Variable & API Key Loading
# ---------------------------------------------------------------------------
def load_environment_variables() -> Tuple[bool, Optional[Path]]:
    """
    Search for a .env file in the current directory and up to 3 parent
    directories. Load it using python-dotenv and verify OPENAI_API_KEY.

    Returns:
        (is_key_present, env_path_found)
    """
    start_dir = Path.cwd().resolve()
    env_path_found: Optional[Path] = None

    # Check current directory + up to 3 parent directory levels
    search_dirs = [start_dir] + list(start_dir.parents)[:3]
    for directory in search_dirs:
        candidate = directory / ".env"
        if candidate.is_file():
            load_dotenv(dotenv_path=candidate, override=False)
            env_path_found = candidate
            break

    # Fallback check in case OPENAI_API_KEY is already set in system env
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    return bool(api_key), env_path_found


def _validate_api_key_ready() -> bool:
    """Validate that OPENAI_API_KEY is set without ever printing its value."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your_openai_api_key":
        st.error(
            "OpenAI API key is missing or still set to the placeholder value. "
            "Please add a valid `OPENAI_API_KEY` to your `.env` file "
            "(checked in the current directory and up to 3 parent directories)."
        )
        return False
    return True


def _compute_collection_signature(uploaded_files: List[Any]) -> str:
    """Create a lightweight deterministic hash for the current upload set."""
    hasher = hashlib.sha256()
    for f in sorted(uploaded_files, key=lambda x: (x.name, x.size)):
        hasher.update(f.name.encode("utf-8"))
        hasher.update(str(f.size).encode("utf-8"))
    return hasher.hexdigest()


# ---------------------------------------------------------------------------
# 3. Uploaded PDF Validation & Processing
# ---------------------------------------------------------------------------
def process_uploaded_pdfs(
    uploaded_files: List[Any],
) -> Tuple[List[Document], Dict[str, int], List[str], List[Dict[str, Any]]]:
    """
    Validate, deduplicate, and extract text from multiple uploaded PDF files.

    Handles:
    - Duplicate uploads (by content SHA-256 hash)
    - Empty files
    - Corrupted PDFs
    - Password-protected PDFs
    - Empty / scanned pages (adds OCR guidance warning)

    Returns:
        (all_documents, stats_dict, warnings_list, file_info_list)
    """
    all_documents: List[Document] = []
    warnings: List[str] = []
    file_info_list: List[Dict[str, Any]] = []
    seen_hashes: set[str] = set()

    total_pages = 0
    empty_pages_skipped = 0
    duplicate_files_skipped = 0
    processed_pdf_count = 0

    for uploaded_file in uploaded_files:
        filename = uploaded_file.name
        try:
            file_bytes = uploaded_file.getvalue()
        except Exception as exc:
            warnings.append(f"**{filename}**: Could not read uploaded file ({exc}).")
            continue

        # Handle empty upload
        if not file_bytes or len(file_bytes) == 0:
            warnings.append(f"**{filename}**: File is empty (0 bytes) and was skipped.")
            continue

        # Handle duplicate uploads (same exact bytes)
        file_hash = hashlib.sha256(file_bytes).hexdigest()
        if file_hash in seen_hashes:
            duplicate_files_skipped += 1
            warnings.append(
                f"**{filename}**: Duplicate file content detected and skipped."
            )
            continue
        seen_hashes.add(file_hash)

        # Write to a temporary file safely on Windows (delete=False then remove in finally)
        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(file_bytes)
                tmp_path = tmp_file.name

            docs, page_count, empty_count, file_warnings = extract_pdf_documents(
                file_path=tmp_path, original_filename=filename
            )
            warnings.extend(file_warnings)
            total_pages += page_count
            empty_pages_skipped += empty_count

            if docs:
                all_documents.extend(docs)
                processed_pdf_count += 1
                file_info_list.append(
                    {
                        "name": filename,
                        "pages_extracted": len(docs),
                        "total_pages": page_count,
                        "size_kb": round(len(file_bytes) / 1024, 1),
                    }
                )
            else:
                warnings.append(
                    f"**{filename}**: No extractable text found. "
                    "If this is a scanned PDF (image-based), OCR preprocessing "
                    "(e.g., Tesseract or Azure Document Intelligence) is required."
                )

        except Exception as exc:
            warnings.append(f"**{filename}**: Unexpected error while processing ({exc}).")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    stats = {
        "num_pdfs": processed_pdf_count,
        "total_pages": total_pages,
        "total_chunks_created": 0,
        "total_chunks_indexed": 0,
        "empty_pages_skipped": empty_pages_skipped,
        "duplicate_files_skipped": duplicate_files_skipped,
    }
    return all_documents, stats, warnings, file_info_list


# ---------------------------------------------------------------------------
# 4. PDF Text Extraction (PyPDFLoader + Metadata Preservation)
# ---------------------------------------------------------------------------
def extract_pdf_documents(
    file_path: str, original_filename: str
) -> Tuple[List[Document], int, int, List[str]]:
    """
    Extract text and preserve metadata from a single PDF using PyPDFLoader.

    Ensures:
    - source_file matches the original uploaded filename (not temp path).
    - page_number is human-readable and 1-based (page + 1).
    """
    warnings: List[str] = []
    valid_docs: List[Document] = []
    empty_pages = 0

    # Pre-check PDF integrity and password protection using pypdf
    try:
        reader = PdfReader(file_path)
        if reader.is_encrypted:
            warnings.append(
                f"**{original_filename}**: PDF is password-protected and was skipped."
            )
            return [], 0, 0, warnings
        total_pages = len(reader.pages)
        if total_pages == 0:
            warnings.append(f"**{original_filename}**: PDF contains 0 pages.")
            return [], 0, 0, warnings
    except PdfReadError as exc:
        warnings.append(
            f"**{original_filename}**: Corrupted or unreadable PDF ({exc})."
        )
        return [], 0, 0, warnings

    # Extract text with LangChain's PyPDFLoader
    try:
        loader = PyPDFLoader(file_path)
        raw_docs = loader.load()
    except Exception as exc:
        warnings.append(
            f"**{original_filename}**: PyPDFLoader failed to extract text ({exc})."
        )
        return [], total_pages, 0, warnings

    for doc in raw_docs:
        cleaned_text = (doc.page_content or "").strip()
        zero_based_page = int(doc.metadata.get("page", 0))
        one_based_page = zero_based_page + 1

        if not cleaned_text:
            empty_pages += 1
            continue

        # Preserve original metadata with clean, reliable keys
        doc.metadata["source_file"] = original_filename
        doc.metadata["source"] = original_filename
        doc.metadata["page"] = zero_based_page
        doc.metadata["page_number"] = one_based_page
        doc.page_content = cleaned_text
        valid_docs.append(doc)

    if empty_pages > 0:
        warnings.append(
            f"**{original_filename}**: {empty_pages} page(s) contained no extractable "
            "text (possibly blank or scanned images requiring OCR)."
        )

    return valid_docs, total_pages, empty_pages, warnings


# ---------------------------------------------------------------------------
# 5. Document Chunking
# ---------------------------------------------------------------------------
def split_documents_into_chunks(
    documents: List[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """
    Split extracted PDF pages into overlapping chunks while preserving
    source_file and 1-based page_number metadata on every chunk.
    """
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    # Assign unique chunk index for traceability
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx + 1

    return chunks


# ---------------------------------------------------------------------------
# 6. Single FAISS Vector Store Generation
# ---------------------------------------------------------------------------
def generate_vector_store(chunks: List[Document]) -> FAISS:
    """
    Generate OpenAI embeddings for all chunks across all PDFs and store them
    inside ONE unified FAISS vector database.
    """
    if not chunks:
        raise ValueError("Cannot build a vector store from an empty chunk list.")

    try:
        embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
        vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)
        return vector_store
    except openai.AuthenticationError as exc:
        raise RuntimeError(
            "OpenAI authentication failed. Check that your OPENAI_API_KEY is valid."
        ) from exc
    except openai.RateLimitError as exc:
        raise RuntimeError(
            "OpenAI rate limit or quota exceeded during embedding generation. "
            "Wait a moment and try again, or verify your billing quota."
        ) from exc
    except openai.APIConnectionError as exc:
        raise RuntimeError(
            "Network error while connecting to OpenAI embeddings API. "
            "Check your internet connection and try again."
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to generate embeddings / FAISS index: {exc}") from exc


# ---------------------------------------------------------------------------
# 7. Retrieval Across All Uploaded PDFs
# ---------------------------------------------------------------------------
def retrieve_relevant_chunks(
    vector_store: FAISS, query: str, k: int = DEFAULT_TOP_K
) -> List[Document]:
    """Perform similarity search across the single FAISS vector store."""
    if not query.strip():
        return []
    return vector_store.similarity_search(query=query, k=k)


def _format_context(chunks: List[Document]) -> str:
    """Format retrieved chunks with explicit metadata tags for LLM grounding."""
    blocks: List[str] = []
    for idx, doc in enumerate(chunks, start=1):
        source = doc.metadata.get("source_file", "Unknown_File.pdf")
        page = doc.metadata.get("page_number", "?")
        blocks.append(
            f"[Chunk {idx} | Source: {source} | Page: {page}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(blocks)


# ---------------------------------------------------------------------------
# 8. RAG Answer Chain (LangChain LCEL)
# ---------------------------------------------------------------------------
def build_rag_chain(model_name: str = CHAT_MODEL):
    """Build a LangChain LCEL chain for strictly grounded Q&A."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a precise research assistant analyzing multiple PDF documents.\n"
                "Rules you must strictly follow:\n"
                "1. Answer ONLY using the provided context chunks.\n"
                "2. Do NOT fabricate facts, numbers, filenames, or page numbers.\n"
                "3. If the context does not contain enough information to answer, state clearly: "
                "\"The uploaded documents do not contain enough information to answer this question.\"\n"
                "4. If the documents contain conflicting values or statements on the same fact, "
                "DO NOT silently pick one value or invent a reconciliation. Explicitly note that "
                "the uploaded documents contain conflicting information and report each claim "
                "alongside its Source and Page from the context header.\n"
                "5. Keep the answer clear, concise, and factual.",
            ),
            (
                "human",
                "Context from uploaded PDFs:\n\n{context}\n\n"
                "Question: {question}\n\n"
                "Provide your grounded answer:",
            ),
        ]
    )
    llm = ChatOpenAI(model=model_name, temperature=0)
    return prompt | llm | StrOutputParser()


# ---------------------------------------------------------------------------
# 9. Contradiction Detection Chain
# ---------------------------------------------------------------------------
def detect_contradictions(
    question: str, chunks: List[Document], model_name: str = CHAT_MODEL
) -> Dict[str, Any]:
    """
    Analyze retrieved chunks to identify genuine contradictions vs. incomplete
    information or agreement. Returns a structured dictionary.
    """
    default_result: Dict[str, Any] = {
        "has_contradiction": False,
        "status": "none",  # "conflict" | "incomplete" | "consistent" | "none"
        "summary": "",
        "conflicts": [],
    }
    if len(chunks) < 2:
        return default_result

    context = _format_context(chunks)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an auditing assistant that checks retrieved PDF excerpts for "
                "contradictory claims relevant to the user's question.\n"
                "Carefully distinguish between:\n"
                "- \"conflict\": Two or more excerpts make directly incompatible factual claims "
                "about the same entity, metric, date, or rule (e.g., revenue is $50M vs $65M).\n"
                "- \"incomplete\": One excerpt mentions something that another omits, or there is "
                "not enough evidence to establish a contradiction.\n"
                "- \"consistent\": Excerpts agree or discuss distinct, non-conflicting aspects.\n\n"
                "Never invent a reconciliation. Copy source_file and page_number EXACTLY from "
                "the [Chunk X | Source: ... | Page: ...] headers.\n\n"
                "Respond ONLY with valid JSON matching this schema:\n"
                "{{\n"
                '  "has_contradiction": true or false,\n'
                '  "status": "conflict" | "incomplete" | "consistent",\n'
                '  "summary": "Brief neutral explanation of findings.",\n'
                '  "conflicts": [\n'
                "    {{\n"
                '      "metric_or_topic": "What is disputed",\n'
                '      "source_file": "exact filename.pdf",\n'
                '      "page_number": 1,\n'
                '      "reported_claim": "Exact value or claim reported in this source"\n'
                "    }}\n"
                "  ]\n"
                "}}",
            ),
            (
                "human",
                "Question: {question}\n\n"
                "Retrieved Excerpts:\n\n{context}\n\n"
                "Return JSON only:",
            ),
        ]
    )

    llm = ChatOpenAI(model=model_name, temperature=0)
    chain = prompt | llm | StrOutputParser()

    try:
        raw_output = chain.invoke({"question": question, "context": context}).strip()
        # Strip optional markdown code fences if returned
        if raw_output.startswith("```"):
            lines = raw_output.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            raw_output = "\n".join(lines).strip()

        parsed = json.loads(raw_output)
        if not isinstance(parsed, dict):
            return default_result
        return {
            "has_contradiction": bool(parsed.get("has_contradiction", False)),
            "status": str(parsed.get("status", "consistent")),
            "summary": str(parsed.get("summary", "")),
            "conflicts": parsed.get("conflicts", [])
            if isinstance(parsed.get("conflicts"), list)
            else [],
        }
    except Exception:
        # Gracefully fall back without breaking Q&A flow
        return {
            "has_contradiction": False,
            "status": "incomplete",
            "summary": "Automated contradiction check could not be completed for this query.",
            "conflicts": [],
        }


# ---------------------------------------------------------------------------
# 10. Question Answering Orchestrator
# ---------------------------------------------------------------------------
def generate_answer(
    vector_store: FAISS, question: str, k: int = DEFAULT_TOP_K
) -> Dict[str, Any]:
    """
    Retrieve relevant chunks from FAISS, generate a grounded answer via
    ChatOpenAI, and run contradiction detection on the retrieved evidence.
    """
    retrieved_chunks = retrieve_relevant_chunks(vector_store, question, k=k)
    if not retrieved_chunks:
        return {
            "question": question,
            "answer": (
                "The uploaded documents do not contain enough information "
                "to answer this question."
            ),
            "sources": [],
            "contradiction": {
                "has_contradiction": False,
                "status": "none",
                "summary": "",
                "conflicts": [],
            },
        }

    context = _format_context(retrieved_chunks)
    rag_chain = build_rag_chain()

    try:
        answer_text = rag_chain.invoke({"context": context, "question": question})
        contradiction_info = detect_contradictions(question, retrieved_chunks)
    except openai.AuthenticationError as exc:
        raise RuntimeError(
            "OpenAI authentication failed. Check that your OPENAI_API_KEY is valid."
        ) from exc
    except openai.RateLimitError as exc:
        raise RuntimeError(
            "OpenAI rate limit exceeded while generating the answer. "
            "Please wait briefly and try again."
        ) from exc
    except openai.APIConnectionError as exc:
        raise RuntimeError(
            "Network error while contacting OpenAI API. Check your connection."
        ) from exc

    return {
        "question": question,
        "answer": answer_text,
        "sources": retrieved_chunks,
        "contradiction": contradiction_info,
    }


# ---------------------------------------------------------------------------
# 11. Source Attribution Renderer
# ---------------------------------------------------------------------------
def display_sources(sources: List[Document]) -> None:
    """
    Display verified source filenames, 1-based page numbers, and verbatim
    supporting excerpts sourced strictly from Document metadata.
    """
    st.subheader("Sources & Supporting Excerpts")
    if not sources:
        st.info("No supporting chunks were retrieved.")
        return

    # Deduplicated citation list in retrieval order
    seen_pairs: set[Tuple[str, int]] = set()
    citations: List[str] = []
    for doc in sources:
        filename = doc.metadata.get("source_file", "Unknown_File.pdf")
        page_num = int(doc.metadata.get("page_number", 0))
        if (filename, page_num) not in seen_pairs:
            seen_pairs.add((filename, page_num))
            citations.append(f"**{filename}** — Page {page_num}")

    for idx, cite in enumerate(citations, start=1):
        st.markdown(f"{idx}. {cite}")

    st.markdown("#### Retrieved Verbatim Excerpts")
    for idx, doc in enumerate(sources, start=1):
        filename = doc.metadata.get("source_file", "Unknown_File.pdf")
        page_num = int(doc.metadata.get("page_number", 0))
        with st.expander(f"Excerpt {idx}: {filename} — Page {page_num}", expanded=(idx == 1)):
            st.write(doc.page_content)


# ---------------------------------------------------------------------------
# 12. Streamlit Main Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    """Render the Streamlit Multi-PDF RAG Application."""
    st.set_page_config(
        page_title="Multi-PDF RAG Assistant",
        page_icon="📚",
        layout="wide",
    )

    initialize_session_state()
    api_key_ready, env_path = load_environment_variables()

    # ----------------------------- SIDEBAR ---------------------------------
    with st.sidebar:
        st.title("📚 Multi-PDF RAG")
        st.caption("LangChain • FAISS • OpenAI")

        if api_key_ready:
            source_note = f"`{env_path.name}`" if env_path else "environment"
            st.success(f"OpenAI API key loaded from {source_note}.")
        else:
            st.warning(
                "OPENAI_API_KEY not found. Add it to `.env` in this folder "
                "or up to 3 parent directories."
            )

        st.divider()

        uploaded_files = st.file_uploader(
            "Upload PDF Documents",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more PDF files to index into a single FAISS database.",
        )

        if uploaded_files:
            current_sig = _compute_collection_signature(uploaded_files)
            st.markdown(f"**Uploaded files ({len(uploaded_files)}):**")
            for f in uploaded_files:
                st.markdown(f"- `{f.name}` ({round(f.size / 1024, 1)} KB)")

            if (
                st.session_state["indexed"]
                and st.session_state["indexed_collection_signature"] != current_sig
            ):
                st.info(
                    "Your uploaded file list has changed. Click **Index Documents** "
                    "to rebuild the vector database."
                )

        top_k = st.slider(
            "Chunks to Retrieve (k)",
            min_value=1,
            max_value=15,
            value=DEFAULT_TOP_K,
            help=(
                "Controls how many chunks FAISS returns per question. "
                "Increase k for cross-document synthesis."
            ),
        )

        index_clicked = st.button(
            "Index Documents",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        )

        if index_clicked and uploaded_files:
            if not _validate_api_key_ready():
                st.stop()

            progress_bar = st.progress(0, text="Starting PDF processing...")
            try:
                # Step 1: Extract text & metadata
                progress_bar.progress(20, text="Extracting text from PDFs...")
                documents, stats, warnings, file_info = process_uploaded_pdfs(
                    uploaded_files
                )

                if not documents:
                    progress_bar.empty()
                    st.session_state["indexing_warnings"] = warnings
                    st.error("No extractable text was found in the uploaded PDFs.")
                else:
                    # Step 2: Split into chunks
                    progress_bar.progress(50, text="Splitting documents into chunks...")
                    chunks = split_documents_into_chunks(
                        documents,
                        chunk_size=CHUNK_SIZE,
                        chunk_overlap=CHUNK_OVERLAP,
                    )
                    stats["total_chunks_created"] = len(chunks)

                    # Step 3: Embed & store in ONE FAISS index
                    progress_bar.progress(
                        75, text="Generating embeddings & building FAISS index..."
                    )
                    vector_store = generate_vector_store(chunks)
                    stats["total_chunks_indexed"] = vector_store.index.ntotal

                    # Save to session state
                    st.session_state["vector_store"] = vector_store
                    st.session_state["indexed"] = True
                    st.session_state["stats"] = stats
                    st.session_state["uploaded_files_info"] = file_info
                    st.session_state["indexing_warnings"] = warnings
                    st.session_state["last_result"] = None
                    st.session_state["indexed_collection_signature"] = (
                        _compute_collection_signature(uploaded_files)
                    )

                    progress_bar.progress(100, text="Indexing complete!")
                    st.success(
                        f"Indexed **{stats['total_chunks_indexed']}** chunks "
                        f"into one FAISS database."
                    )
            except Exception as exc:
                progress_bar.empty()
                st.error(f"Indexing failed: {exc}")

        # Display Indexing Statistics
        if st.session_state["indexed"]:
            st.divider()
            st.subheader("Indexing Statistics")
            stats = st.session_state["stats"]
            col1, col2 = st.columns(2)
            col1.metric("PDFs Processed", stats["num_pdfs"])
            col2.metric("Pages Extracted", stats["total_pages"])
            col3, col4 = st.columns(2)
            col3.metric("Chunks Created", stats["total_chunks_created"])
            col4.metric("Chunks Indexed", stats["total_chunks_indexed"])

            if stats.get("empty_pages_skipped", 0) > 0:
                st.caption(f"Empty/scanned pages skipped: {stats['empty_pages_skipped']}")
            if stats.get("duplicate_files_skipped", 0) > 0:
                st.caption(f"Duplicate files skipped: {stats['duplicate_files_skipped']}")

        # Display any file-level warnings
        if st.session_state["indexing_warnings"]:
            with st.expander("Processing Warnings", expanded=False):
                for warning in st.session_state["indexing_warnings"]:
                    st.warning(warning)

    # ---------------------------- MAIN AREA --------------------------------
    st.title("Multi-PDF Question Answering & Contradiction Detector")
    st.write(
        "Upload multiple PDFs in the sidebar, index them into a single FAISS vector "
        "database, and ask grounded questions with exact source attribution."
    )

    if not st.session_state["indexed"] or st.session_state["vector_store"] is None:
        st.info(
            "👈 Upload one or more PDF files in the sidebar and click "
            "**Index Documents** to get started."
        )
        return

    with st.form(key="qa_form", clear_on_submit=False):
        question = st.text_input(
            "Ask a question across all uploaded PDFs:",
            placeholder="e.g., What is the company's annual revenue across the reports?",
        )
        ask_clicked = st.form_submit_button("Ask Question", type="primary")

    if ask_clicked:
        if not question.strip():
            st.warning("Please enter a question first.")
        elif not _validate_api_key_ready():
            st.stop()
        else:
            with st.spinner("Searching FAISS index and verifying sources..."):
                try:
                    result = generate_answer(
                        vector_store=st.session_state["vector_store"],
                        question=question.strip(),
                        k=top_k,
                    )
                    st.session_state["last_result"] = result
                except Exception as exc:
                    st.error(f"Error answering question: {exc}")

    # Render latest result
    result = st.session_state.get("last_result")
    if result:
        st.divider()
        st.markdown(f"**Question:** {result['question']}")

        # Contradiction Alert Section
        contradiction = result.get("contradiction", {})
        if contradiction.get("has_contradiction"):
            st.error(
                "⚠️ **The uploaded documents contain conflicting information.** "
                "No single value was selected arbitrarily."
            )
            if contradiction.get("summary"):
                st.write(contradiction["summary"])

            conflicts = contradiction.get("conflicts", [])
            if conflicts:
                table_rows = [
                    {
                        "Source": f"{c.get('source_file', 'Unknown')}, Page {c.get('page_number', '?')}",
                        "Metric / Topic": c.get("metric_or_topic", "N/A"),
                        "Reported Claim": c.get("reported_claim", "N/A"),
                    }
                    for c in conflicts
                ]
                st.table(table_rows)
        elif contradiction.get("status") == "incomplete" and contradiction.get("summary"):
            st.info(f"ℹ️ **Evidence Check:** {contradiction['summary']}")

        # Answer Section
        st.subheader("Answer")
        st.write(result["answer"])

        # Sources Section
        st.divider()
        display_sources(result["sources"])


if __name__ == "__main__":
    main()