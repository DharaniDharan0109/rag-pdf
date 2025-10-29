"""
RAG pipeline single-file example (updated for Weaviate / OpenAI v1.0+)
- Extract text, images (OCR), and tables from a PDF
- Chunk and embed content with OpenAI embeddings
- Store vectors in Weaviate with metadata
- Retrieve top-k passages from Weaviate and answer using OpenAI LLM

Required env vars (in your .env or environment):
    OPENAI_API_KEY
    WEAVIATE_URL (e.g., http://localhost:8080 for local, or cloud URL)
    WEAVIATE_API_KEY (optional, only if using Weaviate Cloud)

Optional:
    OPENAI_EMBED_MODEL, OPENAI_CHAT_MODEL, CHUNK_SIZE, CHUNK_OVERLAP
    WEAVIATE_CLASS_NAME (default: PDFDocument)
"""

import os
import uuid
import time
import io
from typing import List, Dict, Any

import fitz  # PyMuPDF
from PIL import Image
import pytesseract

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI
import weaviate
from weaviate.classes.config import Configure, Property, DataType
from weaviate.classes.query import MetadataQuery

# Optional table extraction
try:
    import camelot
    _HAS_CAMELOT = True
except Exception:
    _HAS_CAMELOT = False

# ---------
# Configuration (read from ENV)
# ---------
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
WEAVIATE_URL = os.environ.get("WEAVIATE_URL", "http://localhost:8080")
WEAVIATE_API_KEY = os.environ.get("WEAVIATE_API_KEY")  # Optional for cloud
WEAVIATE_CLASS_NAME = os.environ.get("WEAVIATE_CLASS_NAME", "PDFDocument")

EMBED_MODEL = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-small")
LLM_MODEL = os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o")
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", 100))

if not OPENAI_API_KEY:
    raise RuntimeError("Please set OPENAI_API_KEY environment variable")

# Initialize OpenAI client (v1.0+)
client = OpenAI(api_key=OPENAI_API_KEY)

# Initialize Weaviate client
def get_weaviate_client():
    """Initialize Weaviate client based on configuration."""
    if WEAVIATE_API_KEY:
        # Weaviate Cloud Services (WCS) connection
        weaviate_client = weaviate.connect_to_weaviate_cloud(
        cluster_url=WEAVIATE_URL,
        auth_credentials=weaviate.auth.AuthApiKey(WEAVIATE_API_KEY)
    )
    return weaviate_client

# ---------
# Utilities
# ---------
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks."""
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
        if start >= text_len:
            break
    return chunks


# ---------
# PDF extraction
# ---------
def extract_pdf_components(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Return list of documents with structure:
      {"type": "text"|"image"|"table", "page": int, "text": str, "meta": {...}}
    """
    docs = []
    doc = fitz.open(pdf_path)

    for page_no in range(len(doc)):
        page = doc.load_page(page_no)

        # 1) Extract page text
        page_text = page.get_text("text") or ""
        if page_text.strip():
            docs.append({"type": "text", "page": page_no + 1, "text": page_text, "meta": {}})

        # 2) Extract images embedded in PDF and run OCR
        image_list = page.get_images(full=True)
        for img_index, img in enumerate(image_list):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            try:
                img_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                ocr_text = pytesseract.image_to_string(img_pil)
            except Exception:
                ocr_text = ""
            docs.append({
                "type": "image",
                "page": page_no + 1,
                "text": ocr_text.strip(),
                "meta": {"image_index": img_index}
            })

        # 3) Try to extract tables (camelot) if available
        if _HAS_CAMELOT:
            try:
                tables = camelot.read_pdf(pdf_path, pages=str(page_no + 1))
                for t_i, table in enumerate(tables):
                    table_text = table.df.to_csv(index=False)
                    docs.append({"type": "table", "page": page_no + 1, "text": table_text, "meta": {"table_index": t_i}})
            except Exception:
                # ignore table extraction failures and continue
                pass

    doc.close()
    return docs


# ---------
# Embeddings / Weaviate helpers
# ---------
def get_embeddings(texts: List[str], model: str = EMBED_MODEL) -> List[List[float]]:
    """Batch call to OpenAI embeddings API and return list of vectors."""
    embeddings = []
    BATCH = 16
    for i in range(0, len(texts), BATCH):
        batch = texts[i: i + BATCH]
        resp = client.embeddings.create(model=model, input=batch)
        embeddings.extend([item.embedding for item in resp.data])
    return embeddings


def ensure_collection_and_upsert(weaviate_client, vectors: List[Dict[str, Any]]):
    """
    vectors: list of {"id": str, "vector": [...], "properties": {...}}
    Will create collection if not present and insert vectors.
    """
    if not vectors:
        return

    # Check if collection exists, create if not
    try:
        collection = weaviate_client.collections.get(WEAVIATE_CLASS_NAME)
    except Exception:
        # Create collection with schema
        dim = len(vectors[0]["vector"])
        weaviate_client.collections.create(
            name=WEAVIATE_CLASS_NAME,
            vectorizer_config=Configure.Vectorizer.none(),  # We provide our own vectors
            properties=[
                Property(name="text", data_type=DataType.TEXT),
                Property(name="source_file", data_type=DataType.TEXT),
                Property(name="page", data_type=DataType.INT),
                Property(name="content_type", data_type=DataType.TEXT),
                Property(name="image_index", data_type=DataType.INT),
                Property(name="table_index", data_type=DataType.INT),
            ]
        )
        collection = weaviate_client.collections.get(WEAVIATE_CLASS_NAME)

    # Insert vectors in batches
    with collection.batch.dynamic() as batch:
        for v in vectors:
            batch.add_object(
                properties=v["properties"],
                vector=v["vector"],
                uuid=v.get("id")
            )


# ---------
# High-level pipeline: PDF -> Weaviate
# ---------
def index_pdf(pdf_path: str) -> None:
    docs = extract_pdf_components(pdf_path)

    # Convert each doc into chunks (for long text) and prepare for embeddings
    all_text_chunks: List[str] = []
    mapping: List[Dict[str, Any]] = []  # record metadata to reattach

    for d in docs:
        content = (d.get("text") or "").strip()
        if not content:
            continue
        header = f"[type={d['type']}] [page={d['page']}] "
        full_text = header + content

        chunks = chunk_text(full_text)
        for c in chunks:
            uid = str(uuid.uuid4())
            all_text_chunks.append(c)
            mapping.append({
                "id": uid,
                "text": c,
                "meta": {
                    "source_file": os.path.basename(pdf_path),
                    "page": d["page"],
                    "content_type": d["type"],
                    "image_index": d.get("meta", {}).get("image_index", -1),
                    "table_index": d.get("meta", {}).get("table_index", -1),
                },
            })

    if not all_text_chunks:
        print("No text found to index.")
        return

    embeddings = get_embeddings(all_text_chunks)

    vectors = []
    for m, emb in zip(mapping, embeddings):
        vectors.append({
            "id": m["id"],
            "vector": emb,
            "properties": {
                "text": m["text"][:1000],  # Store first 1000 chars
                **m["meta"]
            }
        })

    weaviate_client = get_weaviate_client()
    try:
        ensure_collection_and_upsert(weaviate_client, vectors)
        print(f"Indexed {len(vectors)} vectors into Weaviate collection '{WEAVIATE_CLASS_NAME}'")
    finally:
        weaviate_client.close()


# ---------
# Retrieval + Answering
# ---------
def retrieve_top_k(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """Retrieve top-k similar documents from Weaviate."""
    # Get embedding for query
    q_emb = get_embeddings([query])[0]
    
    weaviate_client = get_weaviate_client()
    try:
        collection = weaviate_client.collections.get(WEAVIATE_CLASS_NAME)
        
        # Perform vector search
        response = collection.query.near_vector(
            near_vector=q_emb,
            limit=top_k,
            return_metadata=MetadataQuery(distance=True)
        )
        
        matches = []
        for obj in response.objects:
            matches.append({
                "properties": obj.properties,
                "distance": obj.metadata.distance if obj.metadata else None
            })
        
        return matches
    finally:
        weaviate_client.close()


def answer_from_retrieval(query: str, top_k: int = 5, instruction: str = None) -> str:
    matches = retrieve_top_k(query, top_k=top_k)
    
    # Build context from matches
    context_parts = []
    for m in matches:
        props = m.get("properties", {})
        snippet = props.get("text", "")
        source = props.get("source_file", "unknown")
        page = props.get("page", "?")
        content_type = props.get("content_type", "text")
        
        context_parts.append(
            f"[source={source} page={page} type={content_type}]\n{snippet}"
        )

    context = "\n---\n".join(context_parts)
    system_prompt = "You are an Assistant that answers user questions using the provided extracted context. If the answer cannot be found, say you don't know and provide best-effort guidance."
    user_prompt = f"Context:\n{context}\n\nUser question: {query}\n"
    if instruction:
        user_prompt += "\nInstruction: " + instruction

    # Call LLM
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=800,
        temperature=0.0,
    )
    answer = resp.choices[0].message.content.strip()
    return answer


# ---------
# Example usage (CLI)
# ---------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Index PDF and run RAG queries with Weaviate")
    parser.add_argument("pdf", help="Path to PDF to index")
    parser.add_argument("--query", help="Run a retrieval query after indexing")
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()

    print("Indexing PDF...")
    index_pdf(args.pdf)
    print("Indexing completed.")

    if args.query:
        print("Running retrieval -> LLM answer...")
        ans = answer_from_retrieval(args.query, top_k=args.topk)
        print("\n=== ANSWER ===\n")
        print(ans)