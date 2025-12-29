import os
import glob
from pypdf import PdfReader

def chunk_text(text, chunk_size=400, overlap=50):
    """
    Splits text into overlapping chunks.
    """
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if len(chunk.strip()) > 100:
            chunks.append(chunk.strip())
        start += (chunk_size - overlap)

    return chunks


def load_pdfs_and_chunk(database_path):
    """
    Loads all PDFs from a folder, extracts text, and chunks it safely.
    Returns a list of text segments.
    """
    print(f"\n📚 Scanning '{database_path}' for PDF files...")
    documents = []

    pdf_files = glob.glob(os.path.join(database_path, "*.pdf"))

    if not pdf_files:
        print(f"⚠️ No PDF files found in '{database_path}'.")
        return []

    for pdf_path in pdf_files:
        try:
            reader = PdfReader(pdf_path)
            pdf_text = ""

            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pdf_text += text + " "

            # 🔑 SAFE CHUNKING
            chunks = chunk_text(
                pdf_text,
                chunk_size=400,
                overlap=50
            )

            documents.extend(chunks)
            print(
                f"    > Loaded & chunked '{os.path.basename(pdf_path)}' into {len(chunks)} segments."
            )

        except Exception as e:
            print(f"❌ Error reading {pdf_path}: {e}")

    print(f"✅ Knowledge Base loaded with {len(documents)} chunks.")
    return documents
