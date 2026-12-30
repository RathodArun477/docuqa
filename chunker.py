import pymupdf
import os


def load_pdf(path):
    with pymupdf.open(path) as doc:
        return [(i+1, page.get_text()) for i,page in enumerate(doc)]


def chunk_text(text, chunk_size=150, overlap=30):
    if chunk_size <= 0:
        raise ValueError("Invalid chunk size")

    if overlap >= chunk_size or overlap < 0:
        raise ValueError("Invalid overlap size")
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0,len(words),step):
        chunk = words[i:i+chunk_size]
        if chunk:
            chunks.append(" ".join(chunk))
        if i + chunk_size >= len(words):
            break

    return chunks


def build_chunks(path, chunk_size=150, overlap=30):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File Not Found: {path}")
    
    filename = os.path.basename(path)
    all_chunks = []

    for page_num,text in load_pdf(path):
        for chunk in chunk_text(text,chunk_size,overlap):
            all_chunks.append({
                "file":filename,
                "page":page_num,
                "text":chunk,
            })

    return all_chunks

if __name__ == "__main__":
    chunks = build_chunks("data/sample.pdf", 150, 30)
    print("Total chunks: ", len(chunks))
    print(chunks[0])
