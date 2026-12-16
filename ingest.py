import hashlib
import os
import re
import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from pypdf import PdfReader

try:
    import truststore

    # Utilise le magasin de certificats Windows pour le téléchargement du modèle ONNX
    truststore.inject_into_ssl()
except ImportError:
    pass


def configure_console_encoding() -> None:
    """Évite les erreurs d'encodage UTF-8 dans la console Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def clean_text(text: str) -> str:
    """Normalise les retours à la ligne et les espaces superflus."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()


def split_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Découpe un texte en passages d'environ `chunk_size` caractères avec chevauchement."""
    if overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP doit être strictement inférieur à CHUNK_SIZE.")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            search_from = start + chunk_size // 2
            split_pos = -1
            for sep in ("\n", ". ", "; ", " "):
                pos = cleaned.rfind(sep, search_from, end)
                if pos != -1:
                    split_pos = pos + (1 if sep == "\n" else len(sep))
                    break
            if split_pos > start:
                end = split_pos

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        next_start = end - overlap
        if next_start <= start:
            next_start = start + 1
        start = next_start

    return chunks


def make_chunk_id(filename: str, page_num: int, chunk_idx: int) -> str:
    """Génère un identifiant déterministe unique pour un passage."""
    raw = f"{filename}::p{page_num}::c{chunk_idx}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def remove_deleted_sources(collection: chromadb.Collection, active_filenames: set[str]) -> int:
    """Supprime de ChromaDB les passages dont le PDF n'existe plus dans documents/."""
    if collection.count() == 0:
        return 0

    existing = collection.get(include=["metadatas"])
    metadatas = existing.get("metadatas") or []
    indexed_sources = {
        meta["source"]
        for meta in metadatas
        if isinstance(meta, dict) and "source" in meta
    }

    stale_sources = sorted(indexed_sources - active_filenames)
    for stale_source in stale_sources:
        collection.delete(where={"source": stale_source})
        print(f"  [Nettoyage] Ancien fichier retiré de l'index : {stale_source}")

    return len(stale_sources)


def main() -> int:
    configure_console_encoding()
    load_dotenv()

    base_dir = Path(__file__).resolve().parent
    documents_dir = Path(os.getenv("DOCUMENTS_DIR", "documents"))
    if not documents_dir.is_absolute():
        documents_dir = base_dir / documents_dir

    chroma_dir = Path(os.getenv("CHROMA_DIR", "chroma_db"))
    if not chroma_dir.is_absolute():
        chroma_dir = base_dir / chroma_dir

    collection_name = os.getenv("CHROMA_COLLECTION", "fiscal_maroc")
    chunk_size = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "150"))

    if not documents_dir.exists():
        print(f"Erreur : le dossier '{documents_dir}' est introuvable.", file=sys.stderr)
        return 1

    pdf_files = sorted(
        p for p in documents_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        print(f"Aucun fichier PDF trouvé dans '{documents_dir}'.")
        return 0

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(name=collection_name)

    print(f"Dossier PDF       : {documents_dir}")
    print(f"Base ChromaDB     : {chroma_dir} (collection: '{collection_name}')")
    print(f"Paramètres chunks : taille={chunk_size}, chevauchement={chunk_overlap}")
    print(f"PDF détectés      : {len(pdf_files)}\n")

    active_filenames = {pdf_path.name for pdf_path in pdf_files}
    remove_deleted_sources(collection, active_filenames)

    total_pdfs = len(pdf_files)
    total_pages = 0
    total_non_empty_pages = 0
    total_chunks = 0
    batch_size = 100

    for idx, pdf_path in enumerate(pdf_files, start=1):
        filename = pdf_path.name
        print(f"[{idx}/{total_pdfs}] Lecture de : {filename}")

        reader = PdfReader(str(pdf_path))
        num_pages = len(reader.pages)
        total_pages += num_pages

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, str | int]] = []

        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            chunks = split_text(page_text, chunk_size=chunk_size, overlap=chunk_overlap)
            if not chunks:
                continue

            total_non_empty_pages += 1
            for chunk_idx, chunk in enumerate(chunks):
                ids.append(make_chunk_id(filename, page_num, chunk_idx))
                documents.append(chunk)
                metadatas.append(
                    {
                        "source": filename,
                        "page": page_num,
                        "chunk_index": chunk_idx,
                    }
                )

        # Supprime les éventuels anciens passages de ce PDF avant ré-indexation
        # afin de garantir l'absence de doublons et de résidus si le PDF a changé.
        if collection.count() > 0:
            collection.delete(where={"source": filename})

        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            collection.upsert(
                ids=ids[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )

        file_chunks = len(ids)
        total_chunks += file_chunks
        print(f"    -> {num_pages} page(s), {file_chunks} passage(s) indexé(s).")

    print("\n" + "=" * 55)
    print("RÉSUMÉ DE L'INDEXATION")
    print("=" * 55)
    print(f"Nombre de PDF traités          : {total_pdfs}")
    print(f"Nombre total de pages lues     : {total_pages} (dont {total_non_empty_pages} avec texte)")
    print(f"Nombre de passages indexés     : {total_chunks}")
    print(f"Total dans la base ChromaDB    : {collection.count()}")
    print("=" * 55)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
