"""Moteur RAG (Retrieval-Augmented Generation) pour Fiscal AI.

Recherche les passages pertinents dans ChromaDB et génère une réponse
strictement ancrée dans ces passages via l'API Groq.
"""

from __future__ import annotations

import math
import os
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv

try:
    import truststore

    # Utilise le magasin de certificats Windows pour éviter les erreurs SSL avec certifi
    truststore.inject_into_ssl()
except ImportError:
    pass
from groq import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    RateLimitError,
)

GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_TOP_K = 8
NO_INFO_MESSAGE = "Je n'ai pas trouvé cette information dans les documents disponibles."

# Mots vides français courants ignorés lors du re-classement lexical
_FRENCH_STOPWORDS = {
    "alors", "aucun", "aussi", "autre", "avec", "avoir", "cette", "comme",
    "comment", "dans", "depuis", "deux", "doit", "donc", "dont", "elle",
    "elles", "entre", "être", "faire", "fait", "faut", "hors", "ici",
    "leur", "leurs", "mais", "même", "moins", "nous", "parce", "plus",
    "pour", "pourquoi", "quand", "quel", "quelle", "quelles", "quels",
    "sans", "sera", "sont", "sous", "suis", "sur", "tout", "tous",
    "toute", "toutes", "très", "votre", "vous", "est", "une", "des",
    "les", "aux", "par", "que", "qui", "quoi", "maroc", "marocain",
    "marocaine", "marocains", "marocaines",
}

SYSTEM_PROMPT = f"""Tu es Fiscal AI, un assistant spécialisé en fiscalité marocaine.
Règles strictes à respecter impérativement :
1. Réponds UNIQUEMENT à partir des passages documentaires fournis par l'utilisateur.
2. Ne réponds JAMAIS sans passage justificatif : n'utilise aucune connaissance extérieure, n'invente rien et n'extrapole pas.
3. Chaque affirmation factuelle (taux, montant, délai, condition, article) doit être justifiée par un passage et suivie immédiatement de sa citation exacte au format (nom du fichier, page X), par exemple (Base TVA Maroc 2026.pdf, page 12).
4. Si aucun passage fourni ne justifie directement la réponse, ou en cas de doute, réponds EXACTEMENT ceci et rien d'autre :
{NO_INFO_MESSAGE}
5. Réponds en français, de façon claire et structurée, en 200 mots maximum, SAUF si l'utilisateur demande explicitement plus de détails (ex. « détaille », « explique en détail », « approfondis »)."""


class RagSetupError(Exception):
    """Erreur liée à la base documentaire ChromaDB ou à la configuration."""


def _get_secret(name: str, default: str = "") -> str:
    """Lit un secret depuis st.secrets (Streamlit Cloud), puis depuis les variables d'environnement (.env)."""
    try:
        import streamlit as st
        from streamlit.errors import StreamlitSecretNotFoundError

        try:
            if name in st.secrets:
                value = st.secrets[name]
                if value is not None and str(value).strip():
                    return str(value)
        except (StreamlitSecretNotFoundError, FileNotFoundError, KeyError, RuntimeError):
            pass
    except ImportError:
        pass

    return os.getenv(name, default)


def get_settings() -> dict[str, Any]:
    """Charge les variables d'environnement (.env) et résout les chemins du projet."""
    base_dir = Path(__file__).resolve().parent
    load_dotenv(dotenv_path=base_dir / ".env", override=True)

    documents_dir = Path(os.getenv("DOCUMENTS_DIR", "documents"))
    if not documents_dir.is_absolute():
        documents_dir = base_dir / documents_dir

    chroma_dir = Path(os.getenv("CHROMA_DIR", "chroma_db"))
    if not chroma_dir.is_absolute():
        chroma_dir = base_dir / chroma_dir

    return {
        "base_dir": base_dir,
        "documents_dir": documents_dir,
        "chroma_dir": chroma_dir,
        "collection_name": os.getenv("CHROMA_COLLECTION", "fiscal_maroc"),
        "groq_api_key": _get_secret("GROQ_API_KEY", "").strip(),
        "admin_password": _get_secret("ADMIN_PASSWORD", ""),
    }


def _get_collection(settings: dict[str, Any]) -> chromadb.Collection:
    """Ouvre la collection ChromaDB existante ou lève RagSetupError si absente."""
    chroma_dir: Path = settings["chroma_dir"]
    collection_name: str = settings["collection_name"]

    if not chroma_dir.exists():
        raise RagSetupError(
            "La base documentaire n'est pas encore indexée. "
            "Lancez l'indexation depuis le panneau Admin ou exécutez `python ingest.py`."
        )

    try:
        client = chromadb.PersistentClient(path=str(chroma_dir))
        collection = client.get_collection(name=collection_name)
    except Exception as exc:
        raise RagSetupError(
            f"La collection '{collection_name}' est introuvable dans ChromaDB. "
            "Lancez la réindexation depuis le panneau Admin ou exécutez `python ingest.py`."
        ) from exc

    if collection.count() == 0:
        raise RagSetupError(
            "La base documentaire est vide. Ajoutez des PDF et lancez la réindexation."
        )

    return collection


def get_indexed_pdfs() -> list[dict[str, Any]]:
    """Retourne la liste des PDF actuellement indexés dans ChromaDB avec leur nombre de passages."""
    settings = get_settings()
    try:
        collection = _get_collection(settings)
    except RagSetupError:
        return []

    data = collection.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []

    counts: dict[str, int] = {}
    for meta in metadatas:
        if isinstance(meta, dict):
            source = str(meta.get("source", "inconnu"))
            counts[source] = counts.get(source, 0) + 1

    return [
        {"filename": filename, "chunks": counts[filename]}
        for filename in sorted(counts)
    ]


def _tokenize(text: str) -> list[str]:
    """Découpe un texte en jetons normalisés (sans accents, sans mots vides)."""
    normalized = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    tokens = re.findall(r"[a-z0-9]{2,}", ascii_text)
    return [t for t in tokens if t not in _FRENCH_STOPWORDS]


def _bm25_scores(query_tokens: list[str], corpus_texts: list[str]) -> list[float]:
    """Calcule un score BM25 simple pour chaque passage du corpus."""
    n_docs = len(corpus_texts)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    tokenized_docs = [_tokenize(text) for text in corpus_texts]
    avgdl = sum(len(doc) for doc in tokenized_docs) / max(1, n_docs)

    unique_query = set(query_tokens)
    doc_freq: dict[str, int] = {term: 0 for term in unique_query}
    doc_counters: list[Counter[str]] = []
    for doc_tokens in tokenized_docs:
        counts = Counter(doc_tokens)
        doc_counters.append(counts)
        for term in unique_query:
            if counts[term] > 0:
                doc_freq[term] += 1

    k1 = 1.5
    b = 0.75
    scores: list[float] = []
    for doc_tokens, counts in zip(tokenized_docs, doc_counters):
        dl = len(doc_tokens)
        score = 0.0
        for term in unique_query:
            tf = counts[term]
            if tf == 0:
                continue
            df = doc_freq[term]
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            score += idf * ((tf * (k1 + 1.0)) / max(1e-9, denom))
        scores.append(score)

    return scores


def _rerank_passages(
    question: str, passages: list[dict[str, Any]], top_k: int
) -> list[dict[str, Any]]:
    """Classe une liste restreinte de passages par distance sémantique et recouvrement lexical."""
    query_terms = set(_tokenize(question))
    if not query_terms:
        return passages[:top_k]

    scored: list[tuple[float, dict[str, Any]]] = []
    for item in passages:
        dist = item["distance"] if item["distance"] is not None else 2.0
        doc_terms = set(_tokenize(f"{item['source']} {item['content']}"))
        overlap = len(query_terms & doc_terms) / len(query_terms)
        combined_score = dist - (0.35 * overlap)
        scored.append((combined_score, item))

    scored.sort(key=lambda pair: pair[0])
    return [item for _, item in scored[:top_k]]


def search_passages(question: str, top_k: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
    """Recherche hybride (vectorielle ChromaDB + BM25 lexical) des `top_k` meilleurs passages."""
    clean_question = question.strip()
    if not clean_question:
        raise ValueError("Veuillez saisir une question non vide.")

    settings = get_settings()
    collection = _get_collection(settings)
    total_docs = collection.count()
    target_k = min(max(1, top_k), total_docs)
    candidate_k = min(max(target_k * 4, 32), total_docs)

    vec_results = collection.query(
        query_texts=[clean_question],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"],
    )

    vec_ids = (vec_results.get("ids") or [[]])[0]
    vec_docs = (vec_results.get("documents") or [[]])[0]
    vec_metas = (vec_results.get("metadatas") or [[]])[0]
    vec_dists = (vec_results.get("distances") or [[]])[0]

    # Si la base est de taille raisonnable, on combine avec BM25 sur toute la collection
    # pour compenser les limites d'un modèle d'embedding anglophone sur du texte français.
    if total_docs <= 5000:
        all_data = collection.get(include=["documents", "metadatas"])
        all_ids = all_data.get("ids") or []
        all_docs = all_data.get("documents") or []
        all_metas = all_data.get("metadatas") or []

        by_id: dict[str, dict[str, Any]] = {}
        corpus_texts: list[str] = []
        for doc_id, doc, meta in zip(all_ids, all_docs, all_metas):
            source = meta.get("source", "inconnu") if isinstance(meta, dict) else "inconnu"
            page = meta.get("page", "?") if isinstance(meta, dict) else "?"
            corpus_texts.append(f"{source} {doc}")
            by_id[doc_id] = {
                "source": str(source),
                "page": page,
                "content": str(doc),
                "distance": None,
            }

        sem_ranks: dict[str, int] = {}
        for rank, (doc_id, dist) in enumerate(zip(vec_ids, vec_dists), start=1):
            sem_ranks[doc_id] = rank
            if doc_id in by_id:
                by_id[doc_id]["distance"] = float(dist) if dist is not None else None

        query_tokens = _tokenize(clean_question)
        bm25_list = _bm25_scores(query_tokens, corpus_texts)
        lex_ranked = sorted(
            ((score, doc_id) for doc_id, score in zip(all_ids, bm25_list) if score > 0.0),
            reverse=True,
        )
        lex_ranks: dict[str, int] = {
            doc_id: rank for rank, (_, doc_id) in enumerate(lex_ranked, start=1)
        }

        # Fusion par rang réciproque (RRF) pondérée
        fused: list[tuple[float, dict[str, Any]]] = []
        for doc_id, item in by_id.items():
            rrf = 0.0
            if doc_id in sem_ranks:
                rrf += 0.6 / (20 + sem_ranks[doc_id])
            if doc_id in lex_ranks:
                rrf += 1.4 / (20 + lex_ranks[doc_id])
            if rrf > 0.0:
                fused.append((rrf, item))

        if fused:
            fused.sort(key=lambda pair: pair[0], reverse=True)
            return [item for _, item in fused[:target_k]]

    # Repli : re-classement des candidats vectoriels seuls
    candidates: list[dict[str, Any]] = []
    for doc, meta, dist in zip(vec_docs, vec_metas, vec_dists):
        source = meta.get("source", "inconnu") if isinstance(meta, dict) else "inconnu"
        page = meta.get("page", "?") if isinstance(meta, dict) else "?"
        candidates.append(
            {
                "source": str(source),
                "page": page,
                "content": str(doc),
                "distance": float(dist) if dist is not None else None,
            }
        )

    return _rerank_passages(clean_question, candidates, target_k)


def build_user_prompt(question: str, passages: list[dict[str, Any]]) -> str:
    """Construit le message utilisateur contenant les passages trouvés et la question."""
    context_blocks = []
    for idx, passage in enumerate(passages, start=1):
        header = f"[Passage {idx}] ({passage['source']}, page {passage['page']})"
        context_blocks.append(f"{header}\n{passage['content']}")

    context_text = "\n\n---\n\n".join(context_blocks)
    return (
        f"Passages documentaires disponibles :\n\n{context_text}\n\n"
        f"---\n\nQuestion de l'utilisateur : {question.strip()}"
    )


def ask_fiscal_ai(question: str, top_k: int = DEFAULT_TOP_K) -> dict[str, Any]:
    """Exécute le pipeline RAG complet et retourne la réponse et les sources sans lever d'exception."""
    clean_question = question.strip()
    if not clean_question:
        return {
            "ok": False,
            "answer": "Veuillez saisir une question avant d'envoyer.",
            "sources": [],
            "error": "empty_question",
        }

    settings = get_settings()
    api_key = settings["groq_api_key"]
    if not api_key:
        return {
            "ok": False,
            "answer": (
                "Clé API Groq manquante. Veuillez définir la variable GROQ_API_KEY "
                "dans votre fichier .env."
            ),
            "sources": [],
            "error": "missing_api_key",
        }

    # 1. Recherche sémantique des 5 passages les plus proches dans ChromaDB
    try:
        passages = search_passages(clean_question, top_k=top_k)
    except RagSetupError as exc:
        return {
            "ok": False,
            "answer": str(exc),
            "sources": [],
            "error": "chroma_setup_error",
        }
    except Exception as exc:
        return {
            "ok": False,
            "answer": f"Erreur lors de la recherche dans ChromaDB : {exc}",
            "sources": [],
            "error": "chroma_query_error",
        }

    if not passages:
        return {
            "ok": True,
            "answer": NO_INFO_MESSAGE,
            "sources": [],
            "error": None,
        }

    # 2. Envoi des passages et de la question au modèle Groq
    user_prompt = build_user_prompt(clean_question, passages)
    try:
        client = Groq(api_key=api_key, timeout=30.0)
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=1024,
        )
        answer = (completion.choices[0].message.content or "").strip()
        if not answer:
            answer = NO_INFO_MESSAGE

        return {
            "ok": True,
            "answer": answer,
            "sources": passages,
            "error": None,
        }

    except AuthenticationError:
        return {
            "ok": False,
            "answer": (
                "Clé API Groq invalide ou refusée. Vérifiez la valeur de GROQ_API_KEY "
                "dans votre fichier .env."
            ),
            "sources": passages,
            "error": "invalid_api_key",
        }
    except RateLimitError:
        return {
            "ok": False,
            "answer": (
                "Limite de requêtes Groq atteinte. Veuillez patienter quelques instants "
                "avant de poser une nouvelle question."
            ),
            "sources": passages,
            "error": "rate_limit",
        }
    except (APIConnectionError, APITimeoutError):
        return {
            "ok": False,
            "answer": (
                "Impossible de se connecter à l'API Groq (pas de connexion internet "
                "ou délai d'attente dépassé). Vérifiez votre réseau et réessayez."
            ),
            "sources": passages,
            "error": "connection_error",
        }
    except APIStatusError as exc:
        return {
            "ok": False,
            "answer": (
                f"Le service Groq a renvoyé une erreur (code {exc.status_code}). "
                "Veuillez réessayer ultérieurement."
            ),
            "sources": passages,
            "error": "api_status_error",
        }
    except APIError as exc:
        return {
            "ok": False,
            "answer": f"Erreur lors de l'appel à l'API Groq : {exc}",
            "sources": passages,
            "error": "api_error",
        }
    except Exception as exc:
        return {
            "ok": False,
            "answer": f"Une erreur inattendue est survenue : {exc}",
            "sources": passages,
            "error": "unexpected_error",
        }


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if len(sys.argv) < 2:
        print('Utilisation : python rag.py "Votre question fiscale"')
        raise SystemExit(1)

    query = " ".join(sys.argv[1:])
    result = ask_fiscal_ai(query)
    print(result["answer"])
    if result["sources"]:
        print("\nSources récupérées :")
        for item in result["sources"]:
            print(f"- {item['source']} (page {item['page']})")
