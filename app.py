"""Interface web Streamlit pour Fiscal AI."""

from __future__ import annotations

import sys

# Remplace sqlite3 par pysqlite3-binary sous Linux (Streamlit Cloud) avant l'import de chromadb
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import hashlib
import hmac
import json
import re
import subprocess
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from rag import ask_fiscal_ai, get_indexed_pdfs, get_settings

BASE_DIR = Path(__file__).resolve().parent
HISTORY_DIR = BASE_DIR / "history"


def _now_label() -> str:
    """Retourne la date et l'heure actuelles formatées pour l'affichage."""
    return datetime.now().strftime("%d/%m/%Y %H:%M")


def _get_user_history_path(username: str) -> Path:
    """Calcule un chemin JSON isolé et sécurisé dans history/ pour un utilisateur."""
    normalized = " ".join(username.strip().lower().split())
    slug = re.sub(r"[^a-z0-9_-]+", "_", normalized).strip("_") or "utilisateur"
    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:8]
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    return HISTORY_DIR / f"{slug}_{digest}.json"


def load_user_history(username: str) -> dict[str, Any]:
    """Charge l'historique JSON d'un utilisateur (ou crée une structure vide)."""
    path = _get_user_history_path(username)
    if not path.exists():
        return {"user": username.strip(), "conversations": []}

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("conversations"), list):
            return data
    except (OSError, json.JSONDecodeError):
        pass

    return {"user": username.strip(), "conversations": []}


def save_user_history(username: str, history_data: dict[str, Any]) -> None:
    """Enregistre l'historique JSON de l'utilisateur sur disque (crée history/ si absent)."""
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    path = _get_user_history_path(username)
    path.write_text(
        json.dumps(history_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _find_conversation(
    history_data: dict[str, Any], conv_id: str | None
) -> dict[str, Any] | None:
    """Retourne la conversation correspondant à `conv_id`, ou None."""
    if not conv_id:
        return None
    for conv in history_data["conversations"]:
        if conv.get("id") == conv_id:
            return conv
    return None


def _make_title(question: str) -> str:
    """Crée un titre court à partir de la première question d'une conversation."""
    clean = " ".join(question.strip().split())
    if len(clean) <= 42:
        return clean
    return clean[:39] + "..."


def render_assistant_message(msg: dict[str, Any]) -> None:
    """Affiche une réponse de l'assistant ainsi que le bloc dépliable Sources."""
    if msg.get("is_error"):
        st.error(msg["content"])
    else:
        st.markdown(msg["content"])

    sources = msg.get("sources") or []
    if sources:
        with st.expander("Sources"):
            for idx, src in enumerate(sources, start=1):
                filename = src.get("source", "inconnu")
                page = src.get("page", "?")
                excerpt = src.get("content", "")
                st.markdown(f"**{idx}. {filename} — Page {page}**")
                st.caption(excerpt)


def render_sidebar_user_section() -> tuple[str, dict[str, Any] | None]:
    """Gère l'identification utilisateur et l'historique personnel dans la barre latérale."""
    st.sidebar.header("Identification")
    raw_username = st.sidebar.text_input(
        "Votre prénom ou pseudo",
        key="username_input",
        placeholder="Ex : Elyass",
    )
    username = raw_username.strip()

    if not username:
        st.session_state["active_user_key"] = None
        st.session_state["current_conv_id"] = None
        return "", None

    user_key = " ".join(username.lower().split())
    history_data = load_user_history(username)

    # Si l'utilisateur change de pseudo, on réinitialise la conversation active
    if st.session_state.get("active_user_key") != user_key:
        st.session_state["active_user_key"] = user_key
        conversations = history_data["conversations"]
        st.session_state["current_conv_id"] = (
            conversations[0]["id"] if conversations else None
        )

    st.sidebar.divider()
    if st.sidebar.button("Nouvelle conversation", use_container_width=True):
        st.session_state["current_conv_id"] = None
        st.rerun()

    st.sidebar.subheader("Conversations passées")
    conversations = history_data["conversations"]
    if not conversations:
        st.sidebar.caption("Aucune conversation enregistrée pour le moment.")
    else:
        current_id = st.session_state.get("current_conv_id")
        for conv in conversations:
            conv_id = conv["id"]
            title = conv.get("title", "Conversation")
            updated = conv.get("updated_at", "")
            label = f"{title} ({updated})" if updated else title
            btn_type = "primary" if conv_id == current_id else "secondary"
            if st.sidebar.button(
                label,
                key=f"conv_btn_{conv_id}",
                type=btn_type,
                use_container_width=True,
            ):
                st.session_state["current_conv_id"] = conv_id
                st.rerun()

    return username, history_data


def render_sidebar_admin_section() -> None:
    """Affiche le panneau Admin protégé par mot de passe dans la barre latérale."""
    st.sidebar.divider()
    st.sidebar.subheader("Panneau Admin")

    settings = get_settings()
    expected_password = settings["admin_password"]

    if not st.session_state.get("admin_authenticated"):
        if not expected_password:
            st.sidebar.warning(
                "ADMIN_PASSWORD n'est pas configuré dans le fichier .env."
            )
            return

        entered_password = st.sidebar.text_input(
            "Mot de passe admin",
            type="password",
            key="admin_password_input",
        )
        if st.sidebar.button("Connexion Admin", use_container_width=True):
            if hmac.compare_digest(entered_password, expected_password):
                st.session_state["admin_authenticated"] = True
                st.rerun()
            else:
                st.sidebar.error("Mot de passe incorrect.")
        return

    st.sidebar.success("Mode Admin activé")
    st.sidebar.info(
        "En ligne, les PDF ajoutés ici sont temporaires. "
        "Pour les rendre permanents, ajoutez-les en local puis synchronisez avec GitHub."
    )
    if st.sidebar.button("Se déconnecter", use_container_width=True):
        st.session_state["admin_authenticated"] = False
        st.rerun()

    # 1. Envoi d'un nouveau PDF dans documents/
    uploaded_pdf = st.sidebar.file_uploader(
        "Envoyer un nouveau PDF",
        type=["pdf"],
        key="admin_pdf_uploader",
    )
    if uploaded_pdf is not None:
        if st.sidebar.button("Enregistrer le PDF", use_container_width=True):
            documents_dir: Path = settings["documents_dir"]
            documents_dir.mkdir(parents=True, exist_ok=True)
            safe_filename = Path(uploaded_pdf.name).name
            if not safe_filename.lower().endswith(".pdf"):
                st.sidebar.error("Seuls les fichiers PDF sont acceptés.")
            else:
                target_path = documents_dir / safe_filename
                target_path.write_bytes(uploaded_pdf.getbuffer())
                st.sidebar.success(
                    f"PDF '{safe_filename}' enregistré. Lancez la réindexation pour l'utiliser."
                )

    # 2. Bouton de réindexation (exécute ingest.py)
    if st.sidebar.button("Lancer la réindexation", use_container_width=True):
        with st.sidebar:
            with st.status("Réindexation des PDF en cours...", expanded=True) as status:
                proc = subprocess.run(
                    [sys.executable, str(BASE_DIR / "ingest.py")],
                    cwd=str(BASE_DIR),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                if proc.returncode == 0:
                    status.update(label="Réindexation terminée !", state="complete")
                    st.session_state["last_reindex_result"] = {
                        "ok": True,
                        "output": proc.stdout.strip(),
                    }
                    st.rerun()
                else:
                    status.update(label="Échec de la réindexation.", state="error")
                    error_output = (
                        proc.stderr or proc.stdout or "Erreur inconnue"
                    ).strip()
                    st.session_state["last_reindex_result"] = {
                        "ok": False,
                        "output": error_output,
                    }
                    st.code(error_output, language="text")

    last_reindex = st.session_state.get("last_reindex_result")
    if last_reindex:
        if last_reindex["ok"]:
            st.sidebar.success("Réindexation terminée !")
            if last_reindex["output"]:
                with st.sidebar.expander("Détails de l'indexation"):
                    st.code(last_reindex["output"], language="text")
        else:
            st.sidebar.error("Échec de la réindexation.")
            if last_reindex["output"]:
                st.sidebar.code(last_reindex["output"], language="text")

    # 3. Liste des PDF actuellement indexés dans ChromaDB
    st.sidebar.markdown("**PDF indexés :**")
    indexed_pdfs = get_indexed_pdfs()
    if not indexed_pdfs:
        st.sidebar.caption("Aucun PDF indexé dans ChromaDB.")
    else:
        for item in indexed_pdfs:
            st.sidebar.caption(f"• {item['filename']} ({item['chunks']} passages)")


def inject_custom_styles() -> None:
    """Applique le thème visuel : barre latérale bleu foncé, bouton Envoyer agrandi et responsive mobile."""
    st.markdown(
        """
        <style>
        /* Empêche tout débordement horizontal sur mobile et bureau */
        html, body, [data-testid="stAppViewContainer"] {
            overflow-x: hidden;
        }

        [data-testid="stChatMessageContent"],
        [data-testid="stMarkdownContainer"],
        [data-testid="stExpanderDetails"] {
            overflow-wrap: anywhere;
            word-break: break-word;
        }

        pre, code {
            white-space: pre-wrap !important;
            word-break: break-word !important;
            max-width: 100%;
            overflow-x: auto;
        }

        /* Barre latérale bleu foncé avec texte blanc */
        [data-testid="stSidebar"] {
            background-color: #0F2942;
            color: #FFFFFF;
        }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            color: #FFFFFF !important;
        }

        [data-testid="stSidebar"] hr {
            border-color: rgba(255, 255, 255, 0.22);
        }

        /* Champs de saisie lisibles dans la barre latérale */
        [data-testid="stSidebar"] input {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
        }

        [data-testid="stSidebar"] input::placeholder {
            color: #64748B !important;
        }

        /* Boutons de la barre latérale bien contrastés */
        [data-testid="stSidebar"] .stButton > button[kind="secondary"] {
            background-color: rgba(255, 255, 255, 0.12);
            color: #FFFFFF !important;
            border: 1px solid rgba(255, 255, 255, 0.30);
        }

        [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
            background-color: rgba(255, 255, 255, 0.22);
            border-color: rgba(255, 255, 255, 0.50);
        }

        [data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background-color: #2563EB;
            color: #FFFFFF !important;
            border: 1px solid #93C5FD;
        }

        /* Zone de dépôt PDF dans le panneau Admin */
        [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
            background-color: rgba(255, 255, 255, 0.08);
            border: 1px dashed rgba(255, 255, 255, 0.40);
            color: #FFFFFF;
        }

        [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
            background-color: #FFFFFF;
            color: #0F2942 !important;
        }

        /* Bouton Envoyer du chat agrandi et plus lisible */
        [data-testid="stChatInputSubmitButton"] {
            min-width: 48px !important;
            min-height: 48px !important;
            border-radius: 10px !important;
            background-color: #0F2942 !important;
            color: #FFFFFF !important;
            transition: background-color 0.15s ease;
        }

        [data-testid="stChatInputSubmitButton"]:hover {
            background-color: #1E40AF !important;
        }

        [data-testid="stChatInputSubmitButton"] svg {
            width: 22px !important;
            height: 22px !important;
        }

        /* Ajustements de mise en page sur mobile */
        @media (max-width: 768px) {
            [data-testid="stMainBlockContainer"] {
                padding-left: 0.9rem !important;
                padding-right: 0.9rem !important;
                padding-top: 2.5rem !important;
            }

            h1 {
                font-size: 1.75rem !important;
                line-height: 1.25 !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Point d'entrée principal de l'application Streamlit."""
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    st.set_page_config(page_title="Fiscal AI", page_icon="⚖️", layout="wide")
    inject_custom_styles()
    st.title("⚖️ Fiscal AI")
    st.warning("Ces informations ne remplacent pas un conseil fiscal professionnel.")

    username, history_data = render_sidebar_user_section()
    render_sidebar_admin_section()

    if not username or history_data is None:
        st.info(
            "Veuillez saisir votre prénom ou pseudo dans la barre latérale "
            "pour accéder à votre espace de discussion personnel."
        )
        return

    current_conv = _find_conversation(
        history_data, st.session_state.get("current_conv_id")
    )

    if current_conv:
        for msg in current_conv.get("messages", []):
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant":
                    render_assistant_message(msg)
                else:
                    st.markdown(msg["content"])
    else:
        st.caption(
            f"Bonjour {username} ! Posez votre question sur la fiscalité marocaine ci-dessous."
        )

    prompt = st.chat_input("Posez votre question fiscale...")
    if not prompt:
        return

    clean_prompt = prompt.strip()
    if not clean_prompt:
        return

    # Crée une nouvelle conversation si aucune n'est sélectionnée
    if current_conv is None:
        now = _now_label()
        current_conv = {
            "id": uuid.uuid4().hex[:12],
            "title": _make_title(clean_prompt),
            "created_at": now,
            "updated_at": now,
            "messages": [],
        }
        history_data["conversations"].insert(0, current_conv)
        st.session_state["current_conv_id"] = current_conv["id"]

    user_msg = {"role": "user", "content": clean_prompt}
    current_conv["messages"].append(user_msg)

    with st.chat_message("user"):
        st.markdown(clean_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les documents et génération de la réponse..."):
            result = ask_fiscal_ai(clean_prompt)

        assistant_msg = {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "is_error": not result["ok"],
        }
        render_assistant_message(assistant_msg)

    current_conv["messages"].append(assistant_msg)
    current_conv["updated_at"] = _now_label()

    # Replace la conversation active en haut de la liste
    history_data["conversations"] = [
        current_conv,
        *[c for c in history_data["conversations"] if c["id"] != current_conv["id"]],
    ]
    save_user_history(username, history_data)


if __name__ == "__main__":
    main()
