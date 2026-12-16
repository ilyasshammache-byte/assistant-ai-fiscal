# Fiscal AI — Assistant Fiscal Marocain (RAG + Groq + Streamlit)

Application de chat RAG dédiée à la fiscalité marocaine (IS, TVA, IR, fiscalité locale, droits d'enregistrement et de timbre), propulsée par **ChromaDB** et l'API **Groq** (`llama-3.3-70b-versatile`).

## Structure du projet

```text
fiscal-ai/
├── .streamlit/
│   ├── config.toml              # Thème visuel Streamlit
│   └── secrets.toml.example     # Exemple des secrets pour Streamlit Cloud
├── documents/                   # PDF sources (non modifiés)
├── chroma_db/                   # Base vectorielle ChromaDB générée par ingest.py
├── history/                     # Historique JSON par utilisateur (créé automatiquement)
├── ingest.py                    # Extraction PDF, découpage et indexation ChromaDB
├── rag.py                       # Moteur RAG (recherche hybride + Groq)
├── app.py                       # Interface web Streamlit (chat + panneau Admin)
├── test_search.py               # Script CLI de test de recherche vectorielle
├── requirements.txt             # Dépendances légères compatibles Streamlit Cloud
├── .env.example
└── README.md
```

## Exécution en local (Windows PowerShell)

```powershell
cd "C:\Users\gfft\Desktop\fiscal-ai"
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```

Renseignez votre clé `GROQ_API_KEY` et votre `ADMIN_PASSWORD` dans `.env`, puis indexez les PDF et lancez l'application :

```powershell
.\venv\Scripts\python.exe ingest.py
.\venv\Scripts\streamlit.exe run app.py
```

## Déploiement sur Streamlit Community Cloud

### 1. Préparer le dépôt GitHub
- Exécutez `python ingest.py` en local afin de générer la base `chroma_db/` à jour.
- Vérifiez votre `.gitignore` :
  - **À inclure dans GitHub** : `chroma_db/`, `documents/`, `app.py`, `rag.py`, `ingest.py`, `requirements.txt`, `.streamlit/config.toml`, `.streamlit/secrets.toml.example`.
  - **À exclure dans `.gitignore`** : `.env`, `venv/`, `history/`, `__pycache__/`, `.streamlit/secrets.toml`.
- Poussez le projet sur votre dépôt GitHub.

### 2. Configurer l'application sur Streamlit Cloud
1. Connectez-vous sur [share.streamlit.io](https://share.streamlit.io) et cliquez sur **New app**.
2. Sélectionnez votre dépôt GitHub, la branche (ex. `main`) et le fichier principal `app.py`.
3. Ouvrez **Advanced settings → Secrets** et collez (avec vos vraies valeurs) le modèle de `.streamlit/secrets.toml.example` :
   ```toml
   GROQ_API_KEY = "gsk_..."
   ADMIN_PASSWORD = "votre_mot_de_passe_admin"
   ```
4. Cliquez sur **Deploy**.

### Remarques importantes en ligne
- **Compatibilité SQLite / ChromaDB** : `pysqlite3-binary` est installé automatiquement sous Linux (`requirements.txt`) et injecté au tout début de `app.py`.
- **Aucune dépendance lourde** : les embeddings utilisent le modèle ONNX par défaut de ChromaDB (`all-MiniLM-L6-v2`), sans `torch` ni `transformers`, adapté à la limite de ~1 Go de RAM.
- **Disque temporaire** : sur Streamlit Community Cloud, les PDF ajoutés via le panneau Admin et les historiques dans `history/` sont temporaires. Pour ajouter des PDF de façon permanente, indexez-les en local (`python ingest.py`) et poussez `documents/` et `chroma_db/` sur GitHub.

