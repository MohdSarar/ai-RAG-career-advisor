# Counselor Bot – Madel Data Expertise

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/NLP-SentenceTransformers-yellow.svg" alt="SentenceTransformers">
  <img src="https://img.shields.io/badge/ML-Scikit--Learn-orange.svg" alt="Scikit-Learn">
  <img src="https://img.shields.io/badge/LLM-Mistral-red.svg" alt="Mistral">
  <img src="https://img.shields.io/badge/NLP-spaCy-09A3D5.svg" alt="spaCy">
  <img src="https://img.shields.io/badge/Architecture-RAG-green.svg" alt="RAG">
  <img src="https://img.shields.io/badge/Status-MVP-brightgreen.svg" alt="Status">
</p>

**MVP d'Assistant d'Orientation avec RAG + LLM + Classification d'Intentions**

Ce projet est un **MVP complet** d'un conseiller intelligent capable d'accompagner un utilisateur dans son orientation professionnelle, de détecter ses besoins, d'analyser son profil, de rechercher des formations pertinentes (internes + RNCP) et de générer une réponse naturelle grâce à un **LLM**.

Il est développé pour **Madel Data Expertise** dans une logique de démonstration technique, d'architecture moderne et d'usage réel.

---

## Architecture du Pipeline

```mermaid
flowchart TB
    subgraph INPUT["Entrée Utilisateur"]
        A[Message Utilisateur]
    end

    subgraph INTENT["Classification d'Intentions"]
        B[IntentClassifier]
        B1[SentenceTransformers<br/>Embeddings]
        B2[SVM Classifier]
        B3[Entity Extraction<br/>spaCy FR]
        A --> B
        B --> B1
        B1 --> B2
        B2 --> C{Intent Détecté}
        B --> B3
    end

    subgraph RAG["Moteur RAG"]
        D[FormationSearch]
        D1[Prétraitement NLP<br/>NLTK + spaCy]
        D2[TF-IDF Vectorizer<br/>char_wb 3-6 grams]
        D3[Similarité Cosinus]
        D4[(Formations Internes<br/>Madel Data Expertise)]
        D5[(Fiches RNCP<br/>France Compétences)]
        C -->|search_formation| D
        D --> D1
        D1 --> D2
        D2 --> D3
        D3 --> D4
        D3 --> D5
    end

    subgraph CONTEXT["Enrichissement Contextuel"]
        E[UserContext]
        E1[Profil Utilisateur]
        E2[Historique Conversation]
        E3[Formations Consultées]
        E --> E1
        E --> E2
        E --> E3
    end

    subgraph LLM["Orchestrateur LLM"]
        F[MistralChat]
        F1[System Prompt<br/>Personnalisé]
        F2[Injection Contexte<br/>Intent + RAG + Profil]
        F3[Génération Réponse]
        C --> F
        D3 --> F2
        E --> F2
        F --> F1
        F1 --> F2
        F2 --> F3
    end

    subgraph OUTPUT["Sortie"]
        G[Réponse Contextualisée]
        F3 --> G
    end

    style INPUT fill:#e1f5fe
    style INTENT fill:#fff3e0
    style RAG fill:#e8f5e9
    style CONTEXT fill:#fce4ec
    style LLM fill:#ede7f6
    style OUTPUT fill:#e1f5fe
```

---

## Fonctionnalités principales

### 1. Détection d'intentions (Intent Classification)

Le système repose sur **SentenceTransformers** combiné à un **SVM (SVC)** et couvre près de **35 intents métiers** : recherche de formation, objectifs, conseils, prérequis, durée, prix, CV, reconversion, etc.

Ce module est utilisé pour router la requête vers le moteur de recherche, l'extraction de détails internes, ou directement le LLM.

### 2. Moteur RAG (Retrieval-Augmented Generation)

Le moteur de recherche utilise TF-IDF multigrammes (3–6 caractères) avec une recherche hybride interne + RNCP, basée sur la similarité cosinus. La recherche est contextualisée et normalisée, avec la capacité de renvoyer les formations internes Madel Data Expertise ainsi que les formations RNCP de France Compétences.

### 3. LLM Orchestrateur (Mistral / OpenAI compatible)

Le LLM assure la génération contextualisée, l'analyse du profil utilisateur et les conseils personnalisés. Il gère les requêtes imprécises ou vagues grâce à l'injection de contexte enrichi (search, intents, metadata).

---

## Architecture du projet

```
Counselor Bot MVP/
│
├── llm_driven_counselor.py      # Pipeline principal
├── formation_search.py          # Moteur TF-IDF / RAG
├── intent_classifier.py         # Classificateur d'intentions
├── mistral_client.py            # Wrapper API LLM
│
├── content/
│   ├── formations_internes.json # Catalogue interne Madel Data Expertise
│   └── rncp/
│       └── rncp.json            # Données RNCP
│
├── eval/
│   ├── rag_eval_set.json        # Dataset d'évaluation RAG
│   ├── intent_eval_set.json     # Dataset d'évaluation intents
│   ├── evaluate_rag.py          # Script d'évaluation RAG
│   ├── evaluate_intents.py      # Script d'évaluation intents
│   └── evaluation_report.md     # Rapport complet d'évaluation
│
└── utils/                       # (optionnel)
```

---

## Synthèse de l'Évaluation du MVP

L'application a été évaluée sur **deux axes majeurs** : la recherche de formations (RAG) et la classification d'intentions. Les résultats montrent que le MVP est **fiable et exploitable** pour une première version.

### 1. Résultats RAG (Retrieval)

| Métrique | Valeur |
|----------|--------|
| Hit@5 global | 0.93 |
| Hit@1 global | 0.67 |
| MRR | 0.76 |

93 % des requêtes reviennent avec une formation correcte dans le Top-5, et 67 % des requêtes ont la bonne formation en Top-1.

**Par type de source :**

| Source | Hit@1 | Hit@5 |
|--------|-------|-------|
| Formations Madel Data Expertise | 1.00 | 1.00 |
| RNCP | 0.17 | 0.83 |

Le moteur est parfait sur le catalogue interne. Pour les fiches RNCP, le rappel est bon mais le ranking reste à améliorer (comportement normal pour un TF-IDF sans reranking dense).

### 2. Résultats Intent Classification

| Métrique | Valeur |
|----------|--------|
| Accuracy Top-1 | 75 % |
| Top-3 Recall | 95 % |

Cela signifie que **95 % du temps**, la bonne intention est dans les 3 premières – excellent pour un pipeline hybride LLM.

### Conclusion de l'évaluation

Le pipeline « Intent → RAG → LLM » fonctionne avec une robustesse élevée pour un MVP. L'intent est correctement identifié dans 95 % des cas (Top-3), une formation pertinente est retrouvée dans 93 % des cas (Top-5), et l'expérience utilisateur est fluide, contextualisée et cohérente.

---

## Stack Technique et Compétences

Ce projet met en œuvre une architecture moderne utilisée en entreprise.

### Backend et Moteur

- **Python 3.10+**
- **Fast NLP** : SentenceTransformers, NLTK, spaCy (FR)
- **Scikit-Learn** : TF-IDF Vectorizer, SVC classifier, Cosine similarity
- **RAG Architecture** (retrieval augmentation)
- **JSON Document Store**
- **Regex NLP** / Nettoyage textuel
- **Pipeline LLM**

### LLM

- Mistral API (ou OpenAI-compatible)
- Modèles adaptés au français
- Prompt engineering structuré
- Injection dynamique de contexte

### Compétences mobilisées

- Machine Learning (NLP)
- Classification multi-intents
- Vectorisation texte avancée
- Information Retrieval
- RAG Systems (retrieval + generation)
- Data Engineering léger (ETL JSON)
- API design et orchestration
- Évaluations IR/NLP (Hit@k, MRR, report sklearn)
- Architecture logicielle

---

## Installation

### 1. Cloner le projet

```bash
git clone https://github.com/<ton_repo>/Counselor-Bot-MVP.git
cd Counselor-Bot-MVP
```

### 2. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 3. Ajouter la clé API LLM dans .env

Créer un fichier `.env` :

```ini
LLM_API_KEY=ta_clé_ici
```

---

## Exécution

```bash
python llm_driven_counselor.py
```

Lancement :

```
=== CONSEILLER – Madel Data Expertise ===
Tape 'quit' pour quitter
```

---

## Évaluations (optionnelles)

```bash
# Évaluation RAG
python eval/evaluate_rag.py

# Évaluation intents
python eval/evaluate_intents.py
```

Tous les résultats sont stockés dans `eval/evaluation_report.md`.

---

## Roadmap (post-MVP)

- Ajouter un BM25 + embeddings denses pour un RAG hybride
- Intégrer un reranker cross-encoder
- Développer une API FastAPI pour le déploiement
- Interface web (React / Angular)
- Enrichir les formations internes
- Intégration CRM (HubSpot / Airtable)

---

## Conclusion

Ce projet démontre la faisabilité d'un assistant d'orientation intelligent, combinant classification NLP, RAG et génération LLM. Le système est fonctionnel, réaliste et stable, tout en restant léger et compréhensible.

Il constitue une excellente base technique pour une version entreprise de Madel Data Expertise.

---
<p align="center">
  <strong>Auteur : Madel Data Expertise</strong><br/>
  <em>Solutions Data et Intelligence Artificielle</em><br/><br/>
  <a href="https://www.linkedin.com/in/mohd2adel/" target="_blank">
    <img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white"/>
  </a>
  <a href="https://github.com/MohdSarar" target="_blank">
    <img src="https://img.shields.io/badge/GitHub-171515?style=for-the-badge&logo=github&logoColor=white"/>
  </a>
</p>
