# Évaluation du Système — Counselor Bot MVP

**Intent Classification + Retrieval-Augmented Generation (RAG)**

Madel Data Expertise — 2025

---

## 1. Introduction

Ce document présente l'évaluation du système d'orientation « Counselor Bot MVP », conçu pour accompagner des utilisateurs dans leur parcours d'orientation et de reconversion professionnelle, en particulier sur les métiers de la data et les formations associées.

Le système repose sur trois composants principaux :

- **Un classificateur d'intentions** (Intent Classifier) basé sur des embeddings de phrases (SentenceTransformers) et un classifieur SVM (SVC de scikit-learn).
- **Un moteur de recherche de formations** (RAG – Retrieval-Augmented Generation) fondé sur un index TF-IDF de type *char_wb* 3–6 grammes, une similarité cosinus, et des données structurées issues des formations internes Madel Data Expertise et des fiches RNCP (France Compétences).
- **Un LLM orchestrateur** (Mistral) utilisé pour reformuler, contextualiser et produire des réponses finales adaptées au profil utilisateur.

L'objectif de cette évaluation est de mesurer, de manière quantitative et qualitative, la robustesse des deux composants clés du pipeline :

1. **Retrieval (moteur RAG)** : capacité à retrouver les bonnes formations.
2. **Classification d'intentions** : capacité à identifier correctement ce que l'utilisateur veut.

Ces résultats permettent ensuite d'argumenter sur la fiabilité globale du système dans un contexte de MVP.

---

## 2. Évaluation du Retrieval (RAG)

### 2.1. Corpus et moteur de recherche

Le moteur de recherche est implémenté dans la classe `FormationSearch` et indexe deux types de sources :

**Formations internes Madel Data Expertise** — Issues du fichier `formations_internes.json`, contenant des formations telles que : Parcours Data Analyst, Power BI, Cloud Azure, SQL / NoSQL, ETL / Intégration de données, Machine Learning, Deep Learning, Python Data Visualisation, Intelligence Artificielle, etc.

**Fiches RNCP (France Compétences)** — Issues du fichier `rncp.json`, comprenant des centaines de fiches RNCP réelles, par exemple : RNCP38565 – Accompagnant éducatif petite enfance, RNCP39510 – Constructeur d'ouvrages en béton armé, RNCP28573 – BPJEPS éducateur sportif, RNCP21215 – Licence professionnelle génie civil, RNCP30596 – Master mention Informatique, RNCP31486 – Titre d'ingénieur ENSEA, etc.

Le moteur utilise un **TF-IDF Vectorizer** configuré en `char_wb` n-grams (3 à 6 caractères), une **similarité cosinus** pour classer les formations, un **cache TF-IDF** sérialisé pour accélérer les tests, et un prétraitement linguistique français (lemmatisation, stopwords, etc.).

### 2.2. Protocole d'évaluation

Un jeu d'évaluation RAG `rag_eval_set.json` a été créé dans le sous-répertoire `eval/`. Il contient **15 requêtes** réalistes d'utilisateurs, avec pour chacune : `query` (la question en langage naturel), `expected_ids` (identifiants internes ou RNCP attendus), `expected_titles` (fragments de titres attendus), `expected_source` (`internal` ou `rncp`), et une note explicative.

La répartition est la suivante : **9 requêtes** ciblant des **formations internes** Madel Data Expertise (par exemple : « je veux me reconvertir comme data analyst avec un parcours complet », « formation pour apprendre Power BI pour faire des tableaux de bord », « je veux comprendre le machine learning et entraîner des modèles prédictifs ») et **6 requêtes** ciblant des **fiches RNCP** spécifiques (par exemple : « je voudrais travailler en crèche ou école maternelle avec un diplôme reconnu », « je veux un CAP pour travailler sur des chantiers en béton armé », « je voudrais devenir éducateur sportif avec un diplôme professionnel », « je cherche un master informatique pour devenir ingénieur d'étude et développement »).

Le script `evaluate_rag.py` lance `FormationSearch.search(query, k=5)`, cherche si une formation attendue apparaît dans les `k` premiers résultats, et calcule des métriques standard d'IR (Information Retrieval).

### 2.3. Métriques utilisées

Les métriques suivantes ont été calculées :

- **Hit@k** (ou Recall@k) : Proportion de requêtes pour lesquelles au moins une formation « correcte » est présente dans le top-k.
- **Hit@1** : Cas particulier où la formation correcte est en première position.
- **MRR** (Mean Reciprocal Rank) : Moyenne de `1 / rang` de la première bonne réponse (1.0 = toujours en #1, ~0.5 = souvent en #2, etc.).

Ces métriques sont calculées globalement, puis **par type de source** (`internal` vs `rncp`).

### 2.4. Résultats globaux

Pour `k = 5`, le script renvoie :

| Métrique | Valeur |
|----------|--------|
| Nombre total de requêtes | 15 |
| Hit@5 (au moins une bonne réponse dans le top 5) | 0.93 |
| Hit@1 (bonne réponse en #1) | 0.67 |
| MRR (Mean Reciprocal Rank) | 0.76 |

**Interprétation :**

Dans 93 % des cas, le moteur trouve au moins une formation correcte dans les 5 premiers résultats. Dans 67 % des cas, la bonne formation est directement en position #1. Le MRR de 0.76 indique que, en moyenne, la première bonne réponse se situe plutôt très haut dans la liste.

Pour un moteur basé uniquement sur TF-IDF, sans embeddings denses ni reranking par LLM, ces résultats sont déjà très satisfaisants, surtout dans un contexte de MVP.

### 2.5. Résultats par type de source

Le script `evaluate_rag.py` fournit aussi un breakdown par source attendue.

#### 2.5.1. Formations internes (`internal`)

| Métrique | Valeur |
|----------|--------|
| Nombre de requêtes | 9 |
| Hit@5 | 1.00 |
| Hit@1 | 1.00 |
| MRR | 1.00 |

Sur les formations internes Madel Data Expertise, la bonne formation est toujours retrouvée et elle est toujours en position #1. Le système est parfait sur ce périmètre.

**Conclusion :** Pour les formations internes, le moteur de recherche est exemplaire.

#### 2.5.2. Fiches RNCP (`rncp`)

| Métrique | Valeur |
|----------|--------|
| Nombre de requêtes | 6 |
| Hit@5 | 0.83 |
| Hit@1 | 0.17 |
| MRR | 0.40 |

Sur les requêtes RNCP, dans 83 % des cas, la fiche RNCP attendue est présente dans le Top-5. Dans 17 % seulement, elle est immédiatement en Top-1. Le MRR = 0.40 indique que la bonne fiche se trouve souvent vers la 3e–4e position.

**Conclusion :** Le moteur reconnaît bien le domaine (sport, petite enfance, BTP, informatique, etc.), mais ne positionne pas toujours la fiche officielle exacte en tête.

### 2.6. Exemple d'échec typique

Exemple rapporté par `evaluate_rag.py` :

```
Query : je voudrais devenir éducateur sportif avec un diplôme professionnel
Attendu IDs     : ['RNCP28573']
Attendu titres  : ["Brevet Professionnel de la Jeunesse, de l'Éducation Populaire et du Sport"]
Top résultats   : [
   "Droit, économie et gestion -- mention Droit et administration des organisations -- spécialité droit et économie du sport",
   "mention Activité Physique Adaptée et Santé",
   "Domaine : Sciences Humaines et Sociales -- Mention : Activités Sportives -- Spécialité : Développement social et médiation par le sport",
   "Métiers de l'enseignement, de l'éducation et de la formation (MEEF), encadrement éducatif",
   "Domaine : Sciences humaines et sociales / Sciences, Technologie, Santé -- Mention : STAPS : Management du Sport"
]
```

Les résultats sont proches du domaine (sport, santé, STAPS, MEEF) mais ne correspondent pas exactement au BPJEPS attendu.

---

## 3. Évaluation du Classificateur d'Intentions

### 3.1. Modèle et données

Le classificateur d'intentions utilise SentenceTransformers pour calculer des embeddings de phrases, un SVC (Support Vector Classifier) pour la classification, et un LabelEncoder pour mapper les labels d'intent vers des entiers.

Les intents sont définis dans `intents.json` et couvrent un large éventail de fonctions :

- **Intents de conversation :** `greeting`, `goodbye`, `thanks`, `help`, `confirmation`, `negation`, `continuation`, etc.
- **Intents de profil :** `profile_name`, `profile_age`, `profile_situation`, `profile_objective`.
- **Intents de recherche et de détails sur les formations :** `search_formation`, `formation_select`, `formation_details_objectives`, `formation_details_public`, `formation_details_price`, `formation_details_duration`, `formation_details_location`, `formation_details_inscription`, `info_certif`, `info_prerequests`.
- **Intents de conseil :** `advice_reconversion`, `advice_cv`, `advice_interview`, `advice_motivation_letter`, `advice_job_search`, `advice_skills_assessment`, `advice_financing`, `advice_entrepreneurship`.
- **Intents supplémentaires :** `job_info`, `sector_info`, `filtered_search`, `compare_formations`, `report`, `other_questions`, `unclear`, etc.

### 3.2. Protocole d'évaluation

Un fichier `intent_eval_set.json` a été préparé avec 59 phrases couvrant l'ensemble de ces intentions. Chaque entrée comporte `utterance` (la phrase test) et `expected_intent` (l'intent attendu).

Le script `evaluate_intents.py` charge le modèle `IntentClassifier`, puis pour chaque phrase prédit l'intent top-1 et récupère aussi le Top-3 intents (avec leurs scores). Il calcule ensuite l'accuracy top-1, le Top-3 recall, un rapport de classification détaillé (sklearn), et une liste d'erreurs significatives.

### 3.3. Résultats globaux

| Métrique | Valeur |
|----------|--------|
| Nombre de phrases testées | 59 |
| Accuracy (Top-1) | 0.75 |
| Top-3 Recall (intent correcte dans le Top-3) | 0.95 |

**Interprétation :**

Dans 75 % des cas, l'intent prédit en top-1 est correct. Dans 95 % des cas, l'intent correct est au moins présent dans le Top-3.

Pour un modèle multi-classes, avec beaucoup d'intents différents et peu d'exemples par classe, ces résultats sont considérés comme très bons pour un MVP.

### 3.4. Warnings sklearn

Plusieurs warnings sont affichés, du type :

```
The number of unique classes is greater than 50% of the number of samples.
Precision is ill-defined and being set to 0.0 in labels with no predicted samples.
```

Ils s'expliquent par un nombre d'intents élevé par rapport au nombre total d'exemples (59), certaines classes avec peu d'exemples (support = 1 ou 2), voire des intents présents dans le modèle mais absents dans le jeu de test.

Cela n'invalide pas l'évaluation, mais rappelle que les métriques par classe doivent être interprétées avec prudence.

### 3.5. Observations détaillées

Le rapport de classification montre que de nombreux intents sont prédits parfaitement sur ce jeu d'éval : `advice_cv`, `advice_interview`, `advice_motivation_letter`, `compare_formations`, `confirmation`, `continuation`, `filtered_search`, `formation_details_duration`, `formation_details_inscription`, `formation_details_objectives`, `formation_select`, `goodbye`, `profile_age`, `profile_name`, `report`, `sector_info`, `thanks`, `other_questions`, etc.

Certaines classes restent plus difficiles : `advice_entrepreneurship` parfois confondue avec `profile_objective`, `formation_details_location` parfois mal reconnue si la phrase ressemble à une recherche générale, `info_prerequests` sous-représentée en exemples, `search_formation` / `profile_objective` / `unclear` proches sémantiquement.

### 3.6. Exemples d'erreurs significatives

**Objectif vs recherche de formation**

- Utterance : « mon objectif c'est de travailler dans l'IA »
- Attendu : `profile_objective`
- Prédit : `other`
- Top-3 : `search_formation`, `info_prerequests`

Le modèle interprète cela comme une demande de formation plutôt qu'une simple déclaration d'objectif.

**Localisation de la formation**

- Utterance : « c'est où la formation, en ligne ou en présentiel ? »
- Attendu : `formation_details_location`
- Prédit : `other`
- Top-3 : `search_formation`

Le modèle manque d'exemples sur les phrases de type « en ligne / présentiel / à distance ». Une augmentation des données d'entraînement sur cet intent est une piste claire d'amélioration.

**Entrepreneuriat**

- Utterance : « je veux créer mon entreprise dans la data »
- Attendu : `advice_entrepreneurship`
- Prédit : `profile_objective`

La phrase peut raisonnablement être vue comme un objectif de long terme ou une demande d'accompagnement sur la création d'entreprise.

---

## 4. Analyse Globale du Pipeline (Intent → RAG → LLM)

### 4.1. Récapitulatif des chiffres clés

| Module | Résultat principal |
|--------|-------------------|
| Intent Classification (Top-1) | Accuracy = 0.75 |
| Intent Classification (Top-3) | Recall Top-3 = 0.95 |
| RAG Global | Hit@5 = 0.93, Hit@1 = 0.67, MRR = 0.76 |
| RAG Formations internes | Hit@5 = 1.00, Hit@1 = 1.00, MRR = 1.00 |
| RAG RNCP | Hit@5 = 0.83, Hit@1 = 0.17, MRR = 0.40 |

### 4.2. Interprétation pipeline

On peut en déduire que dans la grande majorité des cas, le système identifie correctement l'intention utilisateur dans le Top-3 (95 %) et retrouve une formation pertinente dans le Top-5 (93 %).

Sur les formations internes, le pipeline est quasi parfait : l'intent est reconnu, la bonne formation est en #1, et le LLM dispose d'un contexte structuré de haute qualité.

Les faiblesses se concentrent sur des intents peu représentés ou ambigus, ainsi que sur le ranking précis de certaines fiches RNCP.

**Conclusion :** Le MVP est solide. Le pipeline Intent → RAG → LLM fonctionne de manière fiable pour la grande majorité des scénarios métier.

---

## 5. Limites et Pistes d'Amélioration

### 5.1. Intent Classification

Augmenter le nombre d'exemples d'entraînement pour `advice_entrepreneurship`, `formation_details_location`, `info_prerequests`, et `search_formation` vs `profile_objective`.

Ajouter des phrases réellement ambiguës dans le training pour améliorer la robustesse.

Envisager un reranking LLM des intents les plus probables, ou une logique métier : si le Top-1 est incertain, interroger le LLM avec plusieurs intents candidats.

### 5.2. RAG et RNCP

Introduire une hybrid search combinant BM25 + embeddings (par exemple, SentenceTransformers) ou TF-IDF + embeddings denses avec pondération.

Ajouter un reranking sémantique des Top-20 résultats via un cross-encoder ou un jugement LLM.

Intégrer des règles métier : si la requête contient « CAP » → privilégier les RNCP de niveau 3, si la requête contient « master » → privilégier les RNCP de niveau 7, si « éducateur sportif » → privilégier les BPJEPS, etc.

---

*Document généré dans le cadre de l'évaluation du Counselor Bot MVP — Madel Data Expertise, 2025.*