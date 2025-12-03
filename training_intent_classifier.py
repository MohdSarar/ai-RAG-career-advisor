"""
intent_trainer_advanced.py
--------------------------
Entraîne un classificateur d'intentions à partir d'intents.json.
Supporte embeddings vectoriels (Sentence Transformers) OU fallback TF-IDF+SVM.
Version optimisée pour éviter les blocages pendant l'entraînement.
"""
import json, joblib, logging, re, os, time
import numpy as np
from sklearn.svm import SVC, LinearSVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.calibration import CalibratedClassifierCV

# Logging avancé
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("intent_training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("intent_trainer")

# Import Sentence Transformers si possible
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
    logger.info("Sentence Transformers disponible.")
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("Sentence Transformers non disponible, fallback sur TF-IDF.")

# Import spaCy (optionnel, pour future extension)
try:
    import spacy
    SPACY_AVAILABLE = True
    logger.info("spaCy disponible.")
except ImportError:
    SPACY_AVAILABLE = False
    logger.warning("spaCy non disponible.")

EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
INTENTS_FILE = "intents.json"
MODEL_FILE = "intent_model.pkl"

class IntentTrainer:
    def __init__(self, intents_path=INTENTS_FILE, force_tfidf=False, max_augmentation_factor=3):
        self.intents_path = intents_path
        self.force_tfidf = force_tfidf
        self.max_augmentation_factor = max_augmentation_factor  # Limite l'augmentation
        self.use_embeddings = SENTENCE_TRANSFORMERS_AVAILABLE and not force_tfidf
        
        # Charger intents
        with open(intents_path, encoding="utf-8") as f:
            self.intents = json.load(f)["intents"]
        logger.info(f"{len(self.intents)} intentions chargées depuis {intents_path}")

        # Embedding model
        self.embedding_model = None
        if self.use_embeddings:
            logger.info(f"Chargement du modèle d'embeddings {EMBEDDING_MODEL_NAME}...")
            self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    def _preprocess_text(self, text):
        """Prétraitement minimal : minuscules, accents, ponctuation."""
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        return text

    def _augment_data(self, patterns):
        """Augmentation limitée des patterns pour éviter l'explosion de données."""
        augmented = list(patterns)
        augmentation_count = 0
        
        for pattern in patterns[:]:  # Copie pour éviter de modifier pendant l'itération
            if augmentation_count >= len(patterns) * (self.max_augmentation_factor - 1):
                break
                
            # Ajout de ponctuation (limite à 1 variation)
            if pattern and not pattern.endswith('?') and augmentation_count < len(patterns) * (self.max_augmentation_factor - 1):
                augmented.append(pattern + '?')
                augmentation_count += 1
            
            # Suppression des accents (limite à 1 variation)
            accents = {'é': 'e', 'è': 'e', 'ê': 'e', 'à': 'a', 'ù': 'u', 'î': 'i', 'ô': 'o'}
            pattern_no_accents = pattern
            for acc, repl in accents.items():
                pattern_no_accents = pattern_no_accents.replace(acc, repl)
            
            if pattern_no_accents != pattern and augmentation_count < len(patterns) * (self.max_augmentation_factor - 1):
                augmented.append(pattern_no_accents)
                augmentation_count += 1
        
        logger.debug(f"Augmentation: {len(patterns)} → {len(augmented)} patterns")
        return augmented

    def _prepare_training_data(self):
        """Génère X (textes) et y (labels) avec augmentation contrôlée."""
        X, y = [], []
        total_original = 0
        total_augmented = 0
        
        for intent in self.intents:
            tag = intent["tag"]
            patterns = intent.get("patterns", [])
            total_original += len(patterns)
            
            augmented = self._augment_data(patterns)
            total_augmented += len(augmented)
            
            for pattern in augmented:
                proc = self._preprocess_text(pattern)
                if proc:
                    X.append(proc)
                    y.append(tag)
        
        logger.info(f"Augmentation: {total_original} patterns originaux → {total_augmented} patterns augmentés")
        return X, y

    def train(self, output_path=MODEL_FILE, test_size=0.2):
        logger.info("Préparation des données...")
        start_time = time.time()
        
        X, y = self._prepare_training_data()
        if not X:
            logger.error("Aucune donnée d'entraînement disponible.")
            return False

        logger.info(f"{len(X)} exemples générés ({len(set(y))} intentions). Split train/test...")
        
        # Encoder les labels pour la performance
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, stratify=y_encoded, random_state=42
        )

        if self.use_embeddings:
            logger.info("Encodage avec Sentence Transformers...")
            embedder = self.embedding_model
            
            # Encodage par batch pour gérer la mémoire
            batch_size = 32
            X_train_vec = embedder.encode(X_train, batch_size=batch_size, show_progress_bar=True)
            X_test_vec = embedder.encode(X_test, batch_size=batch_size, show_progress_bar=True)
            
            logger.info(f"Dimensions des embeddings: {X_train_vec.shape}")
            
            # Utiliser LinearSVC pour la performance (beaucoup plus rapide)
            # ou SVC avec des paramètres optimisés
            if len(X_train) > 10000:  # Changed threshold to force SVC with predict_proba
                logger.info("Dataset large détecté, utilisation de LinearSVC avec CalibratedClassifierCV pour les probabilités...")
                base_clf = LinearSVC(
                    dual=False,  # Plus rapide pour de nombreux échantillons
                    max_iter=2000,  # Limite les itérations
                    C=1.0,
                    class_weight='balanced',
                    verbose=1  # Affiche la progression
                )
                # Wrapper pour ajouter predict_proba
                clf = CalibratedClassifierCV(base_clf, cv=3)
            else:
                logger.info("Entraînement SVM avec paramètres optimisés...")
                clf = SVC(
                    kernel='linear',
                    C=1.0,  # Vous pouvez ajuster ce paramètre
                    probability=True,
                    class_weight='balanced',
                    cache_size=1000,  # Augmente le cache pour la performance
                    max_iter=1000,  # Limite les itérations pour éviter les blocages
                    verbose=True  # Affiche la progression
                )
            
            # Entraînement avec monitoring du temps
            train_start = time.time()
            logger.info("Début de l'entraînement SVM...")
            clf.fit(X_train_vec, y_train)
            train_duration = time.time() - train_start
            logger.info(f"Entraînement terminé en {train_duration:.2f} secondes")
            
            # Prédictions
            y_pred = clf.predict(X_test_vec)
            
            model = {
                "classifier": clf,
                "embedder_name": EMBEDDING_MODEL_NAME,
                "label_encoder": label_encoder
            }
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.pipeline import Pipeline
            
            logger.info("TF-IDF + LinearSVC avec CalibratedClassifierCV (pas d'embeddings)...")
            
            # Utiliser LinearSVC avec CalibratedClassifierCV pour les probabilités
            base_clf = LinearSVC(
                dual=False,
                max_iter=1000,
                C=1.0,
                class_weight='balanced',
                verbose=1
            )
            
            pipeline = Pipeline([
                ('tfidf', TfidfVectorizer(
                    ngram_range=(1,2),
                    max_features=3000,  # Réduit pour la performance
                    sublinear_tf=True,
                    strip_accents='unicode',
                    stop_words='french'
                )),
                ('clf', CalibratedClassifierCV(base_clf, cv=3))
            ])
            
            train_start = time.time()
            logger.info("Début de l'entraînement du pipeline...")
            pipeline.fit(X_train, y_train)
            train_duration = time.time() - train_start
            logger.info(f"Entraînement terminé en {train_duration:.2f} secondes")
            
            y_pred = pipeline.predict(X_test)
            
            model = {
                "pipeline": pipeline,
                "label_encoder": label_encoder
            }

        # Décoder les prédictions pour le rapport
        y_test_decoded = label_encoder.inverse_transform(y_test)
        y_pred_decoded = label_encoder.inverse_transform(y_pred)
        
        logger.info("Classification report:\n" + classification_report(y_test_decoded, y_pred_decoded, digits=3))
        
        # Afficher des statistiques de performance
        total_duration = time.time() - start_time
        logger.info(f"Temps total d'entraînement: {total_duration:.2f} secondes")
        logger.info(f"Nombre d'échantillons d'entraînement: {len(X_train)}")
        logger.info(f"Nombre d'échantillons de test: {len(X_test)}")
        
        logger.info(f"Sauvegarde du modèle dans {output_path}...")
        joblib.dump(model, output_path)
        logger.info("Entraînement terminé avec succès!")
        
        return True

if __name__ == "__main__":
    # Vous pouvez forcer TF-IDF si les embeddings sont trop lents
    # trainer = IntentTrainer(force_tfidf=True)
    
    # Ou limiter l'augmentation des données
    trainer = IntentTrainer(max_augmentation_factor=2)
    
    trainer.train()