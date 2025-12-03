import json
import os
import sys
from collections import Counter

# Pour pouvoir importer intent_classifier depuis la racine
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from intent_classifier import IntentClassifier
from sklearn.metrics import classification_report


def load_eval_set(path="intent_eval_set.json"):
    full_path = os.path.join(os.path.dirname(__file__), path)
    with open(full_path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_intents(k_top: int = 3):
    print("\n=== ÉVALUATION DU CLASSIFIEUR D'INTENTS ===")

    clf = IntentClassifier()
    if clf.model is None:
        print("⚠️ Impossible de charger intent_model.pkl, évaluation annulée.")
        return

    eval_data = load_eval_set()

    y_true = []
    y_pred = []
    topk_hit = 0

    errors = []

    for sample in eval_data:
        text = sample["utterance"]
        expected = sample["expected_intent"]

        intent, conf = clf.predict(text)
        top_k = clf.predict_top_k(text, k=k_top)

        y_true.append(expected)
        y_pred.append(intent)

        # Top-k hit
        predicted_intents_topk = [it[0] for it in top_k]
        if expected in predicted_intents_topk:
            topk_hit += 1
        else:
            errors.append({
                "utterance": text,
                "expected": expected,
                "predicted": intent,
                "confidence": round(conf, 3),
                "top_k": [(i, float(round(c, 3))) for (i, c) in top_k]
            })

    n = len(eval_data)
    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / n
    topk_recall = topk_hit / n

    print(f"\nNombre de phrases testées : {n}")
    print(f"Accuracy (Top-1) : {accuracy:.2f}")
    print(f"Top-{k_top} Recall (intent correcte dans le Top-{k_top}) : {topk_recall:.2f}")

    print("\n--- Rapport de classification détaillé ---")
    print(classification_report(y_true, y_pred, digits=3))

    # Quelques stats sur les erreurs
    if errors:
        print("\n--- Exemples d'erreurs (max 10) ---")
        for e in errors[:10]:
            print(f"\n❌ \"{e['utterance']}\"")
            print(f"   Attendu   : {e['expected']}")
            print(f"   Prédit    : {e['predicted']} (conf={e['confidence']})")
            print(f"   Top-{k_top}: {e['top_k']}")

        # Intentions les plus souvent mal prédites
        miss_counts = Counter(e["expected"] for e in errors)
        print("\nIntentions les plus problématiques :")
        for intent, cnt in miss_counts.most_common(5):
            print(f"  - {intent} : {cnt} erreurs")


if __name__ == "__main__":
    evaluate_intents(k_top=3)
