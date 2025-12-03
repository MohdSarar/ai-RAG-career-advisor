import json
import os
import sys
from collections import defaultdict

# Pour pouvoir importer formation_search depuis la racine du projet
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from formation_search import FormationSearch


def load_eval_set(path="rag_eval_set.json"):
    full_path = os.path.join(os.path.dirname(__file__), path)
    with open(full_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_id(fiche):
    """
    Normalise l'ID d'une fiche : RNCPxxxx ou INT-x, etc.
    """
    return fiche.get("ID") or fiche.get("id") or ""


def get_title(fiche):
    return fiche.get("titre") or fiche.get("TITRE") or fiche.get("title") or ""


def get_source_type(fiche):
    """
    Détecte la source :
    - 'internal' si _source == 'internal'
    - 'rncp' si l'ID commence par 'RNCP'
    - 'unknown' sinon
    """
    if fiche.get("_source") == "internal":
        return "internal"
    fid = get_id(fiche)
    if isinstance(fid, str) and fid.upper().startswith("RNCP"):
        return "rncp"
    return "unknown"


def match_expected(result_fiche, expected_ids, expected_titles):
    """
    Retourne True si la fiche correspond aux IDs ou titres attendus.
    - expected_ids : liste d'IDs officiels (INT-1, RNCPxxxxx, etc.)
    - expected_titles : liste de fragments de titres attendus (insensibles à la casse)
    """
    rid = get_id(result_fiche).lower()
    rtitle = get_title(result_fiche).lower()

    if expected_ids:
        for eid in expected_ids:
            if eid.lower() == rid:
                return True

    if expected_titles:
        for t in expected_titles:
            if t.lower() in rtitle:
                return True

    return False


def evaluate_retrieval(k=5):
    print("\n=== ÉVALUATION RAG (Retrieval) – métriques enrichies ===")

    # Charger le moteur RAG sur les deux sources
    fs = FormationSearch([
        r"content/formations_internes.json",
        r"content/rncp/rncp.json"
    ])

    eval_data = load_eval_set()
    total = len(eval_data)

    # Métriques globales
    hits_at_k = 0
    hits_at_1 = 0
    mrr_sum = 0.0

    # Breakdown par source attendue
    by_expected_source = defaultdict(lambda: {
        "count": 0,
        "hits_at_k": 0,
        "hits_at_1": 0,
        "mrr_sum": 0.0
    })

    # Quelques exemples détaillés à logguer
    detailed_logs = []

    for sample in eval_data:
        query = sample["query"]
        expected_ids = [e for e in sample.get("expected_ids", []) if e]
        expected_titles = [t for t in sample.get("expected_titles", []) if t]
        expected_source = sample.get("expected_source", "any")

        by_expected_source[expected_source]["count"] += 1

        results = fs.search(query, k=k)

        rank = None
        rank1_match = False

        for i, (fiche, score) in enumerate(results):
            if match_expected(fiche, expected_ids, expected_titles):
                rank = i + 1
                if i == 0:
                    rank1_match = True
                break

        if rank is not None:
            hits_at_k += 1
            mrr_sum += 1.0 / rank

            by_expected_source[expected_source]["hits_at_k"] += 1
            by_expected_source[expected_source]["mrr_sum"] += 1.0 / rank

            if rank1_match:
                hits_at_1 += 1
                by_expected_source[expected_source]["hits_at_1"] += 1

        else:
            # Garder une trace des flops pour debug
            top_titles = [get_title(f) for (f, _) in results]
            detailed_logs.append({
                "query": query,
                "expected_ids": expected_ids,
                "expected_titles": expected_titles,
                "top_results": top_titles
            })

    # ====== AFFICHAGE GLOBAL ======
    print(f"\nNombre total de requêtes : {total}")
    print(f"Hit@{k} (au moins une bonne réponse dans le top {k}) : {hits_at_k / total:.2f}")
    print(f"Hit@1 (bonne réponse en #1) : {hits_at_1 / total:.2f}")
    print(f"MRR (Mean Reciprocal Rank) : {mrr_sum / total:.2f}")

    # ====== BREAKDOWN PAR SOURCE ATTENDUE ======
    print("\n--- Détails par type de source attendue ---")
    for src, stats in by_expected_source.items():
        if stats["count"] == 0:
            continue
        c = stats["count"]
        print(f"\nSource attendue : {src}")
        print(f"  Nombre de requêtes : {c}")
        print(f"  Hit@{k} : {stats['hits_at_k'] / c:.2f}")
        print(f"  Hit@1  : {stats['hits_at_1'] / c:.2f}")
        print(f"  MRR    : {stats['mrr_sum'] / c:.2f}")

    # ====== EXEMPLES D'ÉCHECS POUR DEBUG ======
    if detailed_logs:
        print("\n--- Exemples de requêtes mal récupérées (pour debug) ---")
        for ex in detailed_logs[:5]:
            print(f"\n❌ Query : {ex['query']}")
            print(f"   Attendu IDs     : {ex['expected_ids']}")
            print(f"   Attendu titres  : {ex['expected_titles']}")
            print(f"   Top résultats   : {ex['top_results']}")


if __name__ == "__main__":
    # Tu peux jouer sur k=5, k=10, etc.
    evaluate_retrieval(k=5)
