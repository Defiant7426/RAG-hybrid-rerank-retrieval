import json
from search_app import df, hybrid_search, rerank_results

with open("../data/gold_set.json", "r") as f:
    gold_set = json.load(f)
print("Gold set cargado")

def calculate_precision_at_k(retrieved_ids, expected_ids, k):
    top_k_ids = retrieved_ids[:k]
    correct_hits = len(set(top_k_ids) & set(expected_ids))
    return (correct_hits / k) if k > 0 else 0.0

k = 5
total_precision_before = 0.0
total_precision_after = 0.0

for item in gold_set.values():
    question = item["question"]
    expected_ids = item["expected_ids"]

    print(f"\nEvaluando pregunta: {question}\n")

    hybrid_ids = hybrid_search(question, n_results=max(k, 20))  
    precision_before = calculate_precision_at_k(hybrid_ids, expected_ids, k)
    total_precision_before += precision_before
    print(f"Resultados (Hibrido): {hybrid_ids[:k]}")
    print(f"Precision (antes del Re-Rank): {precision_before:.2f}")

    reranked_list = rerank_results(question, hybrid_ids)
    reranked_ids = [doc_id for (doc_id, _score, _abstract) in reranked_list]
    precision_after = calculate_precision_at_k(reranked_ids, expected_ids, k)
    total_precision_after += precision_after
    print(f"Resultados (Re-rank): {reranked_ids[:k]}")
    print(f"Precision (despues de rerank): {precision_after:.2f}")

# Promedios
num_queries = len(gold_set)
avg_precision_before = total_precision_before / num_queries if num_queries else 0.0
avg_precision_after = total_precision_after / num_queries if num_queries else 0.0

print("\n Resultados:")
print(f"Precision Promedio (antes de rerank): {avg_precision_before:.2%}")
print(f"Precision Promedio (despues de rerank): {avg_precision_after:.2%}")
