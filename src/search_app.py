import pandas as pd
import chromadb
from sentence_transformers import CrossEncoder

print("Cargando el Dataframe de los articulos")
df = pd.read_pickle("../data/ai_papers_with_embeddings.pkl")
df.set_index("id", inplace = True) # Lo establecemos como ID para busquedas mas rapidas

print("Conetamos con la base de datos de ChromaDB")
client = chromadb.PersistentClient(path="../data/chroma_db")
collection = client.get_collection(name = "arxiv_papers")

print("Cargando el modelo Cross-Encoder...")
cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# Busqueda lexica
def lexical_search(query, dataframe, n_results=20):
    matches = dataframe[dataframe["abstract"].str.contains(query, case=False)] # no se distingue M y m
    return matches.head(n_results).index.tolist() # devolvemos los indices

# Se combina ambas busquedas
def hybrid_search(query, n_results = 20):
    # Busqueda semantica
    vector_results = collection.query(query_texts=[query], n_results=n_results)
    vector_ids = vector_results["ids"][0]

    # Busqueda lexica
    lexical_ids = lexical_search(query, df, n_results=n_results)

    # Combinamos y duplicamos
    combined_ids = vector_ids + lexical_ids
    unique_ids = list(dict.fromkeys(combined_ids))

    return unique_ids[:n_results]

# Hacemos re-rank
def rerank_results(query, document_ids):
    print(f"Re-clasificando {len(document_ids)} documentos")
    abstracts = df.loc[document_ids]["abstract"].tolist() # obtiene los documentos
    
    # creamos pares de [pregunta, resumen] para el modelo
    pairs = [[query, abstract] for abstract in abstracts]

    # Calculamos las puntuaciones relevantes
    scores = cross_encoder.predict(pairs, show_progress_bar = True)

    # Combinar IDs, puntuaciones y resumenes para ordenarlos
    results = list(zip(document_ids, scores, abstracts))
    results.sort(key=lambda x: x[1], reverse = True) # Ordenamos por puntuacion descendente{
    return results

# Probamos La aplicacion completa
if __name__ == "__main__":
    test_query = "advanced techniques in genetic algorithms for optimization"

    # Obtenemos los resultados iniciales con la busqueda hibrida
    initial_result_ids = hybrid_search(test_query)
    print(f"\nResultado de la busqueda hibrida (para: {test_query}): ")
    print(initial_result_ids)

    # Re-clasificamos los resultados
    rerank_results = rerank_results(test_query, initial_result_ids)

    # Resultado final
    for doc_id, score, abstract in rerank_results[:5]: # mostramos los 5 mejores
        print(f"ID: {doc_id} | Puntuación: {score:.4f}")
        print(f"Resumen: {abstract[:250]}...")
        print("-"*20)