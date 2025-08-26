import pandas as pd
import chromadb
import math

print("Cargando dataframe con los embedings")
df = pd.read_pickle("../data/ai_papers_with_embeddings.pkl")

client = chromadb.PersistentClient(path="../data/chroma_db")

# Creamos una colección en la base de datos
collection = client.get_or_create_collection(name = "arxiv_papers")

batch_size = 500
num_batches = math.ceil(len(df) / batch_size)

# Indexamos los datos
for i in range(num_batches):
    start_index = i * batch_size
    end_index = start_index + batch_size
    
    batch = df.iloc[start_index:end_index]
    
    collection.add(
        embeddings=batch["embeddings"].tolist(),
        documents=batch["abstract"].tolist(),
        ids=batch["id"].tolist()
    )
    print(f"  -> Lote {i+1}/{num_batches} completado.")


print(f"Se han indexado {collection.count()} articulos en ChromaDB")

# Hacemos una prueba simple
query_text = "genetic algorithms"

results = collection.query(
    query_texts=[query_text],
    n_results = 5
)

print(f"\nResultado de ejemplo (query = {query_text}):")
for id in results["ids"][0]:
    print(id)