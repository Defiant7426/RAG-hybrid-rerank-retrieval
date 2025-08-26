from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from load_data import create_data_from_metadata, get_metadata

print("Cargando el modelo de embedding...")
model = SentenceTransformer("all-MiniLM-L6-v2") # Usamos un modelo ligero para esta parte academica

# Utilizamos los metodos creados en load_data.py
print("Cargando la Data...")
metadata = get_metadata()
df_ai = create_data_from_metadata("cs.AI", 5000)

print("Generando embeddings para los abstract...")
embeddings = model.encode(df_ai['abstract'].tolist(),show_progress_bar=True)

df_ai['embeddings'] = list(embeddings)

print("Embeddings Generados")

#Guardamos el Dataframe para no repetir el proceso
file_rute = "../data/ai_papers_with_embeddings.pkl"
df_ai.to_pickle(file_rute)

print(f"Dataframe con embedings guardado en {file_rute}")
print(df_ai.head())