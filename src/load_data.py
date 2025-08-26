import pandas as pd
import json

file_path = "../data/arxiv-metadata-oai-snapshot.json"

def get_metadata(): # Para no usar la memoria total usamos un yiel para "Leer el archivo poco a poco"
    with open(file_path, "r") as f:
        for line in f:
            yield json.loads(line) # <-- Se usa loads para leer un archivo de texto y convertirlo a .json

metadata = get_metadata()
# print(next(metadata))

# Definimos un metodo para la creacion del dataframe con la data que necesitamos
def create_data_from_metadata(categorie , num_data = 100):
    # Recolectamos la data con la cantidad y categorias especificadas
    ai_papers = []
    for paper in metadata:
        if categorie in paper.get('categories', ''):
            ai_papers.append({
                'id': paper.get('id'),
                'title': paper.get('title'),
                'abstract': paper.get('abstract'),
                'authors': paper.get('authors')
            })
        if len(ai_papers) >= num_data:
            break

    return pd.DataFrame(ai_papers)

# Este es un ejemplo de como utilizar y cargar estos datos con una categoria y numero de datos que necesitamos
# usamos "cs.AI" con 5000 datos
df_ai = create_data_from_metadata("cs.AI", 5000)

# Creamos un dataframe de pandas para insertar los papers extraidos
df_ai['title'] = df_ai['title'].str.replace('\n', ' ').str.strip()
df_ai['abstract'] = df_ai['abstract'].str.replace('\n', '').str.strip()

# Cargamos los datos que usaremos
print("Cantidad de articulos encontrados: ", len(df_ai))
print("Ejemplo de un articulo extraido:")
for i in range(150,161):
    print(df_ai.iloc[i].to_dict())
    print("\n----------------------------------------\n")