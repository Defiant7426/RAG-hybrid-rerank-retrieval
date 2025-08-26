import streamlit as st
import pandas as pd
import chromadb
from sentence_transformers import CrossEncoder

st.set_page_config(
    page_title="Buscador de articulos",
    layout = "wide"
)

st.title("Buscador hibrido y R-R para articulos de investigación")

@st.cache_resource
def load_chroma_collection():
    client = chromadb.PersistentClient(path="../data/chroma_db")
    collection = client.get_collection(name = "arxiv_papers")
    return collection

@st.cache_resource
def load_dataframe():
    df = pd.read_pickle("../data/ai_papers_with_embeddings.pkl") 
    df.set_index("id", inplace = True) 
    return df

@st.cache_data
def load_cross_encoder():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

collection = load_chroma_collection()
df = load_dataframe()
cross_encoder = load_cross_encoder()

def lexical_search(query,dataframe, n_results=20):
    matches = dataframe[dataframe["abstract"].str.contains(query, case=False)] 
    return matches.head(n_results).index.tolist() 

def hybrid_search(query,n_results=20):
    vector_results = collection.query(query_texts=[query], n_results=n_results)
    vector_ids = vector_results["ids"][0]
    lexical_ids = lexical_search(query, df, n_results=n_results)
    combined_ids = vector_ids + lexical_ids
    unique_ids = list(dict.fromkeys(combined_ids))
    return unique_ids[:n_results]

def rerank_result(query, documents_ids):
    abstracts = df.loc[documents_ids]["abstract"].tolist()
    pairs = [[query, abstract] for abstract in abstracts]
    scores = cross_encoder.predict(pairs, show_progress_bar = True)
    results = list(zip(documents_ids, scores, abstracts))
    results.sort(key=lambda x: x[1], reverse = True) 
    return results

query = st.text_input(
    "Escribe tu consulta:",
    "advanced techniques in genetic algorithms for optimization"
)

if st.button("Buscar"):
    if query:
        with st.spinner("Realizando busqueda hibrida y re-rank"):
            initial_ids = hybrid_search(query)
            if not initial_ids:
                st.warning(f"No se encontraron resultados para '{query}'")
            else:
                reranked_list = rerank_result(query, initial_ids)

                st.success("Busqueda completa. Mostrando los 10 mejores resultados:")

                for doc_id, score, abstract in reranked_list[:10]:
                    article = df.loc[doc_id]
                    st.subheader(f"{article['title']}")
                    st.markdown(f"**ID:** `{doc_id}` | **Relevance Score:** `{score:.4f}`")
                    st.markdown(f"**Autores:** *{article['authors']}*")
                    with st.expander("Ver Resumen"):
                        st.write(abstract)
    else:
        st.warning("Por favor, introduce una consulta para comenzar.")
