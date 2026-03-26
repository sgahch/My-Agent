import os
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

DATA_DIR = "./research_papers"
DB_DIR = "./vector_db_storage"
HYBRID_INDEX_PATH = os.path.join(DB_DIR, "hybrid_chunks.jsonl")

for directory in (DATA_DIR, DB_DIR):
    if not os.path.exists(directory):
        os.makedirs(directory)


@lru_cache(maxsize=1)
def get_vector_db():
    embeddings = OpenAIEmbeddings(
        model="BAAI/bge-m3",
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_api_base=os.getenv("OPENAI_API_BASE"),
        check_embedding_ctx_length=False,
    )
    db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    return db, embeddings
