import os
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

DATA_DIR = "./research_papers"
DB_DIR = os.getenv("VECTOR_DB_DIR", "./vector_db_storage")

# Bound embedding calls: without this, a stalled endpoint hangs each call for
# the OpenAI SDK default (600s) and successful searches stall for tens of
# minutes during full-text indexing.
EMBEDDING_TIMEOUT_SECONDS = 20
EMBEDDING_MAX_RETRIES = 1

for directory in (DATA_DIR, DB_DIR):
    if not os.path.exists(directory):
        os.makedirs(directory)


@lru_cache(maxsize=1)
def get_vector_db():
    embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL") or "BAAI/bge-m3"
    embedding_base_url = os.getenv("OPENAI_EMBEDDING_BASE") or os.getenv("OPENAI_API_BASE")
    embeddings = OpenAIEmbeddings(
        model=embedding_model,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_api_base=embedding_base_url,
        check_embedding_ctx_length=False,
        timeout=EMBEDDING_TIMEOUT_SECONDS,
        max_retries=EMBEDDING_MAX_RETRIES,
    )
    db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    return db, embeddings
