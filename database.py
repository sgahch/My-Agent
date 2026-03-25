import os
from functools import lru_cache
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
DATA_DIR = "./research_papers"
DB_DIR = "./vector_db_storage"

for d in [DATA_DIR, DB_DIR]:
    if not os.path.exists(d): os.makedirs(d)

@lru_cache(maxsize=1)
def get_vector_db():
    embeddings = OpenAIEmbeddings(
        model="BAAI/bge-m3", 
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_api_base=os.getenv("OPENAI_API_BASE"),
        check_embedding_ctx_length=False 
    )
    # 统一返回 2 个对象：数据库和嵌入模型
    db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    return db, embeddings
