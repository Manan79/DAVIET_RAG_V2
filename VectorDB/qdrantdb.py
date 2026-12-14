import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
from langchain_qdrant import QdrantVectorStore
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
# from dotenv import load_dotenv
from VectorDB.embeddings import EmbeddingModel
from qdrant_client import models , QdrantClient


embedding_model = EmbeddingModel().get_embedding()

class QdrantDatabase:
    def __init__(self, url = None, collection = None):
        self.url = url or os.getenv('QDRANT_URL')
        self.collection = collection or os.getenv('COLLECTION_NAME')

    def VectorDB(self):
        qdrant_client = QdrantClient(url = self.url, check_compatibility=False)
        if not qdrant_client.collection_exists(self.collection):
            qdrant_client.create_collection(
                collection_name= self.collection,
                vectors_config= {"dense" : models.VectorParams(size= '1536' , distance=models.Distance.COSINE)},
                sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
        sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")

        qdrant = QdrantVectorStore(
            client=qdrant_client,
            collection_name=self.collection,
            embedding=embedding_model,
            sparse_embedding=sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID,
            vector_name="dense",
            sparse_vector_name="bm25",
            # force_recreate = True
        )
        
        return qdrant , qdrant_client , sparse_embeddings

if __name__ == "__main__":
    qdrant, qdrant_client, sparce_embeddings = QdrantDatabase().VectorDB()
    print(qdrant)        
            

    