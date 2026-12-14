import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
from dotenv import load_dotenv
import json
from langchain_openai import OpenAIEmbeddings

load_dotenv()

class EmbeddingModel:
    def __init__(self, model_name=None, api_key=None, base_url=None):
        self.model_name = model_name or os.getenv('SECONDARY_EMBEDDING_MODEL')
        self.api_key = api_key or os.getenv('OPENROUTER_API_KEY')
        self.base_url = base_url or os.getenv('OPENROUTER_API_BASE_URL')
        self.embedding_model = OpenAIEmbeddings(model=self.model_name, api_key=self.api_key,
                                           base_url=self.base_url, max_retries=3)

    def get_embedding(self):
        return self.embedding_model


if __name__ == "__main__":
    embeddings = EmbeddingModel().get_embedding()
    result = embeddings.embed_query("hii")
    print("Embedding dimensions:", len(result))