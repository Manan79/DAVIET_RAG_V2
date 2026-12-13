import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from VectorDB.qdrantdb import QdrantDatabase
from VectorDB.embeddings import EmbeddingModel
from Ingestion.chunking import Doc_Chunking
from Ingestion.data_processing import Docs_processing
from Ingestion.pdf_data import PDF_reader

from dotenv import load_dotenv
load_dotenv()

class ingestion():
    def __init__(self):
        self.data = []
        self.chunks = []
        self.splitter = Doc_Chunking().chunking()
        self.qdrant_database, _, _ = QdrantDatabase().VectorDB()
        self.embeddings_model = EmbeddingModel().embedding_model

    def get_data_chunks(self):
        self.data = Docs_processing().processing_data() + PDF_reader().pdf_reader()
        # self.data = PDF_reader().pdf_reader()
        if self.data != []:
            print("Data loaded")
            self.chunks = self.splitter.split_documents(self.data)
            print()
            print("The size of the data is ", len(self.data))
            print("The size of the Chunks is ", len(self.chunks))

        # for chunk in self.chunks:
        #     print()
        #     print(chunk)
        else:
            ValueError("data is Empty ")

        return self.chunks
    
    def inject_data(self):
        chunked = self.get_data_chunks()
        # text = "/n/n".join(chunked)
        self.qdrant_database.add_documents(documents = chunked)
        print("Document added.")



if __name__ == "__main__":
    docs = ingestion().inject_data()
    