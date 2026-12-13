import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
from langchain_core.documents import Document
from dotenv import load_dotenv
load_dotenv()


# for chunk in data:
#     Processed_data.append({
#         "metadata": chunk["metadata"],
#         "page_content": chunk["page_content"],
#     })
class Docs_processing():
    def __init__(self):
        self.Processed_data = []
        with (PROJECT_ROOT / "processed_documents.json").open(encoding="utf-8") as file:
            self.data = json.load(file)
    def processing_data(self):
        for chunk in self.data:
            doc = Document(
                page_content= chunk['page_content'],
                metadata = chunk['metadata']
            )

            self.Processed_data.append(doc)
        return self.Processed_data
    
if __name__ == "__main__":
    docs = Docs_processing().processing_data()
    print(docs[110])