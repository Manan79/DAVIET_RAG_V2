import sys
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
# print(docs[0].page_content)
# print(docs[0].metadata)

class PDF_reader():
    def __init__(self):
        self.final_document = []
        self.files =  ['C:\\Users\\soodm\\Desktop\\DAVIET RAG-V2\\AIML_syllabus.pdf' , 'C:\\Users\\soodm\\Desktop\\DAVIET RAG-V2\\CSE_syllabus.pdf']

    @staticmethod
    def clean_text(text):
        if not isinstance(text, str):
            return ""

        text = text.replace("\x00", " ")
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def clean_metadata(metadata):
        if not isinstance(metadata, dict):
            return {}

        cleaned = {}
        for key, value in metadata.items():
            key = str(key).strip()
            if not key:
                continue

            if isinstance(value, str):
                value = value.strip()
                if value:
                    cleaned[key] = value
            elif isinstance(value, (int, float, bool)):
                cleaned[key] = value

        return cleaned

    def pdf_reader(self):
        for i in self.files:
            loader = PyMuPDFLoader(
                file_path=i,
                mode= 'page',
                extract_tables='markdown'
            )
            docs = loader.load()

            for doc in docs:
                page_content = self.clean_text(doc.page_content)
                if not page_content:
                    continue

                metadata = self.clean_metadata(doc.metadata)
                metadata["source"] = str(Path(i).resolve())

                self.final_document.append(
                    Document(page_content=page_content, metadata=metadata)
                )
            
        return self.final_document  

if __name__ == "__main__":
    PDF_reader().pdf_reader()
    