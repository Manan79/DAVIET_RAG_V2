import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

class Doc_Chunking():
    def __init__(self):
        self.Chunk_size = 3500
        self.chunk_overlap = 300

    def chunking(self):
        splitter = RecursiveCharacterTextSplitter(chunk_size = self.Chunk_size , chunk_overlap = self.chunk_overlap)
        return splitter

    