import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from VectorDB.qdrantdb import QdrantDatabase
from VectorDB.embeddings import EmbeddingModel
from models.jev_model_routing import Model_routing
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

class SimpleRAG():
    def __init__(self):
        self.qdrant_database, self.qdrant_client, self.sparce_embeddings= QdrantDatabase().VectorDB()
        self.embeddings_model = EmbeddingModel().get_embedding()
        self.model = None
        self.context = str
        self.user_query = str

    def get_context(self):
        try:
            retriever = self.qdrant_database.as_retriever(
                search_type="similarity",  
                search_kwargs={
                    "k": 5,
                    # "fetch_k": 4 * 4,  
                    # "lambda_mult": 0.5 
                }
            )
            docs = retriever.invoke(self.user_query)
        # else:
        #         # Standard similarity / hybrid search
        #         docs = vector_store.similarity_search(query, k=k)

            if not docs:
                return "No relevant legal documents found for the query."
            context = "\n\n".join(
                doc.page_content for doc in docs
            )
            return context.strip()
        except Exception as e:
            return f"Error retrieving results from vector store: {str(e)}"

    def simpleRAG(self):
        self.model = Model_routing().model_selection(query= self.user_query)
        self.context  = self.get_context()

        rag_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Answer the user's question based only on the provided context. "
                "If the answer is not in the context, say you don't know.\n\n"
                "You need to be precise and present the given information in user_friendly manner"
                "Context:\n{context}"
            ),
            ("human", "{input}"),
        ])

        rag_chain = rag_prompt | self.model | StrOutputParser()
        return rag_chain

    def get_answer(self):

        self.user_query = input("Enter the question: ")
        rag_chain = self.simpleRAG()
        response = rag_chain.invoke({
            "context": self.context,
            "input": self.user_query,
        })
        # print("Context \n")
        # print(self.context)
        # print("\n")
        return response

if __name__ == "__main__":
    print(SimpleRAG().get_answer())