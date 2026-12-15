import os
import requests
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_openrouter import ChatOpenRouter

load_dotenv()



class Model_routing():
    def __init__(self):
        self.model = None
        self.model_category = None 

    def get_response(self , query:str):
        response = requests.post(
            "https://openrouter.ai/api/alpha/decisions",
            headers={
                "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                "Content-Type": "application/json",
            },
            json={
                "model": "typesafe/jev-1.13",
                "state": {
                    "user_query": query
                },
                "questions": {
                    "model_tier": {
                        "type": "choice",
                        "instructions": "Which model tier is capable of correctly answering this user query?",
                        "criteria": {
                            "free": "Simple factual or direct retrieval queries that need basic information.",
                            "standard": "Multi-step questions or moderate RAG synthesis across several details.",
                            "premium": "Complex analysis, difficult document synthesis, or advanced reasoning.",
                        },
                    },
                },
            },
        )
        responsed = response.json()["answers"]

        self.model_category = responsed['model_tier']['choice']

        return self.model_category        
        # print(responsed['model_tier']['probabilities'])

    def model_selection(self , query:str):
        self.get_response(query = query)

        if self.model_category == 'free':
            model = ChatGroq(model = 'qwen/qwen3.8-27b')
        elif self.model_category == 'standard':
            model = ChatOpenRouter(model = 'openai/gpt-4o-mini')
        else:
            model = ChatOpenRouter(model = 'anthropic/claude-sonnet-4.6')
        # print("\n\n Model config" , model , "\n\n")
        return model


if __name__ == "__main__":
    print(Model_routing().model_selection("Hii how are you ?"))