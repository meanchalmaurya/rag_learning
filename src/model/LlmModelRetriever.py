from langchain_google_genai import ChatGoogleGenerativeAI
from vectorDb.VectorDataBaseImpl import VectorDataBaseImpl
from dotenv import load_dotenv

class LlmModel:
    
    GOOGLE_API_KEY = ""

    def __init__(self):
        self.dbObj = VectorDataBaseImpl("../output_vector_data")
        self.llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", google_api_key = LlmModel.GOOGLE_API_KEY)
    
    
    def createAnswer(self,query):
        
        results = self.dbObj.retrieve(query)
        context="\n\n".join([doc['content'] for doc in results]) if results else ""
        if not context:
            return "No relevant context found to answer the question."
        prompt=f"use the context to answer the question. context ={context} and question ={query}"
        response=self.llm.invoke([prompt.format(context=context,query=query)])
        return response.content