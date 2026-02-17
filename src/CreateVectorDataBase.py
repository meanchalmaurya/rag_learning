from dataLoad.pdf_data_loader import PdfDataLoader
from embedding.EmbeddingGenerator import EmbeddingGenerator
from vectorDb.VectorDataBaseImpl import VectorDataBaseImpl

if __name__ == "__main__":
    loader = PdfDataLoader()
    chunks=loader.createChunks("C:/Users/004NA8744/Downloads/LearningMl/rag_learning/input_data")
    
    embeddingGenerateObj = EmbeddingGenerator("all-MiniLM-L6-v2")
    texts=[doc.page_content for doc in chunks]
    embeddings = embeddingGenerateObj.createEmbedding(texts)
    dbObj = VectorDataBaseImpl("../output_vector_data")
    dbObj.addDocuments(chunks, embeddings)
    