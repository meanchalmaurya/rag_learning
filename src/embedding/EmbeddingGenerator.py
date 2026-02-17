from sentence_transformers import SentenceTransformer

class EmbeddingGenerator:
    def __init__(self,modelName):
        self.model = SentenceTransformer(modelName)
    
    def createEmbedding(self,chunks):
        
        if not self.model:
            raise ValueError("Model not loaded")
        
        print(f'chunk length is ',len(chunks))
        print('Starting the Embedding process')
        embeddings = self.model.encode(chunks,show_progress_bar=True)
        print(f'Embeddings length is ',len(embeddings))
        print(embeddings)
        return embeddings