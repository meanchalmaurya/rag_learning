import os
import chromadb
import uuid
from typing import Optional
from pathlib import Path
from embedding.EmbeddingGenerator import EmbeddingGenerator

class VectorDataBaseImpl:
    """Manages vector database operations for PDF documents."""
    
    # Class constant for collection name
    DEFAULT_COLLECTION_NAME = "pdf_vector"
    
    def __init__(self, db_path: str):
        
        self.db_path = db_path
        self.collection = self._initialize_database()
    
    def _initialize_database(self) -> chromadb.Collection:
        
        # Validate and create directory path
        db_path_obj = Path(self.db_path)
        
        try:
            # Create directory if it doesn't exist
            db_path_obj.mkdir(parents=True, exist_ok=True)
            print(f"Database directory ready: {db_path_obj.absolute()}")
            
            # Initialize ChromaDB client
            client = chromadb.PersistentClient(path=str(db_path_obj))
            
            # Get or create collection
            collection = client.get_or_create_collection(
                name=self.DEFAULT_COLLECTION_NAME,
                metadata={
                    "description": "PDF document embeddings for RAG",
                    "created_by": "VectorDataBaseImpl",
                    "hnsw:space": "cosine"  # Explicit distance metric
                }
            )
            
            print(f"Collection '{self.DEFAULT_COLLECTION_NAME}' is ready")
            return collection
            
        except PermissionError as e:
            raise OSError(f"Permission denied when creating directory {db_path_obj}: {e}")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize database: {e}")
    
    def get_collection_info(self) -> dict:
        """Get information about the current collection."""
        return {
            "name": self.collection.name,
            "count": self.collection.count(),
            "metadata": self.collection.metadata,
            "db_path": self.db_path
        }
        
    def addDocuments(self,chunks,embeddings):
        #prep data
        ids=[]
        metadata_list=[]
        chunks_list=[]
        embeddings_list=[]
        
        try:
        
            for i, (doc,embbed) in enumerate(zip(chunks,embeddings)):
                doc_id=f"doc_{uuid.uuid4().hex[:8]}_{i}"
                ids.append(doc_id)
                
                metadata = dict(doc.metadata)
                metadata['doc_index'] = i
                metadata['doc_length'] = len(doc.page_content)
                metadata_list.append(metadata)
                
                chunks_list.append(doc.page_content)
                embeddings_list.append(embbed)
                            
            #add document to vector database
            self.collection.add(
                ids=ids,
                embeddings=embeddings_list,
                documents=chunks_list,
                metadatas=metadata_list
            )
            print(f"Successfully added {len(chunks)} documents to vector store")
        except Exception as e:
            raise RuntimeError(f'Error occurred while saving the doc {e}')
        
    def retrieve(self,query,topk: int =5, score: float =0.0):
        
        embeddingGenerateObj = EmbeddingGenerator("all-MiniLM-L6-v2")
        query_embedding = embeddingGenerateObj.createEmbedding([query])
        
        #query vectorDb
        results=self.collection.query(query_embeddings=query_embedding,n_results=topk)
        print(f'output from db is {results['documents']}')
        
        retrieved_docs=[]
        if results['documents'] and results['documents'][0]:
                    documents = results['documents'][0]
                    metadatas = results['metadatas'][0]
                    distances = results['distances'][0]
                    ids = results['ids'][0]
                    
                    for i, (doc_id, document, metadata, distance) in enumerate(zip(ids, documents, metadatas, distances)):
                        # Convert distance to similarity score (ChromaDB uses cosine distance)
                        similarity_score = 1 - distance
                        
                        if similarity_score >= score:
                            retrieved_docs.append({
                                'id': doc_id,
                                'content': document,
                                'metadata': metadata,
                                'similarity_score': similarity_score,
                                'distance': distance,
                                'rank': i + 1
                            })
                    
                    print(f"Retrieved {len(retrieved_docs)} documents (after filtering)")
        else:
         print("No documents found")
        return retrieved_docs
        