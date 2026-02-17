import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters  import RecursiveCharacterTextSplitter
from typing import List, Any
from pathlib import Path

class PdfDataLoader:
    def __init__(self):
        pass

    def createChunks(self,pdfPath:str,chunks_size=1000, chunks_overlap=200) -> List[Any]: 
        pdf_dir = Path(pdfPath)
        pdf_files = list(pdf_dir.glob("**/*.pdf"))
        print('No of pdf files',len(pdf_files))
        all_documents =[]
        for file in pdf_files:
            loader = PyMuPDFLoader(file)
            document = loader.load()
            all_documents.extend(document)
            print(document)
            
        print('---------------------- creating chunks -------------------')
        #create chunks
        textLoader = RecursiveCharacterTextSplitter(
            chunk_size=chunks_size,
            chunk_overlap=chunks_overlap,
            length_function=len,
            is_separator_regex=["\n\n", "\n", " ", ""])
        chunks = textLoader.split_documents(all_documents)
        print(chunks)
        return chunks