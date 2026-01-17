from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter, TokenTextSplitter
import pypdf
import io

def load_document(uploaded_file) -> List[Document]:
    """Loads text from an uploaded file object."""
    file_type = uploaded_file.name.split('.')[-1].lower()
    text = ""
    
    if file_type == "pdf":
        pdf_reader = pypdf.PdfReader(uploaded_file)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    elif file_type == "txt":
        text = uploaded_file.getvalue().decode("utf-8")
    elif file_type == "docx":
        # Requires python-docx, adding basic fallback or need to install it
        # For now, simplistic handling or error
        try:
            import docx
            doc = docx.Document(uploaded_file)
            text = "\n".join([para.text for para in doc.paragraphs])
        except ImportError:
            return [Document(page_content="Error: docx support requires 'python-docx' library.", metadata={"source": uploaded_file.name})]
    else:
        return [Document(page_content=f"Unsupported file type: {file_type}", metadata={"source": uploaded_file.name})]

    return [Document(page_content=text, metadata={"source": uploaded_file.name})]

def split_documents(documents: List[Document], strategy: str, chunk_size: int, chunk_overlap: int) -> List[Document]:
    """Splits documents based on the selected strategy."""
    
    if strategy == "Recursive Character":
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )
    elif strategy == "Character":
        splitter = CharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separator="\n"
        )
    elif strategy == "Token":
        splitter = TokenTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    else:
        # Default fallback
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    
    return splitter.split_documents(documents)
