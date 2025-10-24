"""
Manus AI RAG Chatbot - Streamlit Interface
===========================================
A beautiful web interface for the RAG chatbot with chat history,
file upload, and real-time responses.

Run with: streamlit run streamlit_app.py
"""

import streamlit as st
import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime
import requests
import re
import io


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class Chunk:
    """Represents a text chunk with metadata"""
    text: str
    metadata: Dict[str, Any]


@dataclass
class VectorEntry:
    """Represents an entry in the vector database"""
    id: str
    vector: np.ndarray
    text: str
    metadata: Dict[str, Any]


@dataclass
class SearchResult:
    """Represents a search result with similarity score"""
    entry: VectorEntry
    score: float
    index: int


# ============================================================================
# API CLIENT
# ============================================================================

class ManusAPIClient:
    """Client for interacting with Manus AI API (or compatible APIs)"""
    
    def __init__(self, base_url: str, api_key: str, model: str = "gpt-4o", 
                 embedding_model: str = "text-embedding-3-large"):
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.model = model
        self.embedding_model = embedding_model
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
    
    def generate_embedding(self, text: str) -> np.ndarray:
        """Generate embedding vector for text using API"""
        url = f"{self.base_url}/embeddings"
        
        payload = {
            "model": self.embedding_model,
            "input": text[:8000]
        }
        
        try:
            response = requests.post(url, headers=self.headers, json=payload, timeout=30)
            response.raise_for_status()
            data = response.json()
            return np.array(data['data'][0]['embedding'])
        except Exception as e:
            st.error(f"Error generating embedding: {e}")
            return self._fallback_embedding(text)
    
    def _fallback_embedding(self, text: str, dim: int = 1536) -> np.ndarray:
        """Generate simple hash-based embedding as fallback"""
        embedding = []
        for i in range(dim):
            hash_val = 0
            for j, char in enumerate(text):
                hash_val = ((hash_val << 5) - hash_val) + ord(char)
                hash_val = hash_val & hash_val
            embedding.append((np.sin(hash_val * (i + 1)) + 1) / 2 - 0.5)
        return np.array(embedding)
    
    def chat_completion(self, messages: List[Dict[str, str]], 
                       max_tokens: int = 2000, temperature: float = 0.3) -> str:
        """Generate chat completion using API"""
        url = f"{self.base_url}/chat/completions"
        
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        
        try:
            response = requests.post(url, headers=self.headers, json=payload, timeout=60)
            response.raise_for_status()
            data = response.json()
            return data['choices'][0]['message']['content']
        except Exception as e:
            raise Exception(f"Chat completion failed: {e}")


# ============================================================================
# TEXT CHUNKER
# ============================================================================

class TextChunker:
    """Handles text chunking with metadata"""
    
    @staticmethod
    def chunk_text(text: str, filename: str, chunk_size: int = 600) -> List[Chunk]:
        """Split text into chunks with metadata"""
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        chunks = []
        current_chunk = ""
        sentence_start_idx = 0
        
        for idx, sentence in enumerate(sentences):
            if len(current_chunk) + len(sentence) < chunk_size:
                current_chunk += sentence + ". "
            else:
                if current_chunk:
                    chunks.append(Chunk(
                        text=current_chunk.strip(),
                        metadata={
                            "filename": filename,
                            "chunk_index": len(chunks),
                            "sentence_start": sentence_start_idx,
                            "sentence_end": idx,
                            "char_length": len(current_chunk)
                        }
                    ))
                current_chunk = sentence + ". "
                sentence_start_idx = idx
        
        if current_chunk:
            chunks.append(Chunk(
                text=current_chunk.strip(),
                metadata={
                    "filename": filename,
                    "chunk_index": len(chunks),
                    "sentence_start": sentence_start_idx,
                    "sentence_end": len(sentences) - 1,
                    "char_length": len(current_chunk)
                }
            ))
        
        return chunks


# ============================================================================
# VECTOR DATABASE
# ============================================================================

class VectorDatabase:
    """Qdrant-style vector database for storing and searching embeddings"""
    
    def __init__(self):
        self.entries: List[VectorEntry] = []
        self.dimension: Optional[int] = None
    
    def add_entry(self, id: str, vector: np.ndarray, text: str, metadata: Dict[str, Any]):
        """Add a new vector entry to the database"""
        if self.dimension is None:
            self.dimension = len(vector)
        elif len(vector) != self.dimension:
            raise ValueError(f"Vector dimension mismatch: expected {self.dimension}, got {len(vector)}")
        
        entry = VectorEntry(
            id=id,
            vector=vector,
            text=text,
            metadata=metadata
        )
        self.entries.append(entry)
    
    def search(self, query_vector: np.ndarray, top_k: int = 15) -> List[SearchResult]:
        """Search for similar vectors using cosine similarity"""
        if len(self.entries) == 0:
            return []
        
        similarities = []
        for idx, entry in enumerate(self.entries):
            score = self._cosine_similarity(query_vector, entry.vector)
            similarities.append(SearchResult(
                entry=entry,
                score=score,
                index=idx
            ))
        
        similarities.sort(key=lambda x: x.score, reverse=True)
        return similarities[:top_k]
    
    @staticmethod
    def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors"""
        if len(vec1) != len(vec2):
            return 0.0
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def size(self) -> int:
        """Return the number of entries in the database"""
        return len(self.entries)
    
    def clear(self):
        """Clear all entries"""
        self.entries = []
        self.dimension = None


# ============================================================================
# RERANKER
# ============================================================================

class Reranker:
    """Reranks search results using LLM for better relevance"""
    
    def __init__(self, api_client: ManusAPIClient):
        self.api_client = api_client
    
    def rerank(self, query: str, results: List[SearchResult], top_k: int = 5) -> List[SearchResult]:
        """Rerank results using LLM"""
        if len(results) == 0:
            return []
        
        if len(results) <= top_k:
            return results
        
        try:
            contexts = []
            for i, result in enumerate(results):
                context = f"[INDEX {i}]\n"
                context += f"File: {result.entry.metadata['filename']}\n"
                context += f"Text: {result.entry.text[:300]}"
                if len(result.entry.text) > 300:
                    context += "..."
                contexts.append(context)
            
            contexts_text = "\n\n".join(contexts)
            
            messages = [
                {
                    "role": "system",
                    "content": "You are an expert at ranking document relevance. Given a query and document passages, return ONLY a JSON array of indices ordered by relevance (most relevant first)."
                },
                {
                    "role": "user",
                    "content": f'Query: "{query}"\n\nPassages:\n{contexts_text}\n\nReturn ONLY a JSON array of indices like [2, 0, 5, 1, ...] with NO other text. Rank by relevance to the query.'
                }
            ]
            
            response = self.api_client.chat_completion(messages, max_tokens=500, temperature=0)
            
            response = response.strip()
            response = re.sub(r'```json\s*', '', response)
            response = re.sub(r'```\s*', '', response)
            response = response.strip()
            
            import json
            ranked_indices = json.loads(response)
            
            reranked = []
            for idx in ranked_indices[:top_k]:
                if 0 <= idx < len(results):
                    reranked.append(results[idx])
            
            return reranked
            
        except Exception as e:
            st.warning(f"Reranking failed, using similarity scores: {e}")
            return results[:top_k]


# ============================================================================
# RAG CHATBOT
# ============================================================================

class RAGChatbot:
    """Main RAG Chatbot class"""
    
    def __init__(self, api_client: ManusAPIClient):
        self.api_client = api_client
        self.vector_db = VectorDatabase()
        self.reranker = Reranker(api_client)
        self.chunker = TextChunker()
    
    def upload_file(self, file_content: str, filename: str) -> int:
        """Upload and index a file into the vector database"""
        chunks = self.chunker.chunk_text(file_content, filename)
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i, chunk in enumerate(chunks):
            status_text.text(f"Processing chunk {i + 1}/{len(chunks)}...")
            progress_bar.progress((i + 1) / len(chunks))
            
            vector = self.api_client.generate_embedding(chunk.text)
            
            chunk_id = f"{filename}_chunk_{chunk.metadata['chunk_index']}"
            self.vector_db.add_entry(
                id=chunk_id,
                vector=vector,
                text=chunk.text,
                metadata={
                    **chunk.metadata,
                    "uploaded_at": datetime.now().isoformat()
                }
            )
        
        progress_bar.empty()
        status_text.empty()
        
        return len(chunks)
    
    def query(self, user_query: str) -> Dict[str, Any]:
        """Query the RAG system"""
        if self.vector_db.size() == 0:
            return {
                "answer": "No documents have been uploaded yet. Please upload files first.",
                "sources": []
            }
        
        # Step 1: Encode query
        query_vector = self.api_client.generate_embedding(user_query)
        
        # Step 2: Search vector database
        search_results = self.vector_db.search(query_vector, top_k=15)
        
        # Step 3: Rerank results
        reranked_results = self.reranker.rerank(user_query, search_results, top_k=5)
        
        # Step 4: Build context
        context_parts = []
        sources = []
        
        for i, result in enumerate(reranked_results):
            context_parts.append(
                f"[Document {i + 1}: {result.entry.metadata['filename']}]\n{result.entry.text}"
            )
            sources.append({
                "filename": result.entry.metadata['filename'],
                "chunk_index": result.entry.metadata['chunk_index'],
                "similarity_score": f"{result.score:.4f}"
            })
        
        context = "\n\n---\n\n".join(context_parts)
        
        # Step 5: Generate answer
        messages = [
            {
                "role": "system",
                "content": "You are a helpful AI assistant with access to a knowledge base. Answer questions based on the provided context. Always cite which documents you're referencing. If the context doesn't contain relevant information, say so clearly."
            },
            {
                "role": "user",
                "content": f"KNOWLEDGE BASE CONTEXT:\n\n{context}\n\n---\n\nUSER QUESTION: {user_query}\n\nProvide a comprehensive answer based on the context above. Cite specific documents when referencing information."
            }
        ]
        
        answer = self.api_client.chat_completion(messages, max_tokens=2000, temperature=0.3)
        
        return {
            "answer": answer,
            "sources": sources
        }


# ============================================================================
# STREAMLIT APP
# ============================================================================

def initialize_session_state():
    """Initialize Streamlit session state variables"""
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    if 'chatbot' not in st.session_state:
        st.session_state.chatbot = None
    
    if 'uploaded_files' not in st.session_state:
        st.session_state.uploaded_files = []
    
    if 'api_configured' not in st.session_state:
        st.session_state.api_configured = False


def main():
    """Main Streamlit app"""
    st.set_page_config(
        page_title="Manus RAG Chatbot",
        page_icon="🤖",
        layout="wide"
    )
    
    initialize_session_state()
    
    # Header
    st.title("🤖 Manus AI RAG Chatbot")
    st.markdown("**Retrieval Augmented Generation** with Vector Search & Intelligent Reranking")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        with st.expander("API Settings", expanded=not st.session_state.api_configured):
            base_url = st.text_input(
                "API Base URL",
                value="https://api.openai.com/v1",
                help="Manus AI endpoint or OpenAI-compatible API"
            )
            
            api_key = st.text_input(
                "API Key",
                type="password",
                help="Your API key"
            )
            
            model = st.text_input(
                "Chat Model",
                value="gpt-4o",
                help="Model name for chat completions"
            )
            
            embedding_model = st.text_input(
                "Embedding Model",
                value="text-embedding-3-large",
                help="Model name for embeddings"
            )
            
            if st.button("💾 Save Configuration", type="primary"):
                if api_key:
                    try:
                        api_client = ManusAPIClient(base_url, api_key, model, embedding_model)
                        st.session_state.chatbot = RAGChatbot(api_client)
                        st.session_state.api_configured = True
                        st.success("✅ Configuration saved!")
                    except Exception as e:
                        st.error(f"❌ Error: {e}")
                else:
                    st.error("❌ Please provide an API key")
        
        st.divider()
        
        # File upload section
        st.header("📁 Upload Documents")
        
        uploaded_files = st.file_uploader(
            "Upload text files",
            type=['txt', 'md', 'csv', 'json'],
            accept_multiple_files=True,
            help="Upload documents to build your knowledge base"
        )
        
        if uploaded_files and st.session_state.chatbot:
            if st.button("🚀 Index Files", type="primary"):
                with st.spinner("Indexing files..."):
                    for uploaded_file in uploaded_files:
                        file_content = uploaded_file.read().decode('utf-8')
                        filename = uploaded_file.name
                        
                        st.info(f"📄 Processing {filename}...")
                        num_chunks = st.session_state.chatbot.upload_file(file_content, filename)
                        
                        st.session_state.uploaded_files.append({
                            "name": filename,
                            "chunks": num_chunks
                        })
                        
                        st.success(f"✅ Indexed {num_chunks} chunks from {filename}")
                
                st.balloons()
        
        st.divider()
        
        # Statistics
        st.header("📊 Statistics")
        
        if st.session_state.chatbot:
            total_chunks = st.session_state.chatbot.vector_db.size()
            st.metric("Total Chunks", total_chunks)
            st.metric("Files Uploaded", len(st.session_state.uploaded_files))
            
            if st.session_state.uploaded_files:
                with st.expander("View Files"):
                    for file in st.session_state.uploaded_files:
                        st.text(f"📄 {file['name']} ({file['chunks']} chunks)")
        else:
            st.info("Configure API first")
        
        st.divider()
        
        # Clear button
        if st.button("🗑️ Clear All Data"):
            st.session_state.messages = []
            st.session_state.uploaded_files = []
            if st.session_state.chatbot:
                st.session_state.chatbot.vector_db.clear()
            st.rerun()
    
    # Main chat interface
    if not st.session_state.api_configured:
        st.info("👈 Please configure your API settings in the sidebar to get started.")
        
        # Show example
        st.markdown("### 🚀 Quick Start")
        st.markdown("""
        1. **Configure API** in the sidebar (OpenAI, Manus AI, or compatible)
        2. **Upload documents** (txt, md, csv, json files)
        3. **Ask questions** about your documents!
        
        The system uses:
        - 🧠 Vector embeddings for semantic search
        - 🔍 Similarity search to find relevant chunks
        - 🎯 LLM-based reranking for better results
        - 📚 Context-aware responses with citations
        """)
    else:
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                # Show sources if available
                if "sources" in message and message["sources"]:
                    with st.expander("📚 Sources"):
                        for i, source in enumerate(message["sources"]):
                            st.text(
                                f"{i+1}. {source['filename']} "
                                f"(chunk {source['chunk_index']}, "
                                f"similarity: {source['similarity_score']})"
                            )
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your documents..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        result = st.session_state.chatbot.query(prompt)
                        
                        st.markdown(result["answer"])
                        
                        # Show sources
                        if result["sources"]:
                            with st.expander("📚 Sources"):
                                for i, source in enumerate(result["sources"]):
                                    st.text(
                                        f"{i+1}. {source['filename']} "
                                        f"(chunk {source['chunk_index']}, "
                                        f"similarity: {source['similarity_score']})"
                                    )
                        
                        # Add assistant message
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": result["answer"],
                            "sources": result["sources"]
                        })
                        
                    except Exception as e:
                        error_msg = f"❌ Error: {str(e)}"
                        st.error(error_msg)
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": error_msg
                        })


if __name__ == "__main__":
    main()
