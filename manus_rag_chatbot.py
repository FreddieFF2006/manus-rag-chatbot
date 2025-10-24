"""
Manus AI RAG Chatbot
====================
A complete RAG (Retrieval Augmented Generation) system with:
- File upload and chunking
- Vector embeddings using best models
- Qdrant-style vector database
- Similarity search with cosine similarity
- Intelligent reranking
- Context-aware responses
"""

import os
import json
import re
import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime
import requests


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
            "input": text[:8000]  # Limit input length
        }
        
        try:
            response = requests.post(url, headers=self.headers, json=payload)
            response.raise_for_status()
            data = response.json()
            return np.array(data['data'][0]['embedding'])
        except Exception as e:
            print(f"Error generating embedding: {e}")
            # Fallback to simple hash-based embedding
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
            response = requests.post(url, headers=self.headers, json=payload)
            response.raise_for_status()
            data = response.json()
            return data['choices'][0]['message']['content']
        except Exception as e:
            raise Exception(f"Chat completion failed: {e}")


class TextChunker:
    """Handles text chunking with metadata"""
    
    @staticmethod
    def chunk_text(text: str, filename: str, chunk_size: int = 600) -> List[Chunk]:
        """Split text into chunks with metadata"""
        # Split by sentences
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
        
        # Add last chunk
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
        
        # Sort by score descending and return top K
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
            # Create context with indices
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
            
            # Clean and parse response
            response = response.strip()
            response = re.sub(r'```json\s*', '', response)
            response = re.sub(r'```\s*', '', response)
            response = response.strip()
            
            ranked_indices = json.loads(response)
            
            # Reorder results based on ranking
            reranked = []
            for idx in ranked_indices[:top_k]:
                if 0 <= idx < len(results):
                    reranked.append(results[idx])
            
            return reranked
            
        except Exception as e:
            print(f"Error during reranking: {e}")
            # Fallback to top K by similarity score
            return results[:top_k]


class RAGChatbot:
    """Main RAG Chatbot class"""
    
    def __init__(self, api_client: ManusAPIClient):
        self.api_client = api_client
        self.vector_db = VectorDatabase()
        self.reranker = Reranker(api_client)
        self.chunker = TextChunker()
        self.uploaded_files = []
    
    def upload_file(self, filepath: str) -> int:
        """Upload and index a file into the vector database"""
        print(f"\n📁 Processing file: {filepath}")
        
        # Read file
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()
        
        filename = os.path.basename(filepath)
        
        # Chunk text
        print(f"✂️  Chunking text...")
        chunks = self.chunker.chunk_text(text, filename)
        print(f"   Created {len(chunks)} chunks")
        
        # Generate embeddings and add to vector DB
        print(f"🧠 Generating embeddings...")
        for i, chunk in enumerate(chunks):
            if (i + 1) % 5 == 0 or i == len(chunks) - 1:
                print(f"   Progress: {i + 1}/{len(chunks)} chunks")
            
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
        
        self.uploaded_files.append({
            "filename": filename,
            "chunks": len(chunks),
            "uploaded_at": datetime.now().isoformat()
        })
        
        print(f"✅ Successfully indexed {len(chunks)} chunks from {filename}\n")
        return len(chunks)
    
    def query(self, user_query: str) -> Dict[str, Any]:
        """Query the RAG system"""
        print(f"\n🔍 Query: {user_query}")
        print("=" * 60)
        
        if self.vector_db.size() == 0:
            return {
                "answer": "No documents have been uploaded yet. Please upload files first.",
                "sources": []
            }
        
        # Step 1: Encode query
        print("Step 1: Encoding query to vector...")
        query_vector = self.api_client.generate_embedding(user_query)
        
        # Step 2: Search vector database
        print(f"Step 2: Searching vector database ({self.vector_db.size()} entries)...")
        search_results = self.vector_db.search(query_vector, top_k=15)
        print(f"   Found {len(search_results)} similar chunks")
        if search_results:
            print(f"   Top similarity score: {search_results[0].score:.4f}")
        
        # Step 3: Rerank results
        print("Step 3: Reranking results with LLM...")
        reranked_results = self.reranker.rerank(user_query, search_results, top_k=5)
        print(f"   Selected top {len(reranked_results)} chunks after reranking")
        
        # Step 4: Build context
        print("Step 4: Building context from top results...")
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
        print("Step 5: Generating answer with LLM...")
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
        
        print("✅ Answer generated successfully!")
        print("=" * 60)
        
        return {
            "answer": answer,
            "sources": sources
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the RAG system"""
        return {
            "total_chunks": self.vector_db.size(),
            "total_files": len(self.uploaded_files),
            "files": self.uploaded_files
        }


def main():
    """Main function to run the RAG chatbot"""
    print("=" * 60)
    print("🤖 Manus AI RAG Chatbot")
    print("=" * 60)
    
    # Configuration
    print("\n⚙️  Configuration:")
    base_url = input("Enter API Base URL (default: https://api.openai.com/v1): ").strip()
    if not base_url:
        base_url = "https://api.openai.com/v1"
    
    api_key = input("Enter API Key: ").strip()
    if not api_key:
        print("❌ API key is required!")
        return
    
    model = input("Enter Chat Model (default: gpt-4o): ").strip()
    if not model:
        model = "gpt-4o"
    
    embedding_model = input("Enter Embedding Model (default: text-embedding-3-large): ").strip()
    if not embedding_model:
        embedding_model = "text-embedding-3-large"
    
    print(f"\n✅ Configuration set:")
    print(f"   Base URL: {base_url}")
    print(f"   Chat Model: {model}")
    print(f"   Embedding Model: {embedding_model}")
    
    # Initialize API client and chatbot
    api_client = ManusAPIClient(base_url, api_key, model, embedding_model)
    chatbot = RAGChatbot(api_client)
    
    # Main loop
    while True:
        print("\n" + "=" * 60)
        print("📋 Options:")
        print("1. Upload file")
        print("2. Ask question")
        print("3. Show statistics")
        print("4. Exit")
        print("=" * 60)
        
        choice = input("\nEnter choice (1-4): ").strip()
        
        if choice == "1":
            filepath = input("Enter file path: ").strip()
            if os.path.exists(filepath):
                try:
                    chatbot.upload_file(filepath)
                except Exception as e:
                    print(f"❌ Error uploading file: {e}")
            else:
                print(f"❌ File not found: {filepath}")
        
        elif choice == "2":
            if chatbot.vector_db.size() == 0:
                print("❌ Please upload files first!")
                continue
            
            query = input("\n💬 Enter your question: ").strip()
            if query:
                try:
                    result = chatbot.query(query)
                    print("\n" + "=" * 60)
                    print("📝 ANSWER:")
                    print("=" * 60)
                    print(result["answer"])
                    print("\n" + "=" * 60)
                    print("📚 SOURCES:")
                    print("=" * 60)
                    for i, source in enumerate(result["sources"]):
                        print(f"{i + 1}. {source['filename']} (chunk {source['chunk_index']}, similarity: {source['similarity_score']})")
                except Exception as e:
                    print(f"❌ Error processing query: {e}")
        
        elif choice == "3":
            stats = chatbot.get_stats()
            print("\n" + "=" * 60)
            print("📊 STATISTICS:")
            print("=" * 60)
            print(f"Total chunks indexed: {stats['total_chunks']}")
            print(f"Total files uploaded: {stats['total_files']}")
            if stats['files']:
                print("\nUploaded files:")
                for file in stats['files']:
                    print(f"  • {file['filename']} ({file['chunks']} chunks)")
        
        elif choice == "4":
            print("\n👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid choice. Please enter 1-4.")


if __name__ == "__main__":
    main()
