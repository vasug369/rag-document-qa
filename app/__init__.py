"""AI Document Q&A Assistant — a Retrieval-Augmented Generation chatbot.

Pipeline: load → chunk (LangChain) → embed (FastEmbed/ONNX) → index (FAISS)
→ retrieve (hybrid dense + BM25, MMR) → answer with citations (Claude).
"""

__version__ = "1.0.0"
