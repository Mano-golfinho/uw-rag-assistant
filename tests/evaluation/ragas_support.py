"""Shared catalog retriever setup and RAGAS scoring for evaluations."""

import importlib.util
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX = PROJECT_ROOT / "db/uw_chroma_db"
PLANNER_MODEL = "gpt-4o-mini"
RAGAS_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def create_catalog_retriever(index_path):
    # Check before opening Chroma: it otherwise silently creates an empty database.
    index_path = Path(index_path)
    if not (index_path / "chroma.sqlite3").is_file():
        raise FileNotFoundError(
            f"Catalog index not found at {index_path}. "
            "Build it first with python scripts/build_vector_db.py from the project root."
        )

    from langchain_chroma import Chroma
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from sentence_transformers import CrossEncoder
    from uw_course_assistant.retrieval import CatalogRetriever, create_query_planner

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(persist_directory=str(index_path), embedding_function=embeddings)
    llm = ChatOpenAI(model=PLANNER_MODEL, temperature=0)
    return CatalogRetriever(
        vectorstore=vectorstore,
        query_planner=create_query_planner(llm),
        cross_encoder=CrossEncoder(RERANKER_MODEL),
    )


def evaluate_data(data):
    """Score previously retrieved contexts without running retrieval again."""
    from datasets import Dataset
    from langchain_openai import ChatOpenAI

    # RAGAS 0.4.x imports the removed Vertex AI integration even with OpenAI.
    # Give the shim a spec so find_spec can recognize it on later calls.
    module_name = "langchain_community.chat_models.vertexai"
    if importlib.util.find_spec(module_name) is None:
        spec = importlib.util.spec_from_loader(module_name, loader=None)
        module = importlib.util.module_from_spec(spec)
        module.ChatVertexAI = type("ChatVertexAI", (), {})
        sys.modules.setdefault(module_name, module)
    from ragas import evaluate

    from ragas.metrics import LLMContextPrecisionWithReference, LLMContextRecall
    metrics = [LLMContextPrecisionWithReference(), LLMContextRecall()]

    return evaluate(
        dataset=Dataset.from_dict(data),
        metrics=metrics,
        llm=ChatOpenAI(model=RAGAS_MODEL, temperature=0),
        raise_exceptions=True,
    )
