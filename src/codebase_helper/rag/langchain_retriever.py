from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from codebase_helper.indexing.pipeline import search_code


class CodebaseRetriever(BaseRetriever):
    """LangChain retriever wrapping Azure AI Search / FAISS hybrid search."""

    k: int = 5

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        hits = search_code(query, k=self.k)
        docs: list[Document] = []
        for h in hits:
            docs.append(
                Document(
                    page_content=h.content,
                    metadata={
                        "id": h.id,
                        "path": h.path,
                        "start_line": h.start_line,
                        "end_line": h.end_line,
                        "symbol": h.symbol,
                        "score": h.score,
                    },
                )
            )
        return docs


def as_tool_dict() -> dict[str, Any]:
    return {
        "name": "codebase_retriever",
        "description": "Retrieve code chunks for a natural language query",
    }
