from typing import Any


def format_rag_context(results: list[dict[str, Any]]) -> str:
    """
    Augmentation Layer for RAG:
    Formats retrieved university chunks into a structured prompt block
    with citations (Title, Document ID, Category).
    """
    if not results:
        return ""

    blocks: list[str] = ["[VERIFIED UNIVERSITY KNOWLEDGE BASE]"]
    for item in results:
        blocks.append(
            f"Document: {item['title']} (Doc ID: {item['doc_id']} | Category: {item['category']})\n"
            f"Content: {item['text']}"
        )
    return "\n\n".join(blocks) + "\n"

