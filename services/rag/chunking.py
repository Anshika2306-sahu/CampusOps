import re


def tokenize_text(text: str) -> list[str]:
    """
    Preserves exact alphanumeric codes (e.g., 'cs-402', '7-b', '75%', '#2024')
    while also emitting constituent sub-tokens for high-recall BM25 matching.
    """
    raw_tokens = re.findall(r"#?[a-zA-Z0-9]+(?:[-/.][a-zA-Z0-9]+)*%?", text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        if any(sep in tok for sep in ("-", "/", ".", "#")):
            sub_parts = [p for p in re.split(r"[-/.#]+", tok) if p]
            if len(sub_parts) > 1:
                tokens.extend(sub_parts)
    return tokens


def chunk_text(text: str, chunk_size: int = 1500, overlap: int = 150) -> list[str]:
    """
    Sliding-window text chunker (~500 tokens / 1500 chars with 150-char overlap).
    Prefers splitting on paragraph or sentence boundaries when available.
    """
    cleaned = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Try to break cleanly on paragraph, newline, or sentence boundary
            boundary = max(
                cleaned.rfind("\n\n", start + chunk_size // 2, end),
                cleaned.rfind(". ", start + chunk_size // 2, end),
                cleaned.rfind("\n", start + chunk_size // 2, end),
            )
            if boundary != -1:
                end = boundary + (2 if cleaned[boundary:boundary + 2] in ("\n\n", ". ") else 1)

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks

