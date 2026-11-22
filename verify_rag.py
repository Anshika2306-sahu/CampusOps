try:
    from services.rag.vector_store import vector_store, format_rag_context
    from services.rag.seed_documents import seed_knowledge_base
except ImportError:
    from campusops.services.rag.vector_store import vector_store, format_rag_context
    from campusops.services.rag.seed_documents import seed_knowledge_base


def run_rag_verification() -> None:
    print("1. Seeding University Knowledge Base (verifying idempotency)...")
    first_added = seed_knowledge_base()
    second_added = seed_knowledge_base()
    assert second_added == 0, f"Expected 0 chunks on second seed, got {second_added}"
    print(f"   PASS: Knowledge base ready (newly added={first_added}, total chunks={vector_store.count_chunks()}).")

    # Test 1: Semantic query
    print("\n2. Testing Semantic Query: 'I have fever, can I skip my test?' (Student Level 3)...")
    semantic_hits = vector_store.hybrid_search(
        query="I have fever, can I skip my test?",
        user_level=3,
        top_k=3,
    )
    assert semantic_hits, "No results returned for semantic query!"
    top_semantic = semantic_hits[0]
    assert "Medical Condonation" in top_semantic["title"], (
        f"Expected Medical Condonation Policy at rank 1, got: {top_semantic['title']}"
    )
    print(
        f"   PASS: Top hit -> {top_semantic['title']} "
        f"(RRF={top_semantic['rrf_score']}, Dense={top_semantic['dense_score']}, BM25={top_semantic['sparse_score']})"
    )

    # Test 2: Exact alphanumeric keyword queries
    print("\n3. Testing Exact Keyword Queries ('Form 7-B' and '75% attendance')...")
    form_hits = vector_store.hybrid_search(query="Form 7-B", user_level=3, top_k=3)
    assert form_hits and "Medical Condonation" in form_hits[0]["title"], (
        f"Form 7-B lookup failed: {form_hits}"
    )
    assert "Form 7-B" in form_hits[0]["text"]

    att_hits = vector_store.hybrid_search(query="75% attendance", user_level=3, top_k=3)
    assert att_hits and "Medical Condonation" in att_hits[0]["title"], (
        f"75% attendance lookup failed: {att_hits}"
    )
    print(f"   PASS: Exact keyword matches resolved to '{form_hits[0]['title']}'.")

    # Test 3: RBAC Pre-Filtering (Student Level 3 vs HOD Level 1)
    print("\n4. Testing RBAC Isolation for Confidential Faculty Grading Bylaws...")
    confidential_query = "confidential scaling formula Gaussian Z_adj Senate Bylaw GR-99"

    student_hits = vector_store.hybrid_search(
        query=confidential_query,
        user_level=3,
        top_k=3,
    )
    leaked = [
        h for h in student_hits
        if h["category"] == "CONFIDENTIAL_GRADING" or h["required_access_level"] < 3
    ]
    assert not leaked, f"SECURITY BREACH: Student retrieved restricted docs: {leaked}"
    print("   PASS: Level 3 (Student) received ZERO confidential faculty documents.")

    hod_hits = vector_store.hybrid_search(
        query=confidential_query,
        user_level=1,
        top_k=3,
    )
    assert hod_hits and hod_hits[0]["category"] == "CONFIDENTIAL_GRADING", (
        f"Expected HOD (Level 1) to retrieve Confidential Faculty Grading Bylaws, got: {hod_hits}"
    )
    print(f"   PASS: Level 1 (HOD) retrieved -> '{hod_hits[0]['title']}'.")

    # Test 4: Prompt Formatter Preview
    print("\n5. Formatted RAG Context Preview (Top 1 for Student):")
    print(format_rag_context(semantic_hits[:1]))

    print(">>> All Hybrid RAG + RBAC verification checks passed successfully! <<<")


if __name__ == "__main__":
    run_rag_verification()

