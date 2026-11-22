import logging
from typing import Optional

try:
    from services.rag.vector_store import LocalHybridVectorStore, vector_store
except ImportError:
    from campusops.services.rag.vector_store import LocalHybridVectorStore, vector_store

logger = logging.getLogger(__name__)

UNIVERSITY_SEED_DOCUMENTS = [
    {
        "doc_id": "POL-EXAM-2026-01",
        "title": "Examination Attendance & Medical Condonation Policy",
        "category": "EXAM_RULES",
        "required_access_level": 3,  # Public / Student accessible
        "text": (
            "University Academic Regulation CS-402 governs minimum attendance requirements and medical "
            "condonation for all undergraduate and postgraduate examinations. Every student must maintain "
            "a minimum of 75% attendance in each registered course to be eligible to appear in the "
            "End-Semester Examination. "
            "If a student falls ill, has a fever, is hospitalized, or suffers a documented medical emergency "
            "that causes them to miss classes or an internal test, medical condonation may be granted "
            "provided their cumulative attendance is between 65% and 75%. "
            "To apply for medical condonation or a make-up test, the student must submit Form 7-B "
            "(Application for Medical Condonation) along with an official Medical Certificate signed by "
            "a registered medical practitioner or the Campus Health Center within 7 days of returning to "
            "classes. Applications submitted after the 7-day window or with attendance below 65% will "
            "automatically be rejected by the Examination Cell."
        ),
    },
    {
        "doc_id": "POL-HOSTEL-2026-02",
        "title": "Hostel Leave & Outpass Regulations",
        "category": "LEAVE_POLICY",
        "required_access_level": 3,  # Public / Student accessible
        "text": (
            "Under Circular #2024/19 (Hostel Residency & Gate Movement Rules), all hostel residents leaving "
            "campus overnight or during weekends must apply for a digital Outpass through the CampusOps "
            "portal. A Night Outpass requires dual approval from both the Hostel Warden and the student's "
            "registered Parent or Legal Guardian before 6:00 PM on the day of departure. "
            "Day scholars and hostel residents returning after 9:30 PM without an approved outpass will be "
            "flagged for disciplinary review by the Chief Warden. Emergency medical leave outpasses may be "
            "expedited by the on-duty Caretaker with immediate parent notification."
        ),
    },
    {
        "doc_id": "POL-FACULTY-CONF-03",
        "title": "Confidential Faculty Grading Bylaws",
        "category": "CONFIDENTIAL_GRADING",
        "required_access_level": 2,  # Restricted: Level 1 (HOD) & Level 2 (Staff) only; blocked for Level 3 (Student)
        "text": (
            "STRICTLY CONFIDENTIAL — FOR FACULTY AND HOD USE ONLY (Senate Bylaw GR-99). "
            "Relative grading moderation across core engineering courses follows the confidential Gaussian "
            "scaling formula: Z_adj = 0.85 * ((X - mu) / sigma) + delta_curve, where delta_curve is capped "
            "at +0.35 standard deviations and requires HOD countersignature before publication. "
            "Grade cutoffs for AA and AB grades must not exceed the top 18% of the cohort unless an "
            "exception memo is filed with the Dean of Academic Affairs. Students must never be shown raw "
            "moderation parameters or faculty committee deliberations."
        ),
    },
    {
        "doc_id": "POL-FEES-MCM-2026-04",
        "title": "Scholarship & Merit-cum-Means Guidelines",
        "category": "FEES",
        "required_access_level": 3,  # Public / Student accessible
        "text": (
            "The University Merit-cum-Means (MCM) Scholarship provides a 50% to 100% tuition fee waiver "
            "for eligible full-time undergraduate students. To qualify, the applicant's total annual family "
            "income must be strictly less than 5 LPA (INR 5,00,000 per annum), verified via an official "
            "Income Certificate issued by a Tehsildar or competent revenue authority. "
            "Academically, applicants must maintain a minimum CGPA of 8.0 out of 10.0 with zero active "
            "backlogs or disciplinary sanctions. Renewal applications must be uploaded to the Finance Cell "
            "portal within 15 days of semester registration."
        ),
    },
]


def seed_knowledge_base(store: Optional[LocalHybridVectorStore] = None) -> int:
    """
    Idempotently seeds official university documents into the local hybrid vector store.
    Returns the number of newly added chunks (0 if already seeded).
    """
    target_store = store or vector_store
    docs_to_insert = [
        doc for doc in UNIVERSITY_SEED_DOCUMENTS if not target_store.document_exists(doc["doc_id"])
    ]

    if not docs_to_insert:
        logger.info("Knowledge base already seeded (%d total chunks).", target_store.count_chunks())
        return 0

    added_chunks = target_store.add_documents(docs_to_insert)
    logger.info(
        "Seeded %d new university documents (%d chunks) into '%s'.",
        len(docs_to_insert),
        added_chunks,
        target_store.collection_name,
    )
    return added_chunks

