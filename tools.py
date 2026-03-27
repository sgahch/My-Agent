import concurrent.futures
import json
import math
import os
from copy import deepcopy
from typing import Any

import arxiv
import requests
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from database import get_vector_db
from rag_pipeline import (
    append_sparse_records,
    build_fulltext_documents,
    download_pdf,
    format_retrieved_chunk,
    hybrid_retrieve,
    load_sparse_records,
    paper_already_indexed,
)
from research_harness import CURRENT_YEAR, DEFAULT_MIN_RELEVANCE, MAX_COUNT

SEMANTIC_SCHOLAR_TIMEOUT_SECONDS = 8
MAX_REWRITE_LIMIT = 2
MIN_CANDIDATE_POOL = 12
MAX_CANDIDATE_POOL = 30


def _contains_non_ascii(value: str | None) -> bool:
    return any(ord(char) > 127 for char in str(value or ""))


def _looks_like_broken_placeholder(value: str | None) -> bool:
    cleaned = str(value or "").strip()
    if not cleaned:
        return False
    if "?" not in cleaned:
        return False
    return not any(char.isalnum() for char in cleaned.replace("?", ""))


def _candidate_pool_size(count: int) -> int:
    return min(MAX_CANDIDATE_POOL, max(MIN_CANDIDATE_POOL, count * 5))


def _looks_like_category(value: str | None) -> bool:
    if not value:
        return False
    return "." in value or value.lower() in {"cs", "math", "physics", "stat", "econ", "q-bio", "q-fin", "eess", "astro-ph", "cond-mat"}


def _sanitize_query_term(value: str) -> str:
    return " ".join(str(value).replace('"', " ").replace("\n", " ").split())


def _translate_search_term(value: str | None) -> str:
    cleaned = _sanitize_query_term(value or "")
    if not cleaned:
        return ""
    if not _contains_non_ascii(cleaned):
        return cleaned

    rewriter = _make_rewriter()
    if rewriter is None:
        return ""

    prompt = (
        "Translate the following research search phrase into concise English keywords for arXiv search.\n"
        "Return JSON only with key: query.\n"
        "Keep it short, factual, and searchable.\n"
        "Do not explain.\n\n"
        f"phrase: {cleaned}\n"
    )
    try:
        response = rewriter.invoke(prompt)
        payload = _parse_json_object(getattr(response, "content", response))
    except Exception:
        payload = {}

    translated = _sanitize_query_term(payload.get("query") or "")
    if translated and not _contains_non_ascii(translated) and not _looks_like_broken_placeholder(translated):
        return translated
    return ""


def _build_arxiv_query(filters: dict[str, Any]) -> str:
    parts: list[str] = []
    translated_topic = _translate_search_term(filters.get("topic"))
    translated_title = _translate_search_term(filters.get("paper_title"))
    translated_author = _translate_search_term(filters.get("author"))
    translated_fallback = _translate_search_term(filters.get("question"))

    if translated_title:
        parts.append(f'ti:"{translated_title}"')
    if translated_topic:
        parts.append(f'all:"{translated_topic}"')
    if translated_author:
        parts.append(f'au:"{translated_author}"')
    if filters.get("category"):
        category = filters["category"]
        if _looks_like_category(category):
            parts.append(f"cat:{category}")
        else:
            translated_category = _translate_search_term(category)
            if translated_category:
                parts.append(f'all:"{translated_category}"')

    if not parts:
        fallback = translated_fallback or "research papers"
        parts.append(f'all:"{fallback}"')

    return " AND ".join(parts)


def _result_to_candidate(result: arxiv.Result) -> dict[str, Any]:
    authors = [author.name for author in result.authors]
    categories = list(result.categories or [])
    return {
        "result": result,
        "title": result.title.strip(),
        "summary": " ".join(result.summary.split()),
        "authors": authors,
        "year": result.published.year if result.published else None,
        "categories": categories,
        "primary_category": getattr(result, "primary_category", None),
        "arxiv_id": result.entry_id.rstrip("/").split("/")[-1],
        "citation_count": None,
        "semantic_score": 0.0,
        "time_score": 0.0,
        "citation_score": 0.0,
        "overall_score": 0.0,
        "title_match": False,
        "author_match": True,
        "category_match": True,
        "year_match": True,
        "citation_match": True,
        "passes_hard_filters": True,
    }


def _search_candidates(filters: dict[str, Any], pool_size: int) -> tuple[str, list[dict[str, Any]]]:
    query = _build_arxiv_query(filters)
    search = arxiv.Search(query=query, max_results=pool_size, sort_by=arxiv.SortCriterion.Relevance)
    results = list(arxiv.Client().results(search))
    return query, [_result_to_candidate(result) for result in results]


def _candidate_text(candidate: dict[str, Any]) -> str:
    authors = ", ".join(candidate["authors"])
    categories = ", ".join(candidate["categories"])
    return (
        f"title: {candidate['title']}\n"
        f"summary: {candidate['summary']}\n"
        f"authors: {authors}\n"
        f"categories: {categories}\n"
        f"year: {candidate['year'] or 'unknown'}"
    )


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def _token_overlap_score(query: str, text: str) -> float:
    query_tokens = {token for token in query.lower().split() if len(token) > 1}
    text_tokens = {token for token in text.lower().split() if len(token) > 1}
    if not query_tokens or not text_tokens:
        return 0.0
    return len(query_tokens & text_tokens) / len(query_tokens)


def _fetch_semantic_scholar_metadata(candidate: dict[str, Any]) -> dict[str, Any]:
    fields = "title,year,citationCount,authors,fieldsOfStudy"
    try:
        response = requests.get(
            f"https://api.semanticscholar.org/graph/v1/paper/ARXIV:{candidate['arxiv_id']}",
            params={"fields": fields},
            timeout=SEMANTIC_SCHOLAR_TIMEOUT_SECONDS,
        )
        if response.ok:
            return response.json()
    except requests.RequestException:
        pass

    try:
        response = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search/match",
            params={"query": candidate["title"], "fields": fields},
            timeout=SEMANTIC_SCHOLAR_TIMEOUT_SECONDS,
        )
        if response.ok:
            return response.json()
    except requests.RequestException:
        pass

    return {}


def _enrich_candidates_with_citations(candidates: list[dict[str, Any]], limit: int) -> None:
    subset = candidates[:limit]
    if not subset:
        return

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(subset))) as executor:
        future_map = {executor.submit(_fetch_semantic_scholar_metadata, candidate): candidate for candidate in subset}
        for future in concurrent.futures.as_completed(future_map):
            candidate = future_map[future]
            try:
                payload = future.result() or {}
            except Exception:
                payload = {}

            citation_count = payload.get("citationCount")
            if isinstance(citation_count, int):
                candidate["citation_count"] = citation_count


def _text_matches(expected: str | None, actual: str) -> bool:
    if not expected:
        return True
    normalized_expected = "".join(expected.lower().split())
    normalized_actual = "".join(actual.lower().split())
    return (
        normalized_expected == normalized_actual
        or normalized_expected in normalized_actual
        or normalized_actual in normalized_expected
    )


def _author_matches(expected: str | None, authors: list[str]) -> bool:
    if not expected:
        return True
    return any(_text_matches(expected, author) for author in authors)


def _category_matches(expected: str | None, categories: list[str]) -> bool:
    if not expected:
        return True
    lowered_expected = expected.lower()
    lowered_categories = [category.lower() for category in categories]
    return any(
        lowered_expected == category
        or lowered_expected in category
        or category in lowered_expected
        for category in lowered_categories
    )


def _time_score(requested_year: int | None, candidate_year: int | None) -> tuple[float, bool]:
    if candidate_year is None:
        return 0.0, requested_year is None
    if requested_year is not None:
        delta = abs(candidate_year - requested_year)
        return max(0.0, 1.0 - (delta / 3.0)), delta == 0
    age = max(CURRENT_YEAR - candidate_year, 0)
    return max(0.0, 1.0 - min(age, 10) / 10.0), True


def _citation_score(requested_min_citations: int, actual_citations: int | None) -> tuple[float, bool]:
    if requested_min_citations <= 0:
        return 0.0, True
    if actual_citations is None:
        return 0.0, True
    return min(1.0, actual_citations / requested_min_citations), actual_citations >= requested_min_citations


def _score_candidates(question: str, filters: dict[str, Any], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not candidates:
        return []

    scoring_query = question or filters.get("topic") or filters.get("paper_title") or "research papers"
    _, embeddings = get_vector_db()
    candidate_texts = [_candidate_text(candidate) for candidate in candidates]

    try:
        query_vector = embeddings.embed_query(scoring_query)
        candidate_vectors = embeddings.embed_documents(candidate_texts)
        semantic_scores = [_cosine_similarity(query_vector, vector) for vector in candidate_vectors]
    except Exception:
        semantic_scores = [_token_overlap_score(scoring_query, text) for text in candidate_texts]

    min_citations = int(filters.get("citation_count") or 0)

    for candidate, semantic_score in zip(candidates, semantic_scores):
        time_score, year_match = _time_score(filters.get("year"), candidate["year"])
        citation_score, citation_match = _citation_score(min_citations, candidate.get("citation_count"))
        title_match = _text_matches(filters.get("paper_title"), candidate["title"])
        author_match = _author_matches(filters.get("author"), candidate["authors"])
        category_match = _category_matches(filters.get("category"), candidate["categories"])

        score = semantic_score * 0.72 + time_score * 0.20 + citation_score * 0.08
        if filters.get("paper_title"):
            score += 0.22 if title_match else -0.20
        if filters.get("author"):
            score += 0.08 if author_match else -0.08
        if filters.get("category"):
            score += 0.06 if category_match else -0.06

        candidate["semantic_score"] = round(semantic_score, 4)
        candidate["time_score"] = round(time_score, 4)
        candidate["citation_score"] = round(citation_score, 4)
        candidate["overall_score"] = round(score, 4)
        candidate["title_match"] = title_match
        candidate["author_match"] = author_match
        candidate["category_match"] = category_match
        candidate["year_match"] = year_match
        candidate["citation_match"] = citation_match
        candidate["passes_hard_filters"] = all(
            [
                title_match or not filters.get("paper_title"),
                author_match or not filters.get("author"),
                category_match or not filters.get("category"),
                year_match or not filters.get("year"),
                citation_match or min_citations <= 0,
            ]
        )

    return sorted(
        candidates,
        key=lambda item: (
            item["overall_score"],
            item["semantic_score"],
            item["year"] or 0,
            item.get("citation_count") or 0,
        ),
        reverse=True,
    )


def _should_rewrite(ranked_candidates: list[dict[str, Any]], filters: dict[str, Any], min_relevance_score: float) -> bool:
    if not ranked_candidates:
        return True
    top_candidate = ranked_candidates[0]
    if filters.get("paper_title") and top_candidate["title_match"]:
        return False
    return top_candidate["semantic_score"] < min_relevance_score


def _make_rewriter() -> ChatOpenAI | None:
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_API_BASE")
    if not api_key or not base_url:
        return None
    model = os.getenv("OPENAI_REWRITE_MODEL") or os.getenv("OPENAI_MODEL") or "Qwen/Qwen2.5-7B-Instruct"
    return ChatOpenAI(model=model, temperature=0, openai_api_key=api_key, base_url=base_url)


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    text = str(raw_text).strip()
    fenced = text.replace("```json", "").replace("```", "").strip()
    try:
        payload = json.loads(fenced)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        start = fenced.find("{")
        end = fenced.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return {}
        try:
            payload = json.loads(fenced[start : end + 1])
            return payload if isinstance(payload, dict) else {}
        except Exception:
            return {}


def _rewrite_search_filters(
    question: str,
    current_filters: dict[str, Any],
    ranked_candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    if current_filters.get("paper_title"):
        return current_filters

    rewriter = _make_rewriter()
    if rewriter is None:
        return current_filters

    failures = [
        {
            "title": candidate["title"],
            "year": candidate["year"],
            "semantic_score": candidate["semantic_score"],
        }
        for candidate in ranked_candidates[:5]
    ]

    prompt = (
        "You are rewriting an arXiv search request after weak retrieval.\n"
        "Return JSON only with keys: topic, paper_title, author, category.\n"
        "Keep the request faithful to the user.\n"
        "Prefer concise English search terms that arXiv can match.\n"
        "Do not invent new years or citation thresholds.\n"
        "If the current query is already good, return the existing values.\n\n"
        f"user_question: {question}\n"
        f"current_filters: {current_filters}\n"
        f"top_failed_candidates: {failures}\n"
    )

    try:
        response = rewriter.invoke(prompt)
        payload = _parse_json_object(getattr(response, "content", response))
    except Exception:
        return current_filters

    rewritten = deepcopy(current_filters)
    changed = False
    for key in ("topic", "paper_title", "author", "category"):
        value = payload.get(key)
        if isinstance(value, str):
            cleaned = " ".join(value.split()).strip()
            if cleaned and cleaned != current_filters.get(key):
                rewritten[key] = cleaned
                changed = True

    return rewritten if changed else current_filters


def _format_candidate(candidate: dict[str, Any], rank: int) -> str:
    authors = ", ".join(candidate["authors"][:3]) or "n/a"
    categories = ", ".join(candidate["categories"][:3]) or "n/a"
    citations = candidate["citation_count"] if candidate["citation_count"] is not None else "n/a"
    return (
        f"{rank}. {candidate['title']} | year={candidate['year'] or 'n/a'} | "
        f"score={candidate['overall_score']:.3f} | semantic={candidate['semantic_score']:.3f} | "
        f"citations={citations} | authors={authors} | categories={categories}"
    )


@tool
def arxiv_research_tool(
    question: str,
    topic: str | None = None,
    paper_title: str | None = None,
    author: str | None = None,
    year: int | None = None,
    category: str | None = None,
    citation_count: int = 0,
    count: int = 3,
    sort_mode: str = "relevance_then_recency",
    rewrite_limit: int = 1,
    min_relevance_score: float = DEFAULT_MIN_RELEVANCE,
) -> str:
    """Search arXiv with structured filters, rerank candidates, and ingest full-text semantic chunks."""

    bounded_count = max(1, min(int(count), MAX_COUNT))
    bounded_rewrite_limit = max(0, min(int(rewrite_limit), MAX_REWRITE_LIMIT))
    min_relevance = float(min_relevance_score or DEFAULT_MIN_RELEVANCE)

    base_filters = {
        "question": (question or "").strip(),
        "topic": (topic or "").strip() or None,
        "paper_title": (paper_title or "").strip() or None,
        "author": (author or "").strip() or None,
        "year": int(year) if year else None,
        "category": (category or "").strip() or None,
        "citation_count": max(0, int(citation_count or 0)),
        "count": bounded_count,
        "sort_mode": sort_mode or "relevance_then_recency",
        "rewrite_limit": bounded_rewrite_limit,
        "min_relevance_score": min_relevance,
    }

    if not any([base_filters["topic"], base_filters["paper_title"], base_filters["author"], base_filters["category"]]):
        return "No actionable search filters were provided."

    pool_size = _candidate_pool_size(bounded_count)
    attempt_logs: list[str] = []
    search_filters = deepcopy(base_filters)
    final_ranked: list[dict[str, Any]] = []

    for attempt in range(bounded_rewrite_limit + 1):
        query, candidates = _search_candidates(search_filters, pool_size)
        if search_filters["citation_count"] > 0:
            _enrich_candidates_with_citations(candidates, limit=min(len(candidates), 10))

        ranked = _score_candidates(base_filters["question"], search_filters, candidates)
        top_semantic = ranked[0]["semantic_score"] if ranked else 0.0
        attempt_logs.append(
            f"attempt={attempt + 1} query={query} candidates={len(ranked)} top_semantic={top_semantic:.3f}"
        )

        final_ranked = ranked
        if not _should_rewrite(ranked, search_filters, min_relevance):
            break
        if attempt >= bounded_rewrite_limit:
            break

        rewritten_filters = _rewrite_search_filters(base_filters["question"], search_filters, ranked)
        if rewritten_filters == search_filters:
            break
        search_filters = rewritten_filters

    filtered = [candidate for candidate in final_ranked if candidate["passes_hard_filters"]]
    selected = (filtered or final_ranked)[:bounded_count]
    if not selected:
        return "No papers were found after structured retrieval and reranking.\n" + "\n".join(attempt_logs)

    db, _ = get_vector_db()
    already_indexed: list[str] = []
    to_download: list[dict[str, Any]] = []
    for candidate in selected:
        if paper_already_indexed(candidate["arxiv_id"]):
            already_indexed.append(candidate["title"])
        else:
            to_download.append(candidate)

    downloaded_payloads: list[dict[str, Any]] = []
    if to_download:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(to_download))) as executor:
            futures = [executor.submit(download_pdf, candidate) for candidate in to_download]
            for future in concurrent.futures.as_completed(futures):
                payload = future.result()
                if payload:
                    downloaded_payloads.append(payload)

    existing_chunk_ids = {record["chunk_id"] for record in load_sparse_records()}
    indexed_titles: list[str] = []
    failed_ingestion: list[str] = []
    total_chunks = 0

    for payload in downloaded_payloads:
        documents, records = build_fulltext_documents(
            payload["candidate"],
            payload["path"],
            payload["safe_title"],
        )
        if not documents:
            failed_ingestion.append(payload["candidate"]["title"])
            continue

        docs_to_add = []
        ids_to_add: list[str] = []
        records_to_add: list[dict[str, Any]] = []
        for document, record in zip(documents, records):
            chunk_id = record["chunk_id"]
            if chunk_id in existing_chunk_ids:
                continue
            docs_to_add.append(document)
            ids_to_add.append(chunk_id)
            records_to_add.append(record)
            existing_chunk_ids.add(chunk_id)

        if not docs_to_add:
            already_indexed.append(payload["candidate"]["title"])
            continue

        try:
            db.add_documents(docs_to_add, ids=ids_to_add)
            append_sparse_records(records_to_add)
        except Exception:
            failed_ingestion.append(payload["candidate"]["title"])
            continue

        indexed_titles.append(payload["candidate"]["title"])
        total_chunks += len(docs_to_add)

    lines = [
        "Structured retrieval summary:",
        f"sort_mode={base_filters['sort_mode']}",
        *attempt_logs,
        "ranked_results:",
        *[_format_candidate(candidate, index) for index, candidate in enumerate(selected, start=1)],
    ]
    if indexed_titles:
        lines.append(f"indexed_fulltext_papers={', '.join(indexed_titles)}")
        lines.append(f"indexed_fulltext_chunks={total_chunks}")
    if already_indexed:
        lines.append(f"already_indexed={', '.join(already_indexed)}")
    if failed_ingestion:
        lines.append(f"failed_fulltext_ingestion={', '.join(failed_ingestion)}")
    return "\n".join(lines)


@tool
def query_research_db(question: str) -> str:
    """Query the local research database with hybrid retrieval and reranking."""
    if not str(question or "").strip():
        return "Please provide a research question for local retrieval."
    if not load_sparse_records():
        return "No indexed full-text chunks were found in the local research database."

    docs = hybrid_retrieve(question)
    if not docs:
        return "No relevant local documents were found."
    return "\n\n".join(["Hybrid retrieval summary:"] + [format_retrieved_chunk(doc, index) for index, doc in enumerate(docs, start=1)])


@tool
def summarize_paper_tool(paper_title: str) -> str:
    """Summarize a paper title."""
    return f"Summary request accepted for: {paper_title}"
