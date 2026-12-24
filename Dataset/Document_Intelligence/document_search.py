"""
SupplyScope Document Search (Improved v5)
-----------------------------------------
Keyword/phrase search over local Word, text, PDF, and Excel documents.

v5 improvements:\n- Exact purchase-order lookup returns only the requested PO rows.\n- Multi-supplier questions return all matching supplier rows before ranking.
- Removes title-only passages from competing with useful procedural content.
- Uses query-aware synonyms for supply-chain procedure and scorecard questions.
- Returns more passages for broad procedural/factor queries.
- Preserves Excel row-level search and the existing search() API.

Run from project root:
    python Dataset/Document_Intelligence/document_search.py
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Dataset.Document_Intelligence.document_loader import SupplyScopeDocumentLoader


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has",
    "have", "how", "i", "if", "in", "into", "is", "it", "its", "me",
    "my", "of", "on", "or", "our", "please", "should", "so", "that",
    "the", "their", "them", "there", "this", "to", "us", "was", "we",
    "were", "what", "when", "where", "which", "who", "why", "will",
    "with", "would", "you", "your", "show", "find", "tell", "give",
    "explain", "about", "information", "details", "sample", "data",
    "according", "guide", "document", "uploaded", "considered",
    "processing", "steps", "factor", "factors",
}

FILE_TYPE_ALIASES = {
    "word": "docx", "doc": "docx", "docx": "docx",
    "text": "txt", "txt": "txt", "pdf": "pdf",
    "excel": "xlsx", "spreadsheet": "xlsx", "xlsx": "xlsx",
}

# Small, domain-specific expansions improve recall without requiring an NLP package.
SYNONYMS = {
    "step": {"step", "steps", "process", "procedure", "workflow"},
    "process": {"process", "procedure", "workflow", "step", "steps"},
    "purchase": {"purchase", "po", "order"},
    "order": {"order", "orders", "po", "purchase"},
    "asn": {"asn", "advance", "shipping", "notice", "shipment"},
    "grn": {"grn", "goods", "receipt", "receiving", "received"},
    "factor": {"factor", "factors", "indicator", "indicators", "metric", "metrics"},
    "evaluate": {"evaluate", "evaluating", "evaluation", "assess", "assessment", "review"},
    "performance": {"performance", "scorecard", "indicator", "indicators"},
    "reliability": {"reliability", "reliable", "reliability_score"},
    "lead": {"lead", "leadtime"},
    "time": {"time", "days", "duration"},
    "delivery": {"delivery", "deliveries", "on-time", "late", "delay", "delayed"},
    "quality": {"quality", "defect", "defects", "damage", "damaged"},
    "cost": {"cost", "price", "spend"},
    "supplier": {"supplier", "suppliers", "vendor", "vendors"},
    "inbound": {"inbound", "receiving", "receipt", "arriving"},
    "po": {"po", "purchase", "order"},
}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _variants(token: str) -> set[str]:
    variants = set(SYNONYMS.get(token, {token}))
    if len(token) > 4 and token.endswith("ies"):
        variants.add(token[:-3] + "y")
    if len(token) > 4 and token.endswith("ing"):
        variants.update({token[:-3], token[:-3] + "e"})
    if len(token) > 3 and token.endswith("ed"):
        variants.update({token[:-2], token[:-1]})
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        variants.add(token[:-1])
    return variants


def _terms(text: str) -> list[str]:
    return [
        token for token in _tokens(text)
        if token not in STOP_WORDS and (len(token) > 1 or token.isdigit())
    ]


def _make_segments(document: dict[str, Any], context_chars: int) -> list[dict[str, str]]:
    text = document.get("text", "")
    if not text.strip():
        return []

    source = document["source"]
    file_type = document["file_type"]

    if file_type == "xlsx":
        return [
            {"source": source, "file_type": file_type, "text": line.strip()}
            for line in text.splitlines() if line.strip()
        ]

    paragraphs = [part.strip() for part in re.split(r"\n+", text) if part.strip()]
    segments: list[dict[str, str]] = []
    for paragraph in paragraphs:
        if len(paragraph) <= context_chars:
            segments.append({"source": source, "file_type": file_type, "text": paragraph})
            continue

        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        current = ""
        for sentence in sentences:
            if len(sentence) > context_chars:
                if current:
                    segments.append({"source": source, "file_type": file_type, "text": current})
                    current = ""
                for start in range(0, len(sentence), context_chars):
                    part = sentence[start:start + context_chars].strip()
                    if part:
                        segments.append({"source": source, "file_type": file_type, "text": part})
            elif not current:
                current = sentence
            elif len(current) + len(sentence) + 1 <= context_chars:
                current += " " + sentence
            else:
                segments.append({"source": source, "file_type": file_type, "text": current})
                current = sentence
        if current:
            segments.append({"source": source, "file_type": file_type, "text": current})
    return segments


class SupplyScopeDocumentSearch:
    """Search passages with query-aware recall and relevance ranking."""

    def __init__(
        self,
        documents_dir: str | Path | None = None,
        context_chars: int = 700,
    ) -> None:
        self.loader = SupplyScopeDocumentLoader(documents_dir)
        self.context_chars = max(200, int(context_chars))
        self.documents: list[dict[str, Any]] = []
        self.segments: list[dict[str, str]] = []

    def build_index(self, refresh: bool = True) -> int:
        if refresh or not self.documents:
            self.documents = self.loader.load_all()
        self.segments = []
        for document in self.documents:
            self.segments.extend(_make_segments(document, self.context_chars))
        return len(self.segments)

    def search(
        self,
        query: str,
        top_k: int = 5,
        file_type: str | None = None,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must be a non-empty string.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        normalized_type = None
        if file_type:
            normalized_type = FILE_TYPE_ALIASES.get(file_type.strip().lower())
            if normalized_type is None:
                allowed = ", ".join(sorted(FILE_TYPE_ALIASES))
                raise ValueError(f"Unsupported file_type '{file_type}'. Use: {allowed}")

        if not self.segments:
            self.build_index()

        # -----------------------------------------------------
        # EXACT EXCEL RECORD LOOKUP
        # -----------------------------------------------------
        # For questions naming specific PO IDs or supplier names,
        # return every matching spreadsheet row before general
        # relevance ranking. This prevents one highly ranked row
        # from hiding the other records requested by the user.
        if normalized_type in (None, "xlsx"):
            excel_segments = [
                segment for segment in self.segments
                if segment["file_type"] == "xlsx"
            ]

            requested_po_numbers = re.findall(
                r"\bPO[-\s]?(\d{3,})\b",
                query,
                flags=re.IGNORECASE,
            )

            if requested_po_numbers:
                requested_po_ids = {
                    f"PO-{number}" for number in requested_po_numbers
                }
                exact_po_results = []

                for segment in excel_segments:
                    passage = segment["text"]
                    passage_po_numbers = re.findall(
                        r"\bPO[-\s]?(\d{3,})\b",
                        passage,
                        flags=re.IGNORECASE,
                    )
                    passage_po_ids = {
                        f"PO-{number}" for number in passage_po_numbers
                    }
                    matching_ids = requested_po_ids.intersection(passage_po_ids)

                    if matching_ids:
                        exact_po_results.append({
                            "source": segment["source"],
                            "file_type": segment["file_type"],
                            "score": 100.0,
                            "matched_terms": sorted(matching_ids),
                            "text": passage,
                        })

                # Do not fall back to unrelated rows when a specific PO
                # was requested but no matching record exists.
                return exact_po_results

            # Identify supplier names from the spreadsheet header and
            # rows, then detect which of those names the user mentioned.
            header_segment = next(
                (
                    segment for segment in excel_segments
                    if "Supplier_Name" in segment["text"]
                    and "|" in segment["text"]
                ),
                None,
            )

            if header_segment:
                headers = [
                    cell.strip()
                    for cell in header_segment["text"].split("|")
                ]
                supplier_column = next(
                    (
                        index for index, header in enumerate(headers)
                        if header.casefold() == "supplier_name".casefold()
                    ),
                    None,
                )

                if supplier_column is not None:
                    supplier_rows = []
                    known_supplier_names = set()

                    for segment in excel_segments:
                        cells = [
                            cell.strip()
                            for cell in segment["text"].split("|")
                        ]
                        if len(cells) != len(headers):
                            continue

                        supplier_name = cells[supplier_column].strip()
                        if not supplier_name or supplier_name == headers[supplier_column]:
                            continue

                        known_supplier_names.add(supplier_name)
                        supplier_rows.append((segment, supplier_name))

                    query_lower = query.casefold()
                    requested_suppliers = {
                        name for name in known_supplier_names
                        if name.casefold() in query_lower
                    }

                    if requested_suppliers:
                        supplier_results = []
                        for segment, supplier_name in supplier_rows:
                            if supplier_name not in requested_suppliers:
                                continue
                            supplier_results.append({
                                "source": segment["source"],
                                "file_type": segment["file_type"],
                                "score": 100.0,
                                "matched_terms": [supplier_name],
                                "text": segment["text"],
                            })

                        return supplier_results

        query_terms = _terms(query)
        if not query_terms:
            query_terms = _tokens(query)
        expanded_query: set[str] = set()
        for term in query_terms:
            expanded_query.update(_variants(term))

        query_phrase = " ".join(_tokens(query))
        results: list[dict[str, Any]] = []

        for segment in self.segments:
            if normalized_type and segment["file_type"] != normalized_type:
                continue

            passage = segment["text"]
            passage_lower = passage.lower()
            passage_tokens = set(_tokens(passage))
            expanded_passage: set[str] = set()
            for token in passage_tokens:
                expanded_passage.update(_variants(token))

            matched = sorted(expanded_query.intersection(expanded_passage))
            if not matched:
                continue

            coverage = len(matched) / max(1, len(expanded_query))
            score = coverage * 4.0
            if query_phrase and query_phrase in passage_lower:
                score += 3.0
            elif len(matched) >= 2:
                score += 0.5

            # Title-like short lines get a penalty; substantive instruction text gets a bonus.
            is_title_like = (
                len(passage) < 100
                and not re.search(r"[.!?]$", passage)
                and not re.search(r"\b(should|must|if|when|compare|confirm|check|review|record|hold|verify|use)\b", passage_lower)
                and passage.count("|") == 0
            )
            if is_title_like:
                score -= 2.5

            procedural_markers = {
                "review", "confirm", "compare", "inspect", "record", "check",
                "verify", "hold", "approve", "reject", "receive", "calculate",
                "supplier", "reliability", "delivery", "quality", "cost",
                "indicator", "measure", "lead", "score", "factor",
            }
            marker_hits = len(procedural_markers.intersection(passage_tokens))
            score += min(marker_hits, 5) * 0.25

            results.append({
                "source": segment["source"],
                "file_type": segment["file_type"],
                "score": round(score, 4),
                "matched_terms": matched,
                "text": passage,
            })

        results.sort(
            key=lambda item: (item["score"], len(item["matched_terms"]), len(item["text"])),
            reverse=True,
        )

        output: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for result in results:
            key = (result["source"], result["text"])
            if key in seen:
                continue
            seen.add(key)
            output.append(result)
            if len(output) >= top_k:
                break

        generic_data_request = any(
            term in {"sample", "data", "receiving", "spreadsheet", "records", "rows"}
            for term in _tokens(query)
        )
        if not output and normalized_type == "xlsx" and generic_data_request:
            for segment in self.segments:
                if segment["file_type"] != "xlsx" or segment["text"].startswith("[Sheet:"):
                    continue
                output.append({
                    "source": segment["source"],
                    "file_type": segment["file_type"],
                    "score": 0.0,
                    "matched_terms": [],
                    "text": segment["text"],
                    "fallback": True,
                })
                if len(output) >= top_k:
                    break
        return output

    def format_results(
        self,
        query: str,
        top_k: int = 5,
        file_type: str | None = None,
    ) -> str:
        results = self.search(query, top_k=top_k, file_type=file_type)
        if not results:
            return (
                f"No matching passages were found for: {query}\n"
                "Try different keywords or remove the file-type filter."
            )
        lines = [f"Document search results for: {query}"]
        for index, result in enumerate(results, start=1):
            lines.extend([
                "",
                f"{index}. Source: {result['source']} ({result['file_type']})",
                f"   Ranking score: {result['score']}",
                f"   Matched terms: {', '.join(result['matched_terms']) or 'none; generic Excel data preview'}",
                f"   Evidence: {result['text']}",
            ])
        return "\n".join(lines)


def main() -> int:
    searcher = SupplyScopeDocumentSearch()
    try:
        count = searcher.build_index()
    except Exception as exc:
        print(f"Could not build document search index: {exc}")
        return 1

    print("SUPPLYSCOPE DOCUMENT SEARCH (IMPROVED v5)")
    print(f"Searchable text segments: {count}")
    print("Optional file filters: word, text, pdf, excel")
    print("Enter a question. Type 'exit' to stop.")

    while True:
        try:
            query = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting document search.")
            return 0
        if query.lower() in {"exit", "quit"}:
            print("Exiting document search.")
            return 0
        if not query:
            continue

        file_type = input("Filter by file type (Enter for all): ").strip() or None
        try:
            print(searcher.format_results(query, top_k=10, file_type=file_type))
        except Exception as exc:
            print(f"Search failed: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
