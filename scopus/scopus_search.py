"""
scopus_search.py - reusable client for the Scopus Search API (advanced-search syntax).

Endpoint : https://api.elsevier.com/content/search/scopus
Docs     : https://dev.elsevier.com/documentation/SCOPUSSearchAPI.wadl
Syntax   : https://dev.elsevier.com/sc_search_tips.html
Limits   : https://dev.elsevier.com/api_key_settings.html

Dependencies: requests (required), pandas (optional, only for to_dataframe).

Credentials are read from environment variables so the file can be shared
without leaking a key:

    SCOPUS_API_KEY     required
    SCOPUS_INSTTOKEN   optional institutional token (needed off-campus for
                       the COMPLETE view, i.e. for abstracts)

Notebook use
------------
    from scopus_search import ScopusClient, build_query, to_dataframe

    q = build_query(
        [["large language model*", "LLM*"], ["agent*"], ["benchmark*", "evaluation"]],
        field="TITLE-ABS-KEY", year_from=2022, doctypes=["ar", "cp"],
    )
    client = ScopusClient()
    print(client.count(q))            # 1 request; check size before downloading
    records = client.search(q)        # all results, with abstracts if entitled
    df = to_dataframe(records)

Command line
------------
    python scopus_search.py 'ABS("rashomon set") AND PUBYEAR > 2019' -o out.csv
    python scopus_search.py 'TITLE-ABS-KEY(automl)' --count-only
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Iterable, Iterator, Sequence

import requests

__all__ = [
    "ScopusClient",
    "ScopusError",
    "QuotaExceeded",
    "build_query",
    "flatten_entry",
    "to_dataframe",
    "save_records",
]

BASE_URL = "https://api.elsevier.com/content/search/scopus"

# Maximum page size per view (Elsevier "API key settings" page).
MAX_COUNT = {"STANDARD": 200, "COMPLETE": 25}

# Page size granted to keys without subscriber entitlement, in any view.
NON_SUBSCRIBER_COUNT = 25

# Offset paging (start=...) cannot go past this many results; cursor paging can.
OFFSET_LIMIT = 5000

log = logging.getLogger("scopus_search")


class ScopusError(RuntimeError):
    """The API returned an error that retrying will not fix."""

    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


class QuotaExceeded(ScopusError):
    """Weekly quota used up. `reset_at` is when it resets (UTC), if reported."""

    def __init__(self, reset_at: datetime | None):
        when = reset_at.isoformat() if reset_at else "unknown time"
        super().__init__(429, f"weekly quota exceeded; resets at {when}")
        self.reset_at = reset_at


# --------------------------------------------------------------------------
# Query builder
# --------------------------------------------------------------------------

def _quote(term: str) -> str:
    """Wrap multi-word terms in double quotes (Scopus 'loose phrase').

    Terms already wrapped in "..." or {...} (exact phrase) are left as is.
    """
    term = term.strip()
    if not term:
        raise ValueError("empty search term")
    if term[0] in '"{':
        return term
    return f'"{term}"' if any(ch.isspace() for ch in term) else term


def build_query(
    concept_groups: Sequence[Sequence[str]],
    field: str = "TITLE-ABS-KEY",
    year_from: int | None = None,
    year_to: int | None = None,
    doctypes: Iterable[str] | None = None,
    languages: Iterable[str] | None = None,
    subject_areas: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
    extra: str | None = None,
) -> str:
    """Build a Scopus advanced-search string.

    concept_groups : list of synonym lists. Terms inside a group are OR-ed,
                     groups are AND-ed (the usual systematic-review structure).
    field          : field code applied to every group: "ABS" (abstract only,
                     closest to an arXiv abstract search), "TITLE-ABS-KEY",
                     "TITLE", "TITLE-ABS", "AUTHKEY", "ALL", ...
    year_from/to   : inclusive publication-year bounds.
    doctypes       : Scopus codes, e.g. ["ar", "cp", "re"]
                     (article, conference paper, review).
    languages      : e.g. ["english"].
    subject_areas  : Scopus codes, e.g. ["COMP", "MATH"].
    exclude        : terms removed with AND NOT, in the same field.
    extra          : raw advanced-search fragment AND-ed at the end.

    The web UI's LIMIT-TO(...) / EXCLUDE(...) refinements are not accepted by
    the API; use DOCTYPE(), LANGUAGE(), SUBJAREA(), PUBYEAR instead (this
    function does).
    """
    if not concept_groups or any(len(g) == 0 for g in concept_groups):
        raise ValueError("concept_groups must be a non-empty list of non-empty lists")

    parts = [
        f"{field}({' OR '.join(_quote(t) for t in group)})" for group in concept_groups
    ]
    # PUBYEAR only supports strict > and <, so shift the inclusive bounds by one.
    if year_from is not None:
        parts.append(f"PUBYEAR > {int(year_from) - 1}")
    if year_to is not None:
        parts.append(f"PUBYEAR < {int(year_to) + 1}")

    def any_of(code: str, values: Iterable[str]) -> str:
        return "(" + " OR ".join(f"{code}({v})" for v in values) + ")"

    if doctypes:
        parts.append(any_of("DOCTYPE", doctypes))
    if languages:
        parts.append(any_of("LANGUAGE", languages))
    if subject_areas:
        parts.append(any_of("SUBJAREA", subject_areas))

    query = " AND ".join(parts)
    if exclude:
        query += f" AND NOT {field}({' OR '.join(_quote(t) for t in exclude)})"
    if extra:
        query += f" AND ({extra})"
    return query


# --------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------

class ScopusClient:
    """Thin client for the Scopus Search API with paging, throttling and retries."""

    def __init__(
        self,
        api_key: str | None = None,
        insttoken: str | None = None,
        min_interval: float = 0.2,
        max_retries: int = 5,
        timeout: float = 60.0,
        session: requests.Session | None = None,
    ):
        """
        min_interval : seconds between requests. The documented throttle is
                       9 requests/s; 0.2 s stays well below it.
        max_retries  : retries for throttling (429), 5xx and network errors.
        """
        self.api_key = api_key or os.environ.get("SCOPUS_API_KEY")
        if not self.api_key:
            raise ValueError(
                "No API key: pass api_key=... or set the SCOPUS_API_KEY environment variable."
            )
        self.insttoken = insttoken or os.environ.get("SCOPUS_INSTTOKEN")
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.timeout = timeout
        self.session = session or requests.Session()
        self._last_request = 0.0
        # Filled from response headers after every request.
        self.quota_limit: int | None = None
        self.quota_remaining: int | None = None
        self.quota_reset: datetime | None = None

    # -- low level ---------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        headers = {"X-ELS-APIKey": self.api_key, "Accept": "application/json"}
        if self.insttoken:
            headers["X-ELS-Insttoken"] = self.insttoken
        return headers

    def _read_quota(self, resp: requests.Response) -> None:
        def as_int(name: str) -> int | None:
            try:
                return int(resp.headers[name])
            except (KeyError, ValueError):
                return None

        limit, remaining, reset = (
            as_int("X-RateLimit-Limit"),
            as_int("X-RateLimit-Remaining"),
            as_int("X-RateLimit-Reset"),
        )
        if limit is not None:
            self.quota_limit = limit
        if remaining is not None:
            self.quota_remaining = remaining
        if reset is not None:
            self.quota_reset = datetime.fromtimestamp(reset, tz=timezone.utc)

    @staticmethod
    def _error_message(resp: requests.Response) -> str:
        try:
            body = resp.json()
        except ValueError:
            return resp.text[:300]
        err = body.get("service-error", {}).get("status") or body.get("error-response") or body
        if isinstance(err, dict):
            code = err.get("statusCode") or err.get("error-code") or ""
            text = err.get("statusText") or err.get("error-message") or json.dumps(err)[:300]
            return f"{code} {text}".strip()
        return str(err)[:300]

    def _get(self, params: dict[str, Any]) -> dict[str, Any]:
        """One GET with throttling and retries. Returns the 'search-results' object."""
        attempt = 0
        while True:
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()

            try:
                resp = self.session.get(
                    BASE_URL, params=params, headers=self._headers(), timeout=self.timeout
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                attempt += 1
                if attempt > self.max_retries:
                    raise
                log.warning("network error (%s); retry %d/%d", exc, attempt, self.max_retries)
                time.sleep(min(2 ** attempt, 60))
                continue

            self._read_quota(resp)

            if resp.status_code == 200:
                return resp.json()["search-results"]

            if resp.status_code == 429:
                # 429 means either "weekly quota used up" (do not retry) or
                # "too many requests per second" (back off and retry).
                status = resp.headers.get("X-ELS-Status", "")
                if "QUOTA_EXCEEDED" in status.upper() or self.quota_remaining == 0:
                    raise QuotaExceeded(self.quota_reset)
                retryable = True
            else:
                retryable = resp.status_code >= 500

            if retryable and attempt < self.max_retries:
                attempt += 1
                delay = min(2 ** attempt, 60)
                log.warning(
                    "HTTP %d; retry %d/%d in %ds",
                    resp.status_code, attempt, self.max_retries, delay,
                )
                time.sleep(delay)
                continue

            raise ScopusError(resp.status_code, self._error_message(resp))

    # -- public ------------------------------------------------------------

    def count(self, query: str) -> int:
        """Number of documents matching `query` (costs one request)."""
        res = self._get({"query": query, "count": 1, "view": "STANDARD", "field": "dc:identifier"})
        return int(res.get("opensearch:totalResults") or 0)

    def iter_entries(
        self,
        query: str,
        view: str = "COMPLETE",
        max_results: int | None = None,
        page_size: int | None = None,
        sort: str | None = None,
        fields: Iterable[str] | None = None,
        pagination: str = "auto",
        fallback_to_standard: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Yield raw API entries (one dict per document).

        view        : "COMPLETE" (abstracts, all authors, keywords; needs
                      subscriber entitlement; 25 per request) or "STANDARD"
                      (no abstracts; 200 per request).
        max_results : stop after this many documents (None = all).
        sort        : e.g. "-coverDate", "-citedby-count", "relevancy".
        fields      : restrict returned fields, e.g. ["dc:title", "prism:doi"].
        pagination  : "cursor" (no 5000 cap), "offset" (5000 cap), or "auto"
                      (cursor, falling back to offset if the key is refused).
        fallback_to_standard : if COMPLETE is refused for this key/network,
                      warn and continue with STANDARD instead of raising.
        """
        view = view.upper()
        if view not in MAX_COUNT:
            raise ValueError(f"view must be one of {sorted(MAX_COUNT)}")
        if pagination not in ("auto", "cursor", "offset"):
            raise ValueError("pagination must be 'auto', 'cursor' or 'offset'")

        use_cursor = pagination in ("auto", "cursor")
        base: dict[str, Any] = {"query": query}
        if sort:
            base["sort"] = sort
        if fields:
            base["field"] = ",".join(fields)

        cursor, start, yielded, first = "*", 0, 0, True
        size_cap: int | None = None  # set when the key's service level allows less
        while True:
            size = min(page_size or MAX_COUNT[view], MAX_COUNT[view], size_cap or 10**9)
            params = dict(base, view=view, count=size)
            if use_cursor:
                params["cursor"] = cursor
            else:
                if start >= OFFSET_LIMIT:
                    log.warning(
                        "Stopped at %d results: offset paging cannot go further. "
                        "Split the query (e.g. by PUBYEAR) or use cursor paging.",
                        OFFSET_LIMIT,
                    )
                    return
                params["start"] = start

            try:
                res = self._get(params)
            except QuotaExceeded:
                raise
            except ScopusError as exc:
                # Entitlement problems show up on the first request only.
                if first and exc.status in (400, 401, 403):
                    too_many = "maximum number allowed" in str(exc).lower()
                    if too_many and size > NON_SUBSCRIBER_COUNT:
                        # Keys without subscriber entitlement get 25 per request
                        # in every view.
                        log.warning(
                            "Page size %d refused for this key's service level; "
                            "using %d per request.", size, NON_SUBSCRIBER_COUNT,
                        )
                        size_cap = NON_SUBSCRIBER_COUNT
                        continue
                    if view == "COMPLETE" and fallback_to_standard and exc.status != 400:
                        log.warning(
                            "COMPLETE view refused (%s). Falling back to STANDARD: "
                            "results will have NO abstracts. Run from the institution's "
                            "network/VPN or set SCOPUS_INSTTOKEN to get them.", exc,
                        )
                        view = "STANDARD"
                        continue
                    if use_cursor and pagination == "auto":
                        log.warning(
                            "Cursor paging refused (%s). Falling back to offset paging "
                            "(max %d results).", exc, OFFSET_LIMIT,
                        )
                        use_cursor = False
                        continue
                raise
            first = False

            entries = res.get("entry") or []
            # An empty result set comes back as a single {"error": "..."} entry.
            entries = [e for e in entries if "error" not in e]
            if not entries:
                return

            for entry in entries:
                yield entry
                yielded += 1
                if max_results is not None and yielded >= max_results:
                    return

            total = int(res.get("opensearch:totalResults") or 0)
            if yielded >= total:
                return
            if use_cursor:
                nxt = (res.get("cursor") or {}).get("@next")
                if not nxt or nxt == cursor:
                    return
                cursor = nxt
            else:
                start += len(entries)

    def search(self, query: str, raw: bool = False, **kwargs: Any) -> list[dict[str, Any]]:
        """Run `query` and return a list of flat records (or raw entries if raw=True).

        Keyword arguments are passed to iter_entries (view, max_results, sort, ...).
        """
        entries = self.iter_entries(query, **kwargs)
        return list(entries) if raw else [flatten_entry(e) for e in entries]

    def search_by_year(
        self, query: str, years: Iterable[int], raw: bool = False, **kwargs: Any
    ) -> list[dict[str, Any]]:
        """Run `query` once per publication year and merge the results.

        Use this when cursor paging is not available for the key and the query
        has more than 5000 results: each year is fetched separately, so only a
        single year with more than 5000 results would be truncated (a warning
        is logged if that happens). Duplicates are removed on EID.

            client.search_by_year(q, range(2022, 2027))
        """
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for year in years:
            n_before = len(out)
            for entry in self.iter_entries(f"({query}) AND PUBYEAR = {int(year)}", **kwargs):
                key = entry.get("eid") or entry.get("dc:identifier")
                if key in seen:
                    continue
                seen.add(key)
                out.append(entry if raw else flatten_entry(entry))
            log.info("PUBYEAR = %d: %d records", year, len(out) - n_before)
        return out


# --------------------------------------------------------------------------
# Record handling
# --------------------------------------------------------------------------

def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def flatten_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Turn one raw API entry into a flat dict with stable column names.

    Fields that the view did not return are None (e.g. `abstract` in STANDARD).
    Multi-valued fields are joined with "; ".
    """
    cover_date = entry.get("prism:coverDate") or ""
    authors = [a.get("authname") for a in _as_list(entry.get("author")) if a.get("authname")]
    affils = _as_list(entry.get("affiliation"))
    links = {l.get("@ref"): l.get("@href") for l in _as_list(entry.get("link"))}
    keywords = entry.get("authkeywords")
    cited = entry.get("citedby-count")

    def uniq(values: Iterable[str | None]) -> str | None:
        seen = list(dict.fromkeys(v for v in values if v))
        return "; ".join(seen) or None

    return {
        "scopus_id": (entry.get("dc:identifier") or "").replace("SCOPUS_ID:", "") or None,
        "eid": entry.get("eid"),
        "doi": entry.get("prism:doi"),
        "title": entry.get("dc:title"),
        "abstract": entry.get("dc:description"),
        "first_author": entry.get("dc:creator"),
        "authors": "; ".join(authors) or None,
        "year": int(cover_date[:4]) if cover_date[:4].isdigit() else None,
        "cover_date": cover_date or None,
        "source_title": entry.get("prism:publicationName"),
        "volume": entry.get("prism:volume"),
        "issue": entry.get("prism:issueIdentifier"),
        "pages": entry.get("prism:pageRange"),
        "issn": entry.get("prism:issn") or entry.get("prism:eIssn"),
        "doc_type": entry.get("subtypeDescription"),
        "source_type": entry.get("prism:aggregationType"),
        "author_keywords": "; ".join(k.strip() for k in keywords.split("|")) if keywords else None,
        "affiliations": uniq(a.get("affilname") for a in affils),
        "countries": uniq(a.get("affiliation-country") for a in affils),
        "cited_by": int(cited) if str(cited or "").isdigit() else None,
        "open_access": {"1": True, "0": False}.get(str(entry.get("openaccess")), None),
        "scopus_url": links.get("scopus"),
    }


def to_dataframe(records: list[dict[str, Any]]):
    """Records -> pandas DataFrame, de-duplicated on EID."""
    import pandas as pd

    df = pd.DataFrame.from_records(records)
    if "eid" in df.columns:
        df = df.drop_duplicates(subset="eid").reset_index(drop=True)
    return df


def save_records(records: list[dict[str, Any]], path: str, overwrite=False) -> None:
    """Write records to .csv, .jsonl or .json (chosen by file extension)."""
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} exists; use a new name or overwrite=True")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        columns = list(dict.fromkeys(k for r in records for k in r))
        # utf-8-sig so Excel opens non-ASCII author names correctly.
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)
    elif ext == ".jsonl":
        with open(path, "w", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    elif ext == ".json":
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(records, fh, ensure_ascii=False, indent=2)
    else:
        raise ValueError("output file must end in .csv, .jsonl or .json")

def log_run(path, query, total, records, view, quota):
    row = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "query": query, "view": view, "total_reported": total,
           "saved": len(records),
           "with_abstract": sum(1 for r in records if r.get("abstract")),
           "truncated": len(records) < total, "quota_remaining": quota}
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new: w.writeheader()
        w.writerow(row)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a Scopus advanced-search query through the Scopus Search API."
    )
    parser.add_argument("query", help="advanced-search string, e.g. 'ABS(automl) AND PUBYEAR > 2020'")
    parser.add_argument("-o", "--output", help="output file (.csv, .jsonl or .json)")
    parser.add_argument("--view", default="COMPLETE", choices=["COMPLETE", "STANDARD"],
                        help="COMPLETE includes abstracts (default); STANDARD does not")
    parser.add_argument("--max-results", type=int, default=None, help="stop after N documents")
    parser.add_argument("--sort", default=None, help="e.g. -coverDate, -citedby-count, relevancy")
    parser.add_argument("--pagination", default="auto", choices=["auto", "cursor", "offset"])
    parser.add_argument("--count-only", action="store_true",
                        help="print the number of matching documents and exit")
    parser.add_argument("--api-key", default=None, help="default: $SCOPUS_API_KEY")
    parser.add_argument("--insttoken", default=None, help="default: $SCOPUS_INSTTOKEN")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        client = ScopusClient(api_key=args.api_key, insttoken=args.insttoken)
        total = client.count(args.query)
        print(f"{total} documents match", file=sys.stderr)
        if args.count_only:
            print(total)
            return 0
        if not args.output:
            parser.error("--output is required unless --count-only is given")
        records = client.search(
            args.query, view=args.view, max_results=args.max_results,
            sort=args.sort, pagination=args.pagination,
        )
        save_records(records, args.output)
    except (ScopusError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    with_abstract = sum(1 for r in records if r.get("abstract"))
    print(
        f"saved {len(records)} records ({with_abstract} with abstract) to {args.output}; "
        f"quota remaining: {client.quota_remaining}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())