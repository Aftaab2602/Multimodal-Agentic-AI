
import requests
import trafilatura
import ipaddress

from ddgs import DDGS
from urllib.parse import urlparse, urldefrag, urlunparse

from agents.llm_client import ask_qwen


# ==================================================
# 1. CONFIGURATION
# ==================================================

REQUEST_TIMEOUT = 20

MAX_PAGE_LENGTH = 6000

SEARCH_RESULT_LIMIT = 5

MAX_ALLOWED_RESULTS = 10

MIN_EXTRACTED_LENGTH = 100

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
)


# ==================================================
# 2. URL VALIDATION
# ==================================================

def validate_url(url):
    """
    Validate a URL and allow HTTP or HTTPS addresses.

    Reject local hostnames and non-public IP addresses.
    """

    if not url:
        return False

    try:

        parsed_url = urlparse(url)

        if parsed_url.scheme not in ("http", "https"):
            return False

        hostname = parsed_url.hostname

        if not hostname:
            return False

        if parsed_url.username or parsed_url.password:
            return False

        if hostname.lower() in {
            "localhost",
            "localhost.localdomain"
        }:
            return False

        try:

            ip = ipaddress.ip_address(hostname)

            if not ip.is_global:
                return False

        except ValueError:
            pass

        return True

    except Exception:
        return False


# ==================================================
# 3. URL NORMALISATION
# ==================================================

def normalize_url(url):
    """
    Remove fragments and unnecessary trailing slashes
    to help identify duplicate URLs.
    """

    if not validate_url(url):
        return None

    try:

        url = urldefrag(url)[0]

        parsed = urlparse(url)

        normalized = urlunparse((
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            parsed.path.rstrip("/") or "/",
            parsed.params,
            parsed.query,
            ""
        ))

        return normalized

    except Exception:
        return None


# ==================================================
# 4. WEB SEARCH
# ==================================================

def search_web(query, max_results=SEARCH_RESULT_LIMIT):
    """
    Search DuckDuckGo and return cleaned search results.

    Returns:
        list: Search results containing title, URL and snippet.

        dict: Error information if the search fails.
    """

    if not query or not query.strip():

        return {
            "error": "Please provide a search query."
        }

    try:
        max_results = int(max_results)
    except (TypeError, ValueError):
        max_results = SEARCH_RESULT_LIMIT

    max_results = max(
        1,
        min(max_results, MAX_ALLOWED_RESULTS)
    )

    queries = [
        query.strip(),
        " ".join(query.split()[:7])
    ]

    queries = list(dict.fromkeys(queries))

    errors = []

    for search_query in queries:

        try:

            with DDGS(timeout=REQUEST_TIMEOUT) as ddgs:

                results = list(
                    ddgs.text(
                        search_query,
                        max_results=max_results,
                        safesearch="moderate"
                    )
                )

            if not results:
                continue

            cleaned_results = []

            seen_urls = set()

            for result in results:

                url = normalize_url(
                    result.get("href", "")
                )

                if not url:
                    continue

                if url in seen_urls:
                    continue

                seen_urls.add(url)

                cleaned_results.append({

                    "title": (
                        result.get("title")
                        or "Untitled"
                    ),

                    "url": url,

                    "snippet": (
                        result.get("body") or ""
                    ).strip()

                })

            if cleaned_results:
                return cleaned_results

        except Exception as error:

            errors.append(
                f"{search_query}: {str(error)}"
            )

    error_message = (
        "; ".join(errors)
        if errors
        else "No usable search results were returned."
    )

    return {
        "error": (
            "DuckDuckGo search was unsuccessful. "
            + error_message
        )
    }


# ==================================================
# 5. WEBPAGE EXTRACTION
# ==================================================

def extract_webpage(url):
    """
    Download a webpage and extract its readable text.

    Returns:
        str: Extracted webpage content.

        None: If extraction is unsuccessful.
    """

    if not validate_url(url):
        return None

    headers = {

        "User-Agent": USER_AGENT,

        "Accept": (
            "text/html,application/xhtml+xml,"
            "application/xml;q=0.9,*/*;q=0.8"
        )

    }

    try:

        response = requests.get(
            url,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True
        )

        try:

            response.raise_for_status()

            # Validate the final redirected address.
            if not validate_url(response.url):
                return None

            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()

            if "text/html" not in content_type:
                return None

            extracted_text = trafilatura.extract(
                response.text,
                url=response.url,
                include_comments=False,
                include_tables=True,
                favor_precision=True
            )

            if (
                extracted_text
                and len(extracted_text.strip())
                >= MIN_EXTRACTED_LENGTH
            ):

                return extracted_text.strip()

            return None

        finally:
            response.close()

    except requests.RequestException as error:

        print(
            f"Website access failed: {url} - {error}"
        )

        return None

    except Exception as error:

        print(
            f"Extraction failed: {url} - {error}"
        )

        return None


# ==================================================
# 6. RESEARCH MATERIAL COLLECTION
# ==================================================

def collect_research_material(search_results):
    """
    Collect webpage content and use search snippets
    as a fallback when webpage extraction fails.

    Returns:
        research_material: Evidence for the LLM.

        sources: Source information for the response.
    """

    research_material = []

    sources = []

    for result in search_results:

        title = result.get("title", "Untitled")

        url = result.get("url", "")

        snippet = result.get("snippet", "")

        if not validate_url(url):
            continue

        webpage_text = extract_webpage(url)

        if webpage_text:

            evidence = webpage_text[:MAX_PAGE_LENGTH]

            access_type = "Full webpage extracted"

        elif snippet and snippet.strip():

            evidence = snippet.strip()

            access_type = "Search-result snippet only"

        else:

            print(
                f"No readable content available: {url}"
            )

            continue

        research_material.append({

            "title": title,

            "url": url,

            "content": evidence,

            "access_type": access_type

        })

        sources.append({

            "title": title,

            "url": url,

            "access_type": access_type

        })

    return research_material, sources


# ==================================================
# 7. RESEARCH PROMPT
# ==================================================

def create_research_prompt(query, research_material):
    """
    Prepare evidence and instructions for Qwen3.
    """

    research_context = ""

    for index, item in enumerate(
        research_material,
        start=1
    ):

        research_context += (

            f"\n\nSOURCE {index}"

            f"\nTitle: {item['title']}"

            f"\nURL: {item['url']}"

            f"\nEvidence type: {item['access_type']}"

            f"\nContent: {item['content']}"

        )

    prompt = f"""
You are a careful and evidence-based web research assistant.

Your task is to answer the user's exact research question
using the supplied web research material.

==================================================
RESEARCH QUESTION
==================================================

{query}


==================================================
RETRIEVED RESEARCH MATERIAL
==================================================

{research_context}


==================================================
RESEARCH INSTRUCTIONS
==================================================

1. Focus directly on the user's exact question.

2. Do not replace the question with a broader or
   unrelated topic.

3. Use the supplied research material as your
   primary evidence.

4. Do not invent facts, statistics, examples,
   publication dates or references.

5. Distinguish between full webpage content
   and search-result snippets.

6. Do not treat search snippets as complete articles.

7. Only make claims supported by the supplied evidence.

8. If the evidence is insufficient, clearly explain
   what information is missing.

9. If sources disagree, identify the disagreement
   rather than silently choosing one version.

10. Use appropriate headings and structured paragraphs.

11. Mention source titles when discussing important findings.

12. Do not claim to have accessed or read a full webpage
    when only its search-result snippet was available.

13. Separate factual findings from your own interpretation.

14. Do not include unsupported citations or source details.

15. Avoid unnecessary repetition and generic explanations.

==================================================
EXPECTED RESPONSE
==================================================

Provide:

- A direct answer to the research question.
- Important findings supported by the evidence.
- Relevant explanations and comparisons, where appropriate.
- Any limitations in the available evidence.
- Source titles and URLs where relevant.

Write clearly, accurately and professionally.
"""

    return prompt


# ==================================================
# 8. MAIN WEB RESEARCH FUNCTION
# ==================================================

def research_topic(query, max_results=SEARCH_RESULT_LIMIT):
    """
    Search the web, extract evidence and generate
    an answer using Qwen3.

    Returns:
        dict containing answer, sources and status.
    """

    if not query or not query.strip():

        return {

            "answer": "Please provide a research question.",

            "sources": [],

            "status": "invalid_query"

        }

    # --------------------------------------------------
    # STEP 1: WEB SEARCH
    # --------------------------------------------------

    search_results = search_web(
        query=query,
        max_results=max_results
    )

    if isinstance(search_results, dict):

        return {

            "answer": (
                "Web search failed: "
                + search_results.get(
                    "error",
                    "Unknown search error."
                )
            ),

            "sources": [],

            "status": "search_failed"

        }

    if not search_results:

        return {

            "answer": "No usable search results were found.",

            "sources": [],

            "status": "no_results"

        }

    # --------------------------------------------------
    # STEP 2: COLLECT WEBPAGE EVIDENCE
    # --------------------------------------------------

    research_material, sources = (
        collect_research_material(search_results)
    )

    if not research_material:

        return {

            "answer": (
                "Search results were found, but no readable "
                "webpage content or usable search snippets "
                "were available."
            ),

            "sources": [],

            "status": "no_readable_evidence"

        }

    # --------------------------------------------------
    # STEP 3: CREATE RESEARCH PROMPT
    # --------------------------------------------------

    prompt = create_research_prompt(
        query=query,
        research_material=research_material
    )

    # --------------------------------------------------
    # STEP 4: GENERATE ANSWER USING QWEN
    # --------------------------------------------------

    try:

        answer = ask_qwen(
            prompt=prompt,
            max_tokens=1800,
            thinking=False
        )

        if not isinstance(answer, str) or not answer.strip():

            return {

                "answer": (
                    "Web research was completed, but the "
                    "language model returned an empty response."
                ),

                "sources": sources,

                "status": "empty_response"

            }

        return {

            "answer": answer.strip(),

            "sources": sources,

            "status": "success"

        }

    except Exception as error:

        return {

            "answer": (
                "Web research material was collected, "
                "but answer generation failed: "
                + str(error)
            ),

            "sources": sources,

            "status": "generation_failed"

        }


# ==================================================
# 9. MODULE INFORMATION
# ==================================================

def get_web_agent_info():
    """
    Return Web Research Agent configuration.
    """

    return {

        "agent": "web_research",

        "search_engine": "DuckDuckGo",

        "extraction_engine": "Trafilatura",

        "search_result_limit": SEARCH_RESULT_LIMIT,

        "maximum_results": MAX_ALLOWED_RESULTS,

        "maximum_page_length": MAX_PAGE_LENGTH,

        "status": "configured"

    }


# ==================================================
# 10. MODULE TEST
# ==================================================

if __name__ == "__main__":

    print("Web Research Agent loaded successfully!")

    print(
        f"Search engine: DuckDuckGo"
    )

    print(
        f"Extraction engine: Trafilatura"
    )

    print(
        f"Maximum search results: {MAX_ALLOWED_RESULTS}"
    )
