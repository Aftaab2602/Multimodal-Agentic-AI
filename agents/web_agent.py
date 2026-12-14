
import requests
import trafilatura

from ddgs import DDGS
from urllib.parse import urlparse

from agents.llm_client import ask_qwen


# ==================================================
# 1. CONFIGURATION
# ==================================================

REQUEST_TIMEOUT = 20

MAX_PAGE_LENGTH = 5000

SEARCH_RESULT_LIMIT = 5

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
)


# ==================================================
# 2. URL VALIDATION
# ==================================================

def validate_url(url):
    """
    Check whether a URL is valid and uses
    HTTP or HTTPS.
    """

    if not url:
        return False

    try:
        parsed_url = urlparse(url)

        return (
            parsed_url.scheme in ("http", "https")
            and bool(parsed_url.netloc)
        )

    except Exception:
        return False


# ==================================================
# 3. WEB SEARCH
# ==================================================

def search_web(query, max_results=SEARCH_RESULT_LIMIT):
    """
    Search DuckDuckGo with a retry and a simpler
    query fallback.

    Returns:
        list:
            Search results containing title, URL
            and snippet.

        dict:
            Error information if the search fails.
    """

    if not query or not query.strip():
        return {
            "error": "Please provide a search query."
        }

    # Try the original query first, followed by
    # a shorter version if necessary.
    queries = [
        query.strip(),
        " ".join(query.split()[:7])
    ]

    # Remove duplicate queries.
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

            for result in results:

                url = result.get("href", "")

                if not validate_url(url):
                    continue

                cleaned_results.append({
                    "title": result.get("title", "Untitled"),
                    "url": url,
                    "snippet": result.get("body", "")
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
# 4. WEBPAGE EXTRACTION
# ==================================================

def extract_webpage(url):
    """
    Download a webpage and extract its readable text.

    Returns:
        str:
            Extracted webpage content.

        None:
            If the webpage cannot be accessed
            or its content cannot be extracted.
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

        response.raise_for_status()

        # Check the final redirected URL as well.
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
            include_tables=True
        )

        if (
            extracted_text
            and len(extracted_text.strip()) >= 100
        ):

            return extracted_text.strip()

        return None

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
# 5. RESEARCH MATERIAL COLLECTION
# ==================================================

def collect_research_material(search_results):
    """
    Extract available webpage content and use
    search-result snippets as a fallback.

    Returns:
        research_material:
            Collected evidence for the LLM.

        sources:
            Source information for the final response.
    """

    research_material = []

    sources = []

    for result in search_results:

        title = result["title"]

        url = result["url"]

        snippet = result["snippet"]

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
# 6. RESEARCH PROMPT
# ==================================================

def create_research_prompt(query, research_material):
    """
    Prepare the collected evidence and research
    instructions for Qwen3.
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
You are a careful web research assistant.

RESEARCH QUESTION:

{query}


RETRIEVED RESEARCH MATERIAL:

{research_context}


INSTRUCTIONS:

1. Answer the research question using the supplied evidence.

2. Do not invent facts, statistics, examples or references.

3. Distinguish between information extracted from full webpages
   and information available only through search snippets.

4. Do not treat search-result snippets as complete articles.

5. If the available evidence is insufficient, clearly explain
   what information is missing.

6. Do not claim that a source supports a statement unless
   the supplied content provides evidence for it.

7. Organise the response using appropriate headings
   and concise explanations.

8. Mention relevant source titles when discussing findings.

9. Do not invent publication dates, author names or citations.

10. Identify any conflicting information between sources
    rather than silently choosing one version.
"""

    return prompt


# ==================================================
# 7. MAIN WEB RESEARCH FUNCTION
# ==================================================

def research_topic(query, max_results=SEARCH_RESULT_LIMIT):
    """
    Search the web, extract available webpage content
    and generate an evidence-based answer using Qwen3.

    Parameters:
        query:
            The user's research question.

        max_results:
            Maximum number of search results.

    Returns:
        dict:
            answer, sources and status.
    """

    # --------------------------------------------------
    # Step 1: Search DuckDuckGo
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
    # Step 2: Extract webpage evidence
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
    # Step 3: Prepare research prompt
    # --------------------------------------------------

    prompt = create_research_prompt(
        query=query,
        research_material=research_material
    )

    # --------------------------------------------------
    # Step 4: Generate answer using Qwen3
    # --------------------------------------------------

    try:

        answer = ask_qwen(
            prompt=prompt,
            max_tokens=800,
            thinking=False
        )

        if not answer or not answer.strip():

            return {
                "answer": (
                    "The web research was completed, "
                    "but the language model returned "
                    "an empty response."
                ),
                "sources": sources,
                "status": "empty_response"
            }

        return {
            "answer": answer,
            "sources": sources,
            "status": "success"
        }

    except Exception as error:

        return {
            "answer": (
                "The web research material was collected, "
                "but answer generation failed: "
                + str(error)
            ),
            "sources": sources,
            "status": "generation_failed"
        }


# ==================================================
# 8. MODULE TEST
# ==================================================

if __name__ == "__main__":

    print("Web Research Agent loaded successfully!")

    test_query = (
        "Recent developments in Retrieval-Augmented Generation "
        "and multi-agent AI systems"
    )

    print("\nTesting Web Research Agent...")
    print(f"Research query: {test_query}")

    result = research_topic(
        query=test_query,
        max_results=5
    )

    print("\nSTATUS:")
    print(result["status"])

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCES:")

    for source in result["sources"]:

        print(f"\nTitle: {source['title']}")
        print(f"URL: {source['url']}")
        print(f"Access: {source['access_type']}")
