import psycopg
from google.genai import types

from app import config

search_query = """
SELECT
    publication_number,
    publication_date,
    notice_type,
    country,
    buyer_name,
    title,
    description,
    1 - (embedding <=> %(vector)s::vector) AS similarity
FROM notices
WHERE (%(country)s::text IS NULL OR country = %(country)s::text)
ORDER BY embedding <=> %(vector)s::vector
LIMIT 20
"""


def search_notices(query, country=None, limit=5):
    """Find the notices closest in meaning to the query, without duplicated titles."""
    result = config.gemini_client.models.embed_content(
        model=config.EMBEDDING_MODEL,
        contents=[types.Content(parts=[types.Part.from_text(text=f"task: search result | query: {query}")])],
        config=types.EmbedContentConfig(output_dimensionality=config.EMBEDDING_DIMENSIONS),
    )
    vector = str(result.embeddings[0].values)

    with psycopg.connect(config.DATABASE_URL) as conn:
        rows = conn.execute(search_query, {"vector": vector, "country": country}).fetchall()

    notices = []
    seen_titles = set()

    for number, date, notice_type, country_code, buyer, title, description, similarity in rows:
        if title.lower().strip() in seen_titles:
            continue
        seen_titles.add(title.lower().strip())

        notices.append({
            "publication_number": number,
            "publication_date": str(date),
            "notice_type": notice_type,
            "country": country_code,
            "buyer_name": buyer,
            "title": title,
            "description": description[:1500],
            "similarity": round(similarity, 3),
        })

        if len(notices) == limit:
            break

    return notices