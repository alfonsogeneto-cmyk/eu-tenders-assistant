import re

import psycopg

from app import config

schema_description = """
Table: notices (one row per EU public tender notice about pallets, storage and logistics)

Columns:
- publication_number (TEXT, primary key): notice ID, like '413074-2026'
- publication_date (DATE): from 2024-03-01 to 2026-12-18
- notice_type (TEXT):
    'cn-standard' = open call for tenders (the buyer is looking for suppliers)
    'can-standard' = contract award notice (result: the contract was awarded)
    'can-modif' = modification of an awarded contract
    'veat' = intention to award directly, without competition
    'pin-only', 'pin-rtl', 'pin-cfc-standard', 'pin-cfc-social', 'pin-buyer' = prior information notices (planned purchases)
    other rare types: 'qu-sy', 'pmc', 'cn-social', 'can-social', 'corr'
- country (TEXT): buyer country, ISO 3-letter code ('ESP' = Spain, 'FRA' = France, 'DEU' = Germany, 'POL' = Poland, 'ITA' = Italy...)
- category (TEXT): main category in English, e.g. 'Storage and warehousing services', 'Pallets', 'Warehousing services', 'Road transport services'
- buyer_name (TEXT): public buyer, in its own language
- title (TEXT): 'Country – Category – original title'
- language (TEXT): language code of the description ('fra', 'deu', 'spa'...)
- description (TEXT): free text in the buyer's language
- estimated_value (NUMERIC): estimated value, NULL in 57% of notices
- estimated_currency (TEXT): currency of estimated_value ('EUR', 'SEK', 'RON', 'NOK'...)
- total_value (NUMERIC): total value; for 'can-standard' it is the awarded value. NULL in 34% of notices
- total_currency (TEXT): currency of total_value

Rules for values:
- NEVER add or average values in different currencies. Filter the currency inside the
  aggregate, e.g. SUM(estimated_value) FILTER (WHERE estimated_currency = 'EUR'),
  or GROUP BY the currency column.
- When a result uses values, also count how many notices had a value, because many are NULL.
"""

sql_system_prompt = f"""You write PostgreSQL queries to answer questions about EU public tenders.

{schema_description}

Rules:
- Write exactly ONE SELECT query. Never write INSERT, UPDATE, DELETE, DROP or any other command.
- Use only the table and columns described above.
- For text searches in titles or descriptions use ILIKE, e.g. title ILIKE '%pallet%'.
- Add LIMIT 20 unless the query returns a single aggregated row.
- Never filter by currency in WHERE when the question also asks for counts. Count all
  matching notices, and filter the currency only inside the sum.
- The data does NOT contain winners, suppliers, bidders or contract documents. If the
  question needs information that is not in the columns, return exactly: NOT_AVAILABLE
- Return ONLY the SQL query (or NOT_AVAILABLE), with no explanation and no markdown.
"""

forbidden = r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|copy)\b"


def run_sql(question):
    """Write a safe SELECT query for the question, run it and return the result."""
    response = config.groq_client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[
            {"role": "system", "content": sql_system_prompt},
            {"role": "user", "content": question},
        ],
        reasoning_effort="low",
    )
    tokens = response.usage.total_tokens

    sql = response.choices[0].message.content.strip()
    sql = sql.removeprefix("```sql").removeprefix("```").removesuffix("```").strip()
    sql = sql.rstrip(";").strip()

    if sql == "NOT_AVAILABLE":
        return {"sql": None, "error": "This information is not in the data.", "tokens": tokens}

    is_select = sql.lower().startswith(("select", "with"))
    has_one_statement = ";" not in sql
    has_forbidden = re.search(forbidden, sql.lower()) is not None

    if not (is_select and has_one_statement and not has_forbidden):
        return {"sql": sql, "error": "Query rejected: it is not a single safe SELECT.", "tokens": tokens}

    try:
        with psycopg.connect(config.DATABASE_URL) as conn:
            conn.read_only = True
            conn.execute("SET statement_timeout = '5s'")
            with conn.cursor() as cur:
                cur.execute(sql)
                columns = [c.name for c in cur.description]
                rows = cur.fetchall()
    except psycopg.Error as error:
        return {"sql": sql, "error": f"SQL error: {str(error)[:300]}", "tokens": tokens}

    return {"sql": sql, "columns": columns, "rows": [list(map(str, r)) for r in rows], "tokens": tokens}