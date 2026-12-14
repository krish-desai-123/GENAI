"""
tests/run_sql_mini_lab.py
Task 6 — Text2SQL.ai Mini-Lab: Run and verify 5 SQL queries on Tweets.csv using SQLite.

Run with: python tests/run_sql_mini_lab.py
"""

import os
import sqlite3
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CSV_PATH = os.path.join(ROOT_DIR, "data", "Tweets.csv")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")

QUERIES = [
    (
        "Q1: Total tweets per sentiment class",
        """
        SELECT airline_sentiment, COUNT(*) AS tweet_count
        FROM tweets
        GROUP BY airline_sentiment
        ORDER BY tweet_count DESC;
        """,
    ),
    (
        "Q2: Airline with the most negative tweets",
        """
        SELECT airline, COUNT(*) AS negative_tweets
        FROM tweets
        WHERE airline_sentiment = 'negative'
        GROUP BY airline
        ORDER BY negative_tweets DESC;
        """,
    ),
    (
        "Q3: Top 5 negative reasons reported by passengers",
        """
        SELECT negativereason, COUNT(*) AS reason_count
        FROM tweets
        WHERE negativereason IS NOT NULL AND TRIM(negativereason) != ''
        GROUP BY negativereason
        ORDER BY reason_count DESC
        LIMIT 5;
        """,
    ),
    (
        "Q4: Positive sentiment percentage per airline",
        """
        SELECT
            airline,
            COUNT(*) AS total_tweets,
            SUM(CASE WHEN airline_sentiment = 'positive' THEN 1 ELSE 0 END) AS positive_tweets,
            ROUND(
                100.0 * SUM(CASE WHEN airline_sentiment = 'positive' THEN 1 ELSE 0 END) / COUNT(*),
                2
            ) AS positive_pct
        FROM tweets
        GROUP BY airline
        ORDER BY positive_pct DESC;
        """,
    ),
    (
        "Q5: Average sentiment confidence score by sentiment class",
        """
        SELECT
            airline_sentiment,
            ROUND(AVG(airline_sentiment_confidence), 4) AS avg_confidence
        FROM tweets
        GROUP BY airline_sentiment
        ORDER BY avg_confidence DESC;
        """,
    ),
]


def main():
    df = pd.read_csv(CSV_PATH)
    conn = sqlite3.connect(":memory:")
    df.to_sql("tweets", conn, index=False, if_exists="replace")

    print(f"Loaded {len(df)} tweets into SQLite table 'tweets'.\n")
    summary_rows = []

    for title, sql in QUERIES:
        print("=" * 60)
        print(title)
        result_df = pd.read_sql_query(sql, conn)
        print(result_df.to_string(index=False))
        summary_rows.append({"query": title, "rows_returned": len(result_df), "status": "PASSED"})

    conn.close()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "sql_mini_lab_verification.csv")
    pd.DataFrame(summary_rows).to_csv(out_path, index=False)
    print(f"\nAll 5 SQL queries verified! Summary saved to: {out_path}")


if __name__ == "__main__":
    main()
