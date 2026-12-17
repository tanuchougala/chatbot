"""Persistent local token-usage tracking for AgriSathi."""
import sqlite3
from datetime import date
from pathlib import Path

class UsageBudgetExceeded(RuntimeError):
    pass

class ProviderQuotaExceeded(RuntimeError):
    pass

class ProviderUnavailable(RuntimeError):
    pass

class UsageManager:
    def __init__(self, database_path, daily_token_budget=175000):
        self.database_path = str(database_path)
        self.daily_token_budget = max(1000, int(daily_token_budget))
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS daily_usage (
                usage_date TEXT PRIMARY KEY,
                request_count INTEGER NOT NULL DEFAULT 0,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                estimated_tokens INTEGER NOT NULL DEFAULT 0,
                failed_requests INTEGER NOT NULL DEFAULT 0
            )""")

    def _connect(self):
        return sqlite3.connect(self.database_path, timeout=10)

    @staticmethod
    def estimate_input_tokens(messages):
        chars = sum(
            len(m.get("content", "")) if isinstance(m.get("content", ""), str)
            else len(str(m.get("content", "")))
            for m in (messages or [])
        )
        return max(1, (chars + 2) // 3)

    def _ensure_today(self, db):
        today = date.today().isoformat()
        db.execute("INSERT OR IGNORE INTO daily_usage (usage_date) VALUES (?)", (today,))
        return db.execute(
            """SELECT request_count, input_tokens, output_tokens,
                      estimated_tokens, failed_requests
               FROM daily_usage WHERE usage_date = ?""", (today,)
        ).fetchone()

    def can_start(self, estimated_tokens):
        with self._connect() as db:
            row = self._ensure_today(db)
        used = int(row[1]) + int(row[2]) + int(row[3])
        return used + max(0, int(estimated_tokens)) <= self.daily_token_budget

    def record_success(self, input_tokens, output_tokens, estimated_tokens):
        with self._connect() as db:
            self._ensure_today(db)
            db.execute(
                """UPDATE daily_usage SET request_count=request_count+1,
                   input_tokens=input_tokens+?, output_tokens=output_tokens+?,
                   estimated_tokens=estimated_tokens+? WHERE usage_date=?""",
                (int(input_tokens), int(output_tokens), int(estimated_tokens), date.today().isoformat())
            )

    def record_failure(self):
        with self._connect() as db:
            self._ensure_today(db)
            db.execute(
                "UPDATE daily_usage SET failed_requests=failed_requests+1 WHERE usage_date=?",
                (date.today().isoformat(),)
            )

    def snapshot(self):
        with self._connect() as db:
            row = self._ensure_today(db)
        requests, inp, out, estimated, failures = row
        used = int(inp) + int(out) + int(estimated)
        return {
            "date": date.today().isoformat(), "requests": int(requests),
            "input_tokens": int(inp), "output_tokens": int(out),
            "estimated_tokens": int(estimated), "failed_requests": int(failures),
            "tracked_tokens": used, "daily_budget": self.daily_token_budget,
            "remaining_budget": max(0, self.daily_token_budget - used),
        }
