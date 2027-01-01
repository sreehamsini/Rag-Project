import sqlite3
import json
import os
from datetime import datetime
from ..rag_config import config

class LoggerDB:
    def __init__(self, db_path: str = None):
        self.db_path = db_path or config.LOG_DB_PATH
        self._init_db()

    def _init_db(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                username TEXT,
                query TEXT,
                response TEXT,
                sources TEXT,
                latency REAL,
                model TEXT,
                error TEXT
            )
        ''')
        
        # Migrations: Add new columns if they don't exist
        try:
            cursor.execute("ALTER TABLE logs ADD COLUMN timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP")
        except sqlite3.OperationalError:
            pass
            
        conn.commit()
        conn.close()

    def log_query(self, username, query, response, sources, latency, model, error=None):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        cursor.execute('''
            INSERT INTO logs (timestamp, username, query, response, sources, latency, model, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (now, username, query, response, json.dumps(sources), latency, model, error))
        conn.commit()
        conn.close()

    def get_recent_logs(self, limit=100):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM logs ORDER BY id DESC LIMIT ?", (limit,))
        logs = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return logs
