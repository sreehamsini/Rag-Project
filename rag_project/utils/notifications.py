import sqlite3
import os
import json
from datetime import datetime
from ..rag_config import config

class NotificationManager:
    def __init__(self, db_path: str = None):
        self.db_path = db_path or config.LOG_DB_PATH
        self._init_db()

    def _init_db(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                type TEXT,
                title TEXT,
                message TEXT,
                metadata TEXT,
                is_read INTEGER DEFAULT 0
            )
        ''')
        
        # Migrations: Add new columns if they don't exist
        try:
            cursor.execute("ALTER TABLE notifications ADD COLUMN timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP")
        except sqlite3.OperationalError:
            pass
            
        try:
            cursor.execute("ALTER TABLE notifications ADD COLUMN is_read INTEGER DEFAULT 0")
        except sqlite3.OperationalError:
            pass
            
        conn.commit()
        conn.close()

    def add_notification(self, type, title, message, metadata=None):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        cursor.execute('''
            INSERT INTO notifications (timestamp, type, title, message, metadata)
            VALUES (?, ?, ?, ?, ?)
        ''', (now, type, title, message, json.dumps(metadata) if metadata else None))
        conn.commit()
        conn.close()

    def get_notifications(self, unread_only=False, limit=50):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        query = "SELECT * FROM notifications"
        if unread_only:
            query += " WHERE is_read = 0"
        query += " ORDER BY id DESC LIMIT ?"
        cursor.execute(query, (limit,))
        notifications = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return notifications

    def mark_as_read(self, notification_id):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("UPDATE notifications SET is_read = 1 WHERE id = ?", (notification_id,))
        conn.commit()
        conn.close()
