import sqlite3
import os
import json
import uuid
from datetime import datetime
from typing import List, Dict, Any

class ChatHistoryManager:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                username TEXT,
                title TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT,
                role TEXT,
                content TEXT,
                sources TEXT,
                retrieval_info TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metadata TEXT,
                FOREIGN KEY (conversation_id) REFERENCES conversations (id) ON DELETE CASCADE
            )
        ''')
        conn.commit()
        conn.close()

    def create_conversation(self, conv_id: str, username: str, title: str):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT OR REPLACE INTO conversations (id, username, title, updated_at)
            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        ''', (conv_id, username, title))
        conn.commit()
        conn.close()

    def add_message(self, conv_id: str, role: str, content: str, sources: List = None, retrieval_info: Dict = None):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO messages (conversation_id, role, content, sources, retrieval_info)
            VALUES (?, ?, ?, ?, ?)
        ''', (conv_id, role, content, json.dumps(sources) if sources else None, json.dumps(retrieval_info) if retrieval_info else None))
        cursor.execute('UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?', (conv_id,))
        conn.commit()
        conn.close()

    def get_conversations(self, username: str):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM conversations WHERE username = ? ORDER BY updated_at DESC', (username,))
        convs = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return convs

    def get_messages(self, conv_id: str):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC', (conv_id,))
        msgs = []
        for row in cursor.fetchall():
            d = dict(row)
            d['sources'] = json.loads(d['sources']) if d['sources'] else []
            d['retrieval_info'] = json.loads(d['retrieval_info']) if d['retrieval_info'] else {}
            msgs.append(d)
        conn.close()
        return msgs

    def delete_conversation(self, conv_id: str):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('DELETE FROM conversations WHERE id = ?', (conv_id,))
        conn.commit()
        conn.close()
