import hashlib
import hmac
import os
import secrets
import sqlite3
import threading
import time as _time
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional

from ..rag_config import config

try:
    from argon2 import PasswordHasher
    from argon2.exceptions import VerifyMismatchError, VerificationError, InvalidHash, Argon2Error
    ph = PasswordHasher()
except Exception:
    ph = None

_failed_attempts: dict = {}
_lockout_until: dict = {}


def _pbkdf2_hash(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"pbkdf2_sha256${salt.hex()}${dk.hex()}"


def _pbkdf2_verify(stored_hash: str, password: str) -> bool:
    try:
        scheme, salt_hex, dk_hex = stored_hash.split("$", 2)
        if scheme != "pbkdf2_sha256":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(dk_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


class AuthManager:
    _excel_lock = threading.Lock()

    def __init__(self, db_path: str = None):
        self.db_path = db_path or getattr(config, "AUTH_DB_PATH", os.path.join(config.PERSIST_DIR, "auth.db"))
        self._init_db()

    def _hash_password(self, password: str) -> str:
        if ph:
            return ph.hash(password)
        return _pbkdf2_hash(password)

    def _verify_password(self, stored_pw: str, password: str) -> Tuple[bool, bool]:
        """Verify password against Argon2 or PBKDF2 hash. Returns (is_valid, needs_rehash)."""
        if not stored_pw:
            return False, False
        if stored_pw.startswith(("$argon2id$", "$argon2i$")):
            if not ph:
                raise RuntimeError("Authentication system error: 'argon2-cffi' package is missing in environment.")
            try:
                is_valid = ph.verify(stored_pw, password)
                needs_rehash = ph.check_needs_rehash(stored_pw)
                return is_valid, needs_rehash
            except (VerifyMismatchError, VerificationError, InvalidHash, Argon2Error, Exception):
                return False, False
        if stored_pw.startswith("pbkdf2_sha256$"):
            is_valid = _pbkdf2_verify(stored_pw, password)
            return is_valid, bool(ph and is_valid)
        return False, False

    @staticmethod
    def _sanitize_user_dict(user_dict: Dict[str, Any]) -> Dict[str, Any]:
        user_dict.pop("password_hash", None)
        user_dict.pop("password_plain", None)
        return user_dict

    def _init_db(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                name TEXT NOT NULL,
                email TEXT NOT NULL,
                department TEXT,
                reason TEXT,
                role TEXT DEFAULT 'USER',
                status TEXT DEFAULT 'PENDING',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP,
                password_plain TEXT
            )
        ''')

        # Migrations: Add new columns if they don't exist
        try:
            cursor.execute("ALTER TABLE users ADD COLUMN last_login TIMESTAMP")
        except sqlite3.OperationalError:
            pass

        try:
            cursor.execute("ALTER TABLE users ADD COLUMN password_plain TEXT")
        except sqlite3.OperationalError:
            pass

        # Scrub any legacy plaintext passwords stored in SQLite
        cursor.execute("UPDATE users SET password_plain = NULL WHERE password_plain IS NOT NULL")

        # Bootstrap admin account strictly from environment / .env variables
        admin_username = (os.getenv("ADMIN_USERNAME") or getattr(config, "ADMIN_USERNAME", "")).strip().lower()
        admin_password = (os.getenv("ADMIN_PASSWORD") or getattr(config, "ADMIN_PASSWORD", "")).strip()
        admin_name = (os.getenv("ADMIN_NAME") or getattr(config, "ADMIN_NAME", "Administrator")).strip() or "Administrator"
        admin_email = (os.getenv("ADMIN_EMAIL") or getattr(config, "ADMIN_EMAIL", "")).strip()

        if admin_username and admin_password:
            cursor.execute("SELECT id, password_hash FROM users WHERE LOWER(username) = LOWER(?)", (admin_username,))
            admin_row = cursor.fetchone()
            if not admin_row:
                admin_hash = self._hash_password(admin_password)
                cursor.execute('''
                    INSERT INTO users (username, password_hash, name, email, role, status, password_plain)
                    VALUES (?, ?, ?, ?, 'ADMIN', 'APPROVED', NULL)
                ''', (admin_username, admin_hash, admin_name, admin_email))
            elif not str(admin_row[1]).startswith(("$argon2id$", "$argon2i$", "pbkdf2_sha256$")):
                new_hash = self._hash_password(admin_password)
                cursor.execute(
                    "UPDATE users SET password_hash = ?, password_plain = NULL WHERE id = ?",
                    (new_hash, admin_row[0]),
                )
        else:
            from ..utils.logger import logger
            logger.warning("ADMIN_USERNAME / ADMIN_PASSWORD not configured in .env; skipping admin bootstrap.")

        conn.commit()
        conn.close()
        self._sync_to_excel()

    def has_admin(self) -> bool:
        """Return True if at least one approved ADMIN account exists in the database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT 1 FROM users WHERE role = 'ADMIN' AND status = 'APPROVED' LIMIT 1")
        row = cursor.fetchone()
        conn.close()
        return row is not None

    def _sync_to_excel(self):
        """
        Synchronizes non-sensitive user directory metadata to an Excel file.
        Password hashes and plaintext secrets are never exported.
        """
        import shutil

        with AuthManager._excel_lock:
            excel_path = getattr(config, "USER_DIRECTORY_PATH", os.path.join(config.PROJECT_ROOT, "user_directory.xlsx"))
            base_dir = os.path.dirname(excel_path) or config.PROJECT_ROOT
            temp_path = os.path.join(base_dir, "user_directory_tmp.xlsx")
            bak_path = os.path.join(base_dir, "user_directory_bak.xlsx")

            try:
                import pandas as pd
                conn = sqlite3.connect(self.db_path)
                query = """
                    SELECT id, username, name, email, department, reason, role, status,
                           created_at, last_login
                    FROM users
                """
                df = pd.read_sql_query(query, conn)
                conn.close()

                df.columns = [c.replace('_', ' ').title() for c in df.columns]
                df.to_excel(temp_path, index=False, engine='openpyxl')

                if os.path.exists(excel_path):
                    shutil.copy2(excel_path, bak_path)

                os.replace(temp_path, excel_path)

            except Exception as e:
                from ..utils.logger import logger
                logger.error(f"Excel synchronization failed: {e}")
                if os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except Exception:
                        pass

    def authenticate(self, username, password) -> Optional[Dict[str, Any]]:
        if not username or not password:
            return None

        clean_username = str(username).strip().lower()
        clean_password = str(password).strip()

        max_attempts = int(os.getenv("AUTH_MAX_ATTEMPTS", getattr(config, "AUTH_MAX_ATTEMPTS", 5)))
        lockout_seconds = int(os.getenv("AUTH_LOCKOUT_SECONDS", getattr(config, "AUTH_LOCKOUT_SECONDS", 300)))

        if clean_username in _lockout_until:
            if _time.time() < _lockout_until[clean_username]:
                return {"error": "Account temporarily locked due to too many failed attempts."}
            del _lockout_until[clean_username]
            _failed_attempts.pop(clean_username, None)

        def _auth_failed(ret_val):
            _failed_attempts[clean_username] = _failed_attempts.get(clean_username, 0) + 1
            if _failed_attempts[clean_username] >= max_attempts:
                _lockout_until[clean_username] = _time.time() + lockout_seconds
            return ret_val

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE LOWER(username) = LOWER(?)", (clean_username,))
        user = cursor.fetchone()

        if user:
            if user['status'] != 'APPROVED':
                conn.close()
                return _auth_failed({"error": f"Account status: {user['status']}. Please contact administrator."})

            stored_pw = user['password_hash']
            try:
                is_valid, needs_rehash = self._verify_password(stored_pw, clean_password)
            except RuntimeError as err:
                conn.close()
                return _auth_failed({"error": str(err)})

            if is_valid:
                if needs_rehash:
                    try:
                        new_hash = self._hash_password(clean_password)
                        cursor.execute("UPDATE users SET password_hash = ? WHERE id = ?", (new_hash, user['id']))
                    except Exception:
                        pass

                try:
                    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    cursor.execute(
                        "UPDATE users SET last_login = ?, password_plain = NULL WHERE id = ?",
                        (now, user['id']),
                    )
                    conn.commit()

                    try:
                        from ..utils.notifications import NotificationManager
                        nm = NotificationManager(config.LOG_DB_PATH)
                        nm.add_notification(
                            "LOGIN",
                            "User Authenticated",
                            f"User {user['username']} ({user['name']}) has successfully accessed the engine.",
                            {"username": user['username'], "role": user['role']},
                        )
                    except Exception:
                        pass

                    self._sync_to_excel()
                except Exception:
                    pass

                _failed_attempts.pop(clean_username, None)
                _lockout_until.pop(clean_username, None)

                user_dict = self._sanitize_user_dict(dict(user))
                conn.close()
                return user_dict

        conn.close()
        return _auth_failed(None)

    def register_user(self, username, password, name, email, department, reason) -> Tuple[bool, str]:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        try:
            clean_username = str(username).strip().lower()
            clean_password = str(password).strip()
            password_hash = self._hash_password(clean_password)
            now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            cursor.execute('''
                INSERT INTO users (username, password_hash, name, email, department, reason, created_at, password_plain)
                VALUES (?, ?, ?, ?, ?, ?, ?, NULL)
            ''', (clean_username, password_hash, name, email, department, reason, now))
            conn.commit()
            self._sync_to_excel()
            return True, "Registration request submitted successfully."
        except sqlite3.IntegrityError:
            return False, "Username already exists."
        finally:
            conn.close()

    def reset_password(self, username: str, new_password: str) -> bool:
        clean_username = str(username).strip().lower()
        clean_password = str(new_password).strip()
        new_hash = self._hash_password(clean_password)
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE users SET password_hash = ?, password_plain = NULL WHERE LOWER(username) = LOWER(?)",
            (new_hash, clean_username),
        )
        conn.commit()
        success = cursor.rowcount > 0
        conn.close()

        if success:
            self._sync_to_excel()

        return success

    def get_all_users(self) -> List[Dict[str, Any]]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT id, username, name, email, department, reason, role, status, created_at, last_login FROM users")
        users = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return users

    def get_pending_users(self) -> List[Dict[str, Any]]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT id, username, name, email, department, reason, role, status, created_at, last_login FROM users WHERE status = 'PENDING'")
        users = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return users

    def update_user_status(self, user_id, status) -> bool:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("UPDATE users SET status = ? WHERE id = ?", (status, user_id))
        conn.commit()
        success = cursor.rowcount > 0
        conn.close()
        if success:
            self._sync_to_excel()
        return success
