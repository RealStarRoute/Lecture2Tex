"""Local accounts with scrypt passwords and revocable sessions."""
import hashlib
import hmac
import re
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from http.cookies import SimpleCookie

from . import config as _cfgmod

DB = _cfgmod.db_dir() / "auth.sqlite3"
TTL = 604800

def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB, timeout=15)
    DB.chmod(0o600)
    conn.execute("CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, salt TEXT, password TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, name TEXT, expires REAL)")
    return conn

def hashed(password, salt):
    return hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1).hex()

def register(name, password):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_]{3,32}", name):
        raise ValueError("用户名需为 3–32 位字母、数字或下划线")
    if not isinstance(password, str) or not 8 <= len(password) <= 128:
        raise ValueError("密码长度需为 8–128 位")
    salt = secrets.token_hex(16)
    value = hashed(password, salt)
    with closing(connect()) as conn, conn:
        try:
            conn.execute("INSERT INTO users VALUES (?, ?, ?)", (name, salt, value))
        except sqlite3.IntegrityError:
            raise ValueError("用户名已存在") from None

def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()

def login(name, password):
    if not isinstance(name, str) or not isinstance(password, str) or len(password) > 128:
        return None
    with closing(connect()) as conn, conn:
        row = conn.execute("SELECT salt, password FROM users WHERE name = ?", (name,)).fetchone()
        salt, expected = row or ("00" * 16, "00" * 64)
        valid = hmac.compare_digest(hashed(password, salt), expected)
        if not row or not valid:
            return None
        token = secrets.token_urlsafe(32)
        conn.execute("DELETE FROM sessions WHERE expires <= ?", (time.time(),))
        conn.execute("INSERT INTO sessions VALUES (?, ?, ?)", (digest(token), name, time.time() + TTL))
    return token

def token_from(header):
    cookie = SimpleCookie()
    try:
        cookie.load(header or "")
        return cookie["vidsum_session"].value if "vidsum_session" in cookie else ""
    except Exception:
        return ""

def user(token):
    if not token:
        return None
    with closing(connect()) as conn, conn:
        row = conn.execute("SELECT name FROM sessions WHERE token = ? AND expires > ?", (digest(token), time.time())).fetchone()
    return row[0] if row else None

def logout(token):
    with closing(connect()) as conn, conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (digest(token),))

def cookie(token):
    secure = "; Secure" if _cfgmod.hosted_service() else ""
    return f"vidsum_session={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age={TTL if token else 0}{secure}"
