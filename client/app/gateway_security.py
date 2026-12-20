"""自动设备凭证、持久化配额与并发控制。设备凭证不等同学生身份。"""
import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager, nullcontext

from . import config

_LOCK = threading.Lock()
_ACTIVE = {}


_INIT_LOCK = threading.Lock()
_WRITE_LOCK = threading.Lock()
_ready_db = None


def _initialize(db, path):
    global _ready_db
    # 只在首次打开或文件替换后初始化。只读验签不再争用写锁。
    with _INIT_LOCK:
        info = path.stat()
        identity = (path, info.st_dev, info.st_ino)
        if identity == _ready_db:
            return
        if os.name == "posix":
            path.chmod(0o600)
        db.execute("PRAGMA journal_mode=WAL").fetchone()
        db.execute('CREATE TABLE IF NOT EXISTS secret (id INTEGER PRIMARY KEY, value BLOB)')
        db.execute('INSERT OR IGNORE INTO secret VALUES (1, ?)', (secrets.token_bytes(32),))
        db.execute('CREATE TABLE IF NOT EXISTS usage (subject TEXT, kind TEXT, bucket INTEGER, amount INTEGER, PRIMARY KEY(subject,kind,bucket))')
        db.execute('CREATE INDEX IF NOT EXISTS usage_by_kind_bucket ON usage(kind,bucket)')
        db.execute('CREATE TABLE IF NOT EXISTS spent (nonce TEXT PRIMARY KEY, expires INTEGER)')
        db.execute('CREATE TABLE IF NOT EXISTS revoked (subject TEXT PRIMARY KEY)')
        db.commit()
        _ready_db = identity


@contextmanager
def database(*, readonly=False):
    directory = config.db_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'gateway_security.sqlite3'
    db = sqlite3.connect(path, timeout=15)
    try:
        _initialize(db, path)
        if readonly:
            db.execute("PRAGMA query_only=ON")
        # 仅串行化短写事务。模型请求和网络传输始终在事务外执行。
        with nullcontext() if readonly else _WRITE_LOCK:
            with db:
                yield db
    finally:
        db.close()


def _sign(doc):
    with database(readonly=True) as db:
        key = db.execute('SELECT value FROM secret WHERE id=1').fetchone()[0]
    raw = base64.urlsafe_b64encode(json.dumps(doc, separators=(',', ':')).encode()).decode().rstrip('=')
    return raw + '.' + hmac.new(key, raw.encode(), hashlib.sha256).hexdigest()


def verify(token, kind):
    if not isinstance(token, str) or len(token) > 1200:
        raise ValueError('凭证无效')
    try:
        raw, signature = token.split('.')
        doc = json.loads(base64.urlsafe_b64decode(raw + '=' * (-len(raw) % 4)))
        if not isinstance(doc, dict) or not hmac.compare_digest(_sign(doc), token):
            raise ValueError
        if doc['kind'] != kind or doc['exp'] < time.time():
            raise ValueError
        with database(readonly=True) as db:
            if db.execute('SELECT 1 FROM revoked WHERE subject=?', (doc.get('sid', ''),)).fetchone():
                raise ValueError
        return doc
    except (ValueError, KeyError, TypeError, UnicodeError):
        raise ValueError('凭证失效，请重试') from None


def device_limit(subject, kind, default):
    """测试设备可由服务器管理员限时扩容。客户端参数不能设置额度，团队总限额另行结算。"""
    if not subject or kind not in ("model-daily", "model-fair-daily", "model-tokens"):
        return default
    policy_path = os.environ.get("L2T_MODEL_TEST_POLICY")
    if not policy_path:
        return default
    try:
        with open(policy_path, encoding="utf8") as stream:
            policy = json.load(stream)
        if not isinstance(policy, dict):
            return default
        now = int(time.time())
        start, end = int(policy["start"]), int(policy["end"])
        if not (start <= now < end <= start + 86400):
            return default
        if not hmac.compare_digest(hashlib.sha256(subject.encode()).hexdigest(), policy["device_hash"]):
            return default
        maximum = 16384 * 10000 if kind == "model-tokens" else 10000
        return max(default, min(maximum, int(policy[kind])))
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return default


def consume(subject, kind, amount=1, limit=120, period=60):
    limit = device_limit(subject, kind, limit)
    bucket = int(time.time()) // period
    with database() as db:
        changed = db.execute('INSERT INTO usage VALUES (?,?,?,?) ON CONFLICT(subject,kind,bucket) DO UPDATE SET amount=amount+excluded.amount WHERE amount+excluded.amount<=?',
                             (subject, kind, bucket, amount, limit))
        # 初次 INSERT 也必须检查，避免一次大请求越过上限。
        if amount > limit:
            db.rollback()
            return False
        db.execute('DELETE FROM usage WHERE bucket<? AND kind=?', (bucket-3, kind))
        return changed.rowcount == 1


def session(handler):
    doc = verify(handler.headers.get('X-L2T-Session', ''), 'access')
    return doc['sid']


def access(handler, method, path):
    if path == '/api/access/challenge' and method == 'GET':
        if not consume('all', 'challenge', limit=180):
            return handler._json({'error': '连接较多，请稍后重试'}, 429)
        challenge = _sign(dict(kind='challenge', exp=int(time.time())+180, nonce=secrets.token_hex(16), bits=18))
        return handler._json({'challenge': challenge, 'bits': 18})
    if method != 'POST' or path not in ('/api/access/enroll', '/api/access/renew'):
        return handler._json({'error': '未知连接接口'}, 404)
    length = handler.headers.get('Content-Length', '')
    if not length.isascii() or not length.isdigit() or not 0 < int(length) <= 4096:
        return handler._json({'error': '连接请求大小无效'}, 413)
    try:
        body = handler._body()
        if path.endswith('/renew'):
            sid = verify(body['refresh'], 'refresh')['sid']
            if not consume(sid, "renew", limit=10):
                return handler._json({"error": "连接刷新较多，请稍后重试"}, 429)
        else:
            doc = verify(body['challenge'], 'challenge')
            proof = body['proof']
            if not isinstance(proof, str) or not proof.isascii() or not proof.isdigit() or len(proof) > 12:
                raise ValueError
            digest = hashlib.sha256((body['challenge'] + ':' + proof).encode()).digest()
            if int.from_bytes(digest, 'big') >> (256-doc['bits']):
                raise ValueError
            with database() as db:
                db.execute('DELETE FROM spent WHERE expires<?', (int(time.time()),))
                db.execute('INSERT INTO spent VALUES (?,?)', (doc['nonce'], doc['exp']))
            if not consume('all', 'enrollment', limit=120, period=3600):
                return handler._json({'error': '新连接较多，请稍后重试'}, 429)
            sid = secrets.token_hex(16)
        expires = int(time.time()) + 21600
        handler._json(dict(access=_sign(dict(kind='access', sid=sid, exp=expires)),
                           refresh=_sign(dict(kind='refresh', sid=sid, exp=int(time.time())+30*86400)), expires=expires))
    except (ValueError, TypeError, KeyError, sqlite3.IntegrityError):
        handler._json({'error': '连接验证失败，请重试'}, 401)


@contextmanager
def admission(handler, kind):
    """只接受设备凭证，配额在 SQLite 中持久化，不信任 X-Forwarded-For。"""
    handler.close_connection = True
    try:
        sid = session(handler)
    except ValueError:
        handler._json({'error': '请更新客户端并重试连接'}, 401)
        yield False
        return
    limits = {'model': (240, 6000, 12, 48), 'image': (30, 400, 3, 12),
              'upload': (60, 300, 2, 4), 'finish': (30, 300, 1, 2), 'study': (30, 300, 2, 8),
              'dsh': (12, 60, 2, 8), 'dsh_poll': (60, 6000, 4, 32),
              'asr': (120, 6000, 6, 32)}
    minute, daily, device_parallel, total_parallel = limits[kind]
    if not consume(sid, kind+'-minute', limit=minute) or not consume(sid, kind+'-daily', limit=daily, period=86400):
        handler._json({'error': '请求较多，请稍后重试'}, 429)
        yield False
        return
    key = (sid, kind)
    with _LOCK:
        allowed = _ACTIVE.get(key, 0) < device_parallel and _ACTIVE.get(kind, 0) < total_parallel
        if allowed:
            _ACTIVE[key] = _ACTIVE.get(key, 0)+1
            _ACTIVE[kind] = _ACTIVE.get(kind, 0)+1
    if not allowed:
        handler._json({'error': '服务繁忙，请稍后重试'}, 429)
        yield False
        return
    handler.gateway_subject = sid
    try:
        yield True
    finally:
        with _LOCK:
            _ACTIVE[key] -= 1
            _ACTIVE[kind] -= 1
            if not _ACTIVE[key]:
                del _ACTIVE[key]
            if not _ACTIVE[kind]:
                del _ACTIVE[kind]
