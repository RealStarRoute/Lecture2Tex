"""本机与 WSL 流水线共用的自动网关连接。只向明确配置的 HTTPS 入口发凭证。"""
import hashlib
import json
import os
from pathlib import Path
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

_LOCK = threading.Lock()
_CACHE = {}


def gateway_for(url):
    base = os.environ.get('L2T_GATEWAY_URL', '').rstrip('/')
    if not base:
        base = 'https://10.129.246.27'
    return base if base.startswith('https://') and url.startswith(base + '/api/') else ''


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _opener(base):
    context = ssl.create_default_context()
    if base == 'https://10.129.246.27':
        context = ssl.create_default_context(cafile=str(Path(__file__).parent/'client/app/l2t-edge.pem'))
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect(),
                                      urllib.request.HTTPSHandler(context=context))


def credentials(base, force=False):
    with _LOCK:
        directory = Path((os.environ.get('LOCALAPPDATA') if os.name == 'nt' else '') or Path.home()/'.cache')/'lecture2tex-access'
        if os.environ.get("JIXUE_CONFIG_DIR"):
            directory = Path(os.environ["JIXUE_CONFIG_DIR"]) / "gateway"
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = directory/(hashlib.sha256(base.encode()).hexdigest()[:20]+'.json')
        saved = _CACHE.get(base, {})
        if not force and saved.get("legacy_until", 0) > time.time():
            return ""
        if not saved:
            try:
                saved = json.loads(path.read_text())
            except (OSError, ValueError):
                saved = {}
        if not force and saved.get('expires', 0) > time.time()+120:
            return saved['access']
        opener = _opener(base)
        def send(route, body=None):
            req = urllib.request.Request(base+'/api/access/'+route,
                   data=json.dumps(body).encode() if body is not None else None,
                   headers={'Content-Type': 'application/json'})
            with opener.open(req, timeout=30) as response:
                return json.load(response)
        result = None
        if saved.get('refresh'):
            try:
                result = send('renew', {'refresh': saved['refresh']})
            except urllib.error.HTTPError as exc:
                if exc.code not in (401, 404):
                    raise
        if result is None:
            try:
                challenge = send('challenge')
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
                # 滚动更新时兼容尚未升级的旧网关，新网关仍会验证所有写请求。
                _CACHE[base] = {"legacy_until": time.time()+60}
                return ""
            bits = int(challenge['bits'])
            if not 1 <= bits <= 22:
                raise ValueError('网关连接验证参数无效')
            prefix = challenge['challenge']+':'
            proof = 0
            while int.from_bytes(hashlib.sha256((prefix+str(proof)).encode()).digest(), 'big') >> (256-bits):
                proof += 1
            result = send('enroll', {'challenge': challenge['challenge'], 'proof': str(proof)})
        temporary = path.with_suffix('.'+str(os.getpid())+'.tmp')
        temporary.write_text(json.dumps(result))
        try:
            temporary.chmod(0o600)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        _CACHE[base] = result
        return result['access']


def open_request(req, timeout=120):
    url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
    base = gateway_for(url)
    if not base:
        return urllib.request.urlopen(req, timeout=timeout)
    if not isinstance(req, urllib.request.Request):
        req = urllib.request.Request(req)
    write = req.get_method() in ('POST', 'PUT', 'DELETE', 'PATCH')
    opener = _opener(base)
    for attempt in range(2):
        if write:
            credential = credentials(base, force=bool(attempt))
            if credential:
                req.add_unredirected_header('X-L2T-Session', credential)
        try:
            return opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code != 401 or not write or attempt:
                raise
            exc.close()
