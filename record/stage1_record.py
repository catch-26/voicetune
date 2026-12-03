import glob, hmac, http.cookies, http.server, json, os, secrets, shutil, ssl, subprocess, sys, socket, threading, time
from urllib.parse import urlparse, parse_qs
PORT = int(os.environ["PORT"]); N = int(os.environ["N_PROMPTS"])
TTS = "tts" in os.environ.get("RUN", "")
os.makedirs("data/raw", exist_ok=True)
prompts = [l.split("\t", 1) for l in open("data/prompts.txt", encoding="utf8").read().splitlines()]
man = {}
if os.path.exists("data/manifest.jsonl"):
    for l in open("data/manifest.jsonl", encoding="utf8"):
        r = json.loads(l); man[r["id"]] = r
if not os.path.exists("cert.pem") and shutil.which("openssl"):
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "key.pem", "-out", "cert.pem", "-days", "3650", "-subj", "/CN=rec"], check=True, stderr=subprocess.DEVNULL)
elif not os.path.exists("cert.pem"):
    import datetime
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "rec")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key()).serial_number(x509.random_serial_number()).not_valid_before(now).not_valid_after(now + datetime.timedelta(days=3650)).sign(key, hashes.SHA256())
    open("key.pem", "wb").write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL, serialization.NoEncryption()))
    open("cert.pem", "wb").write(cert.public_bytes(serialization.Encoding.PEM))
if os.path.exists("key.pem"): os.chmod("key.pem", 0o600)

PAGE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "recorder.html"), encoding="utf8").read()

MIC = "{echoCancellation:false,noiseSuppression:false,autoGainControl:false}" if TTS else "true"
REC = "{audioBitsPerSecond:128000}" if TTS else "{}"

def write_manifest():
    with open("data/manifest.jsonl", "w", encoding="utf8") as f:
        for r in sorted(man.values(), key=lambda r: r["id"]): f.write(json.dumps(r, ensure_ascii=False) + "\n")

TOTAL = min(N, len(prompts))
MAX_UPLOAD = 64 << 20
LEASE_S = float(os.environ.get("RECORDER_LEASE_S", 45)); BEAT_S = LEASE_S / 3
lock = threading.Lock(); lease = {}; owner = {}
def recorded(): return sum(i < TOTAL for i in man)
KEY = os.environ.get("RECORDER_KEY") or "".join(secrets.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(8))

class H(http.server.BaseHTTPRequestHandler):
    def fail(self, code):
        self.send_response(code); self.send_header("Content-Length", "0"); self.end_headers()
    def rid(self):
        try: i = int(parse_qs(urlparse(self.path).query)["id"][0])
        except (KeyError, ValueError): return None
        return i if 0 <= i < TOTAL else None
    def arg(self, k):
        return parse_qs(urlparse(self.path).query).get(k, [""])[0].strip()[:60]
    def authorized(self):
        k = parse_qs(urlparse(self.path).query).get("k", [""])[0]
        c = http.cookies.SimpleCookie(self.headers.get("Cookie", "")).get("k")
        return any(hmac.compare_digest(v.encode(), KEY.encode()) for v in (k, c.value if c else "") if v)
    def send(self, body, ctype="application/json", code=200, cookie=False):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", len(b))
        if cookie: self.send_header("Set-Cookie", f"k={KEY}; Path=/; Secure; HttpOnly; SameSite=Strict")
        self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        p = urlparse(self.path).path
        if not self.authorized():
            return self.send("access code missing or wrong: open the full URL printed in the terminal", "text/plain; charset=utf-8", 403)
        if p == "/": return self.send(PAGE.replace("__MIC__", MIC).replace("__REC__", REC).replace("__BEAT__", str(int(BEAT_S * 1000))), "text/html; charset=utf-8", cookie=True)
        if p == "/next":
            c = self.arg("c"); now = time.monotonic()
            with lock:
                for i, (o, t) in list(lease.items()):
                    if t < now or i in man: del lease[i]
                mine = sorted(i for i, (o, _) in lease.items() if o == c)
                todo = mine or [i for i in range(TOTAL) if i not in man and i not in lease][:1]
                if todo:
                    i = todo[0]; lease[i] = (c, now + LEASE_S)
                    r = {"id": i, "lang": prompts[i][0], "text": prompts[i][1], "n": recorded(), "total": TOTAL}
                else:
                    r = {"wait": len(lease), "n": recorded(), "total": TOTAL} if lease else {"done": True}
            return self.send(json.dumps(r))
        if p == "/wav":
            i = self.rid()
            if i is None or not os.path.exists(f"data/wav/{i:05d}.wav"): return self.fail(404)
            return self.send(open(f"data/wav/{i:05d}.wav", "rb").read(), "audio/wav")
        self.fail(404)
    def do_POST(self):
        if not self.authorized(): return self.fail(403)
        u = urlparse(self.path); i = self.rid()
        if i is None or u.path not in ("/save", "/retake", "/beat"): return self.fail(400)
        c = self.arg("c")
        if u.path == "/beat":
            with lock:
                o, t = lease.get(i, (None, 0)); now = time.monotonic()
                if o != c or t < now: return self.fail(409)
                lease[i] = (c, now + LEASE_S)
            return self.send("{}")
        if u.path == "/retake":
            with lock:
                o, t = lease.get(i, (c, 0))
                if owner.get(i, c) != c or (o != c and t >= time.monotonic()): return self.fail(409)
                man.pop(i, None); lease[i] = (c, time.monotonic() + LEASE_S); write_manifest()
            return self.send("{}")
        size = int(self.headers.get("Content-Length") or -1)
        if not 0 < size <= MAX_UPLOAD: return self.fail(413 if size > 0 else 411)
        raw = self.rfile.read(size)
        with lock:
            if lease.get(i, (c,))[0] != c or (i in man and i not in lease): return self.fail(409)
            lease[i] = (c, time.monotonic() + LEASE_S)
        ct = self.headers.get("Content-Type", "")
        ext = "m4a" if "mp4" in ct else "ogg" if "ogg" in ct else "webm"
        src, wav, t = f"data/raw/{i:05d}.{ext}", f"data/wav/{i:05d}.wav", f".{threading.get_ident()}.tmp"
        open(src + t, "wb").write(raw)
        try: subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src + t, "-ac", "1", "-ar", "16000", "-f", "wav", wav + t], check=True)
        except subprocess.CalledProcessError:
            for f in (src + t, wav + t):
                if os.path.exists(f): os.remove(f)
            return self.fail(422)
        with lock:
            if lease.get(i, (None,))[0] != c:
                os.remove(src + t); os.remove(wav + t); return self.fail(409)
            for f in glob.glob(f"data/raw/{i:05d}.*"):
                if not f.endswith(".tmp"): os.remove(f)
            os.replace(src + t, src); os.replace(wav + t, wav)
            man[i] = {"id": i, "lang": prompts[i][0], "text": prompts[i][1], "wav": wav, "raw": src, "device": self.arg("d"), "mic": self.arg("m")}
            owner[i] = c; lease.pop(i, None); write_manifest(); n = recorded()
        self.send(json.dumps({"done": n >= TOTAL}))
        if n >= TOTAL:
            print("target reached, exiting recorder"); sys.stdout.flush(); os._exit(0)
    def log_message(self, *a): pass

srv = http.server.ThreadingHTTPServer(("0.0.0.0", PORT), H)
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain("cert.pem", "key.pem")
srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
s_ = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s_.connect(("8.8.8.8", 80)); ip = s_.getsockname()[0]
print(f"open https://{ip}:{PORT}/?k={KEY} on the phone (accept the self-signed cert warning)")
srv.serve_forever()
