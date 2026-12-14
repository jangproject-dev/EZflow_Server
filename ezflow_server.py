#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EZ Flow Server Pribadi v1.1
Server kecil untuk fitur berat EZ Flow. Jalan di Termux (Android), VPS, atau PC.

  - /api/media       unduh video/audio dari link (YouTube, TikTok, dll) lewat yt-dlp
  - /api/transcribe  suara jadi teks berwaktu (Whisper), untuk Kliper AI dan subtitle
  - /api/clip        potong klip, ubah rasio, subtitle dibakar ke video (ffmpeg)
  - /api/hd          perjelas video: skala naik, kurangi noise, pertajam (ffmpeg)
  - /api/job         klip/HD berjalan di latar belakang dengan persen kemajuan (v1.1)
  - /api/gemini/...  teruskan panggilan model Gemini (satu alamat untuk semua fitur AI; kunci opsional GEMINI_API_KEY)
  - POST /           kompatibel Cobalt: isi "Server unduhan lanjutan" di aplikasi dengan alamat server ini (v1.1)
  - /api/upload      kirim berkas video dari aplikasi ke server untuk diproses

Hanya memakai pustaka bawaan Python. Panduan lengkap: README_TERMUX.md
"""
import os, sys, json, time, hmac, base64, hashlib, shutil, subprocess, tempfile
import threading, re, uuid, glob, socket
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

VERSION = '1.1'
PORT = int(os.environ.get('PORT', '8787'))
HOST = os.environ.get('HOST', '0.0.0.0')
TOKEN = os.environ.get('EZ_TOKEN', '')                 # kosong = tanpa kata sandi
WORK = os.environ.get('EZ_WORK') or os.path.join(tempfile.gettempdir(), 'ezflow_srv')
YTDLP = os.environ.get('YTDLP', 'yt-dlp')
FFMPEG = os.environ.get('FFMPEG', 'ffmpeg')
FFPROBE = os.environ.get('FFPROBE', 'ffprobe')
WBIN = os.environ.get('WHISPER_BIN', '')               # whisper.cpp (whisper-cli)
WMODEL = os.environ.get('WHISPER_MODEL', '')           # berkas model ggml-*.bin
FW_MODEL = os.environ.get('FW_MODEL', 'base')          # model faster-whisper bila terpasang
THREADS = os.environ.get('EZ_THREADS', str(min(4, os.cpu_count() or 2)))
MAX_UP = int(os.environ.get('EZ_MAX_UPLOAD_MB', '500')) * 1048576
TTL = int(os.environ.get('EZ_TTL_MIN', '120')) * 60    # berkas sementara dihapus setelah ini
PRESET = os.environ.get('EZ_PRESET', 'veryfast')
FONT = os.environ.get('EZ_FONT', 'Roboto')
FONTDIR = os.environ.get('EZ_FONT_DIR', '/system/fonts' if os.path.isdir('/system/fonts') else '')
COOKIES = os.environ.get('YTDLP_COOKIES', '')


class Pool:
    """Slot terpisah per jenis kerja: unduhan, AI suara, render, dan Gemini berjalan berdampingan tanpa saling menunggu."""
    def __init__(self, label, n):
        self.label, self.n, self.use, self.wait = label, max(1, n), 0, 0
        self.sem = threading.Semaphore(self.n)

    def __call__(self, job=None):
        return _Slot(self, job)


class _Slot:
    def __init__(self, pool, job):
        self.p, self.j = pool, job

    def __enter__(self):
        p = self.p
        if self.j is not None and p.use >= p.n:
            self.j['msg'] = 'Antre: %s sedang penuh' % p.label
        p.wait += 1
        p.sem.acquire()
        p.wait -= 1
        p.use += 1
        return self

    def __exit__(self, *a):
        self.p.use -= 1
        self.p.sem.release()


POOL = {'dl': Pool('unduhan', int(os.environ.get('EZ_DL_JOBS', '2'))),
        'ai': Pool('AI suara (Whisper)', int(os.environ.get('EZ_AI_JOBS', '1'))),
        'render': Pool('render video', int(os.environ.get('EZ_RENDER_JOBS', os.environ.get('EZ_JOBS', '1')))),
        'llm': Pool('AI Gemini', int(os.environ.get('EZ_LLM_JOBS', '4')))}
FF_THREADS = os.environ.get('EZ_FF_THREADS', str(max(2, (os.cpu_count() or 2) // 2)))   # sisakan CPU untuk Whisper
GEMINI_BASE = os.environ.get('EZ_GEMINI_BASE', 'https://generativelanguage.googleapis.com/')
GEMINI_KEY = os.environ.get('GEMINI_API_KEY', '')       # opsional: kunci disimpan di server
LOCKS, LOCKS_G = {}, threading.Lock()
JOBS = {}                                              # tugas klip/HD yang berjalan di latar belakang
DIRECT = re.compile(r'\.(mp4|webm|m4v|mov|mkv|mp3|m4a|aac|wav|ogg|opus|flac)(\?|#|$)', re.I)
MIME = {'.mp4': 'video/mp4', '.webm': 'video/webm', '.mkv': 'video/x-matroska', '.mov': 'video/quicktime',
        '.mp3': 'audio/mpeg', '.m4a': 'audio/mp4', '.wav': 'audio/wav', '.ogg': 'audio/ogg', '.json': 'application/json'}

for _d in ('media', 'up', 'out', 'tmp'):
    os.makedirs(os.path.join(WORK, _d), exist_ok=True)


# ---------------------------------------------------------------- utilitas
def have(x):
    return bool(x) and (shutil.which(x) is not None or os.path.isfile(x))


def run(cmd, timeout=1800):
    p = subprocess.run(cmd, capture_output=True, timeout=timeout)
    return p.returncode, p.stdout.decode('utf-8', 'replace'), p.stderr.decode('utf-8', 'replace')[-1500:]


def tmp(ext=''):
    return os.path.join(WORK, 'tmp', uuid.uuid4().hex[:12] + ext)


def duration_of(path):
    try:
        rc, out, _ = run([FFPROBE, '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path], 60)
        return round(float(out.strip().split('\n')[0]), 2) if rc == 0 else 0
    except Exception:
        return 0


def whisper_kind():
    global WBIN, WMODEL
    if not WBIN:
        for n in ('whisper-cli', 'whisper-cpp', 'main'):
            if shutil.which(n) and n != 'main':
                WBIN = n
                break
    if not WMODEL:
        for p in (os.path.expanduser('~/whisper.cpp/models/ggml-base.bin'),
                  os.path.expanduser('~/whisper.cpp/models/ggml-small.bin')):
            if os.path.isfile(p):
                WMODEL = p
                break
    if have(WBIN) and WMODEL and os.path.isfile(WMODEL):
        return 'cpp'
    try:
        import faster_whisper  # noqa: F401
        return 'fw'
    except Exception:
        return ''


def features():
    return {'ytdlp': have(YTDLP), 'ffmpeg': have(FFMPEG), 'whisper': whisper_kind() or False}


def need_ffmpeg():
    if not have(FFMPEG):
        raise RuntimeError('ffmpeg belum terpasang. Jalankan: pkg install ffmpeg')


# ---------------------------------------------------------------- unduh media
def check_url(u):
    if not isinstance(u, str) or not re.match(r'^https?://[^\s]+$', u.strip(), re.I):
        raise ValueError('Link tidak valid (harus diawali http:// atau https://).')
    return u.strip()


def lock_for(key):
    with LOCKS_G:
        return LOCKS.setdefault(key, threading.Lock())


def media_path(url, kind='video', height=720, job=None):
    url = check_url(url)
    height = max(144, min(int(height or 720), 2160))
    key = hashlib.sha1(('%s|%s|%s' % (url, kind, height)).encode()).hexdigest()[:16]
    base = os.path.join(WORK, 'media', key)

    def found():
        for p in glob.glob(base + '.*'):
            if not p.endswith(('.part', '.ytdl', '.json')) and os.path.getsize(p) > 1000:
                return p
        return ''

    p = found()
    if p:
        return p
    with lock_for(key), POOL['dl'](job):
        p = found()
        if p:
            return p
        if have(YTDLP):
            cmd = [YTDLP, '--no-playlist', '--no-warnings', '--socket-timeout', '25', '--retries', '3',
                   '-o', base + '.%(ext)s']
            if COOKIES and os.path.isfile(COOKIES):
                cmd += ['--cookies', COOKIES]
            if kind == 'audio':
                cmd += ['-f', 'ba/b', '-x', '--audio-format', 'mp3', '--audio-quality', '5']
            else:
                f = 'bv*[height<=%d]+ba/b[height<=%d]/b' % (height, height)
                cmd += ['-f', f, '--merge-output-format', 'mp4']
            cmd += ['--', url]
            rc, _, err = run(cmd, 3600)
            p = found()
            if not p:
                raise RuntimeError('yt-dlp gagal mengambil media: ' + (err.strip().split('\n')[-1] if err else 'tanpa pesan'))
            return p
        if DIRECT.search(url):                       # cadangan bila yt-dlp belum terpasang
            ext = (DIRECT.search(url).group(1) or 'mp4').lower()
            dst = '%s.%s' % (base, ext)
            req = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urlopen(req, timeout=60) as r, open(dst + '.part', 'wb') as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(dst + '.part', dst)
            return dst
        raise RuntimeError('yt-dlp belum terpasang. Jalankan: pip install -U yt-dlp')


def media_info(url):
    url = check_url(url)
    if not have(YTDLP):
        n = urlparse(url).path.split('/')[-1] or 'Video'
        return {'title': n, 'duration': 0, 'thumb': '', 'uploader': '', 'site': urlparse(url).netloc}
    rc, out, err = run([YTDLP, '-J', '--no-playlist', '--no-warnings', '--socket-timeout', '25', '--', url], 120)
    if rc != 0:
        raise RuntimeError('Tidak bisa membaca link: ' + (err.strip().split('\n')[-1] if err else ''))
    j = json.loads(out)
    return {'title': j.get('title') or 'Video', 'duration': j.get('duration') or 0,
            'thumb': j.get('thumbnail') or '', 'uploader': j.get('uploader') or j.get('channel') or '',
            'site': j.get('extractor_key') or ''}


def get_source(b, job=None):
    if b.get('id'):
        ps = glob.glob(os.path.join(WORK, 'up', re.sub(r'[^a-zA-Z0-9]', '', str(b['id'])) + '.*'))
        if not ps:
            raise RuntimeError('Berkas upload tidak ditemukan atau sudah kedaluwarsa. Kirim ulang.')
        return ps[0]
    if b.get('url'):
        return media_path(b['url'], 'video', b.get('src_h') or 1080, job)
    raise ValueError('Sertakan "id" (hasil upload) atau "url".')


# ---------------------------------------------------------------- suara jadi teks
_FW = {}


def to_wav(src, dst, ss=None, dur=None):
    need_ffmpeg()
    cmd = [FFMPEG, '-y', '-v', 'error']
    if ss:
        cmd += ['-ss', str(ss)]
    cmd += ['-i', src]
    if dur:
        cmd += ['-t', str(dur)]
    cmd += ['-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', dst]
    rc, _, err = run(cmd, 900)
    if rc != 0 or not os.path.isfile(dst):
        raise RuntimeError('Audio tidak bisa dibaca (video tanpa suara?): ' + err.strip()[-200:])


JUNK = re.compile(r'^\s*(\[[^\]]*\]|\([^)]*\)|♪.*|\*[^*]*\*)\s*$')


def stt(wav, lang='id', short=False):
    k = whisper_kind()
    segs = []
    if k == 'cpp':
        out = wav + '.out'
        cmd = [WBIN, '-m', WMODEL, '-f', wav, '-oj', '-of', out, '-np', '-t', THREADS, '-l', lang or 'auto']
        if short:
            cmd += ['-ml', '42', '-sow']
        rc, _, err = run(cmd, 7200)
        if rc != 0 or not os.path.isfile(out + '.json'):
            raise RuntimeError('Whisper gagal: ' + err.strip()[-300:])
        data = json.load(open(out + '.json', encoding='utf-8'))
        for it in data.get('transcription', []):
            o = it.get('offsets') or {}
            segs.append((o.get('from', 0) / 1000.0, o.get('to', 0) / 1000.0, (it.get('text') or '')))
    elif k == 'fw':
        from faster_whisper import WhisperModel
        if 'm' not in _FW:
            _FW['m'] = WhisperModel(FW_MODEL, device='cpu', compute_type='int8')
        it, _ = _FW['m'].transcribe(wav, language=None if lang in ('', 'auto') else lang, vad_filter=True)
        for s in it:
            segs.append((s.start, s.end, s.text))
    else:
        raise RuntimeError('Whisper belum terpasang. Lihat README_TERMUX.md bagian Whisper.')
    out = []
    for a, b, t in segs:
        t = re.sub(r'\s+', ' ', t).strip()
        if t and not JUNK.match(t) and b > a:
            out.append({'start': round(a, 2), 'end': round(b, 2), 'text': t})
    return out


# ---------------------------------------------------------------- subtitle (ASS) dan ffmpeg
def ass_time(t):
    t = max(0.0, t)
    return '%d:%02d:%05.2f' % (int(t // 3600), int(t % 3600 // 60), t % 60)


def wrap(text, n):
    lines, cur = [], ''
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > n:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + ' ' + w).strip()
    if cur:
        lines.append(cur)
    return '\\N'.join(lines[:3])


def make_ass(segs, W, H, upper=False):
    fs = max(28, int(min(W, H) * 0.07))
    mv = int(H * (0.14 if H > W else 0.08))
    ol = max(2, int(fs * 0.09))
    per = max(14, int(W / (fs * 0.55)))
    head = ('[Script Info]\nScriptType: v4.00+\nPlayResX: %d\nPlayResY: %d\nWrapStyle: 2\n\n'
            '[V4+ Styles]\nFormat: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,'
            'Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,'
            'MarginL,MarginR,MarginV,Encoding\n'
            'Style: Default,%s,%d,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,%d,1,2,%d,%d,%d,1\n\n'
            '[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n'
            % (W, H, FONT, fs, ol, int(W * 0.06), int(W * 0.06), mv))
    body = ''
    for s in segs:
        t = s['text'].upper() if upper else s['text']
        t = t.replace('{', '(').replace('}', ')')
        body += 'Dialogue: 0,%s,%s,Default,,0,0,0,,%s\n' % (ass_time(s['start']), ass_time(s['end']), wrap(t, per))
    return head + body


def dims(aspect, q):
    q = max(360, min(int(q or 1080), 2160))
    e = lambda v: int(round(v / 2.0)) * 2
    return {'9:16': (e(q), e(q * 16 / 9.0)), '4:5': (e(q), e(q * 5 / 4.0)), '1:1': (e(q), e(q)),
            '16:9': (e(q * 16 / 9.0), e(q))}.get(aspect or '9:16', (e(q), e(q * 16 / 9.0)))


def prog(job, pct, msg=None):
    if job is not None:
        job['pct'] = max(int(job.get('pct', 0)), min(int(pct), 99))
        if msg:
            job['msg'] = msg


def encode(cmd, job=None, dur=0, lo=14):
    with POOL['render'](job):
        return _encode(cmd, job, dur, lo)


def _encode(cmd, job=None, dur=0, lo=14):
    """Jalankan ffmpeg sambil melaporkan persen kemajuan ke tugas (job)."""
    need_ffmpeg()
    cmd = cmd[:-1] + ['-threads', FF_THREADS, '-progress', 'pipe:1', '-nostats'] + cmd[-1:]
    prog(job, lo, 'Merender klip')
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    err = []
    th = threading.Thread(target=lambda: err.append(p.stderr.read()), daemon=True)
    th.start()
    t0 = time.time()
    for ln in p.stdout:
        if ln.startswith(b'out_time_ms=') and dur:
            try:
                prog(job, lo + (99 - lo) * min(1.0, int(ln[12:]) / 1e6 / dur))
            except ValueError:
                pass
        if time.time() - t0 > 7200:
            p.kill()
    p.wait()
    th.join(5)
    if p.returncode != 0 or not os.path.isfile(cmd[-1]):
        raise RuntimeError('ffmpeg gagal: ' + (err[0].decode('utf-8', 'replace').strip()[-400:] if err else ''))


def do_clip(b, job=None):
    prog(job, 3, 'Mengambil video sumber')
    src = get_source(b, job)
    prog(job, 12, 'Video sumber siap')
    start = max(0.0, float(b.get('start') or 0))
    end = float(b.get('end') or 0)
    total = duration_of(src)
    if total and end > total:
        end = total
    dur = end - start
    if dur < 1 or dur > 900:
        raise ValueError('Durasi klip harus 1 sampai 900 detik.')
    aspect = b.get('aspect') or '9:16'
    q = int(b.get('quality') or 1080)
    fit = b.get('fit') or 'cover'
    crf = max(14, min(int(b.get('crf') or 20), 30))
    out = tmp('.mp4')
    segs, ass_p = [], ''
    if aspect == 'orig':
        W = H = 0
        vf = "scale='if(gt(iw,ih),-2,min(iw,%d))':'if(gt(iw,ih),min(ih,%d),-2)'" % (q, q)
        probe = [FFPROBE, '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', src]
        rc, o, _ = run(probe, 60)
        try:
            iw, ih = [int(x) for x in o.strip().split(',')[:2]]
        except Exception:
            iw, ih = 1080, 1920
        sc = min(1.0, q / float(min(iw, ih)))
        W, H = int(iw * sc) // 2 * 2, int(ih * sc) // 2 * 2
    else:
        W, H = dims(aspect, q)
        if fit == 'blur':
            vf = ('split=2[a][b];[a]scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d,boxblur=24:3,'
                  'eq=brightness=-0.08[bg];[b]scale=%d:%d:force_original_aspect_ratio=decrease:flags=lanczos[fg];'
                  '[bg][fg]overlay=(W-w)/2:(H-h)/2') % (W, H, W, H, W, H)
        else:
            vf = 'scale=%d:%d:force_original_aspect_ratio=increase:flags=lanczos,crop=%d:%d' % (W, H, W, H)
    if b.get('subs'):
        wav = tmp('.wav')
        try:
            with POOL['ai'](job):
                prog(job, 14, 'Mendengarkan suara (Whisper)')
                to_wav(src, wav, ss=start, dur=dur)
                segs = stt(wav, b.get('lang') or 'id', short=True)
            prog(job, 36, 'Subtitle siap')
        finally:
            for p in (wav, wav + '.out.json'):
                if os.path.exists(p):
                    os.remove(p)
        if segs:
            ass_p = tmp('.ass')
            open(ass_p, 'w', encoding='utf-8').write(make_ass(segs, W, H, bool(b.get('upper'))))
            vf += ',ass=%s%s' % (ass_p, (':fontsdir=' + FONTDIR) if FONTDIR else '')
    lp = ''
    if (b.get('logo') or {}).get('png'):                   # lapisan logo EZ transparan seukuran bingkai
        lp = tmp('.png')
        open(lp, 'wb').write(base64.b64decode(b['logo']['png'].split(',')[-1]))
    enc = ['-t', '%.3f' % dur, '-c:v', 'libx264', '-preset', PRESET, '-crf', str(crf), '-pix_fmt', 'yuv420p',
           '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart']
    pre = [FFMPEG, '-y', '-v', 'error', '-ss', '%.3f' % start, '-i', src]
    if lp:
        fc = ('[0:v]%s[v0];[1:v]scale=%d:%d,format=rgba[lg];[v0][lg]overlay=0:0:format=auto,format=yuv420p[v]'
              % (vf, W, H))
        cmd = pre + ['-i', lp, '-filter_complex', fc, '-map', '[v]', '-map', '0:a?'] + enc + [out]
    else:
        cmd = pre + ['-vf', vf, '-map', '0:v:0', '-map', '0:a?'] + enc + [out]
    try:
        encode(cmd, job, dur, 38 if segs else 14)
    finally:
        for p in (ass_p, lp):
            if p and os.path.exists(p):
                os.remove(p)
    return out, {'duration': round(dur, 2), 'w': W, 'h': H, 'subs': len(segs), 'logo': bool(lp)}


def do_hd(b, job=None):
    prog(job, 5, 'Mengambil video sumber')
    src = get_source(b, job)
    q = max(720, min(int(b.get('quality') or 1080), 2160))
    vf = ("scale='if(gt(iw,ih),-2,%d)':'if(gt(iw,ih),%d,-2)':flags=lanczos" % (q, q))
    if b.get('denoise', True):
        vf += ',hqdn3d=1.2:1.2:5:5'
    sh = float(b.get('sharpen') if b.get('sharpen') is not None else 0.9)
    if sh > 0:
        vf += ',unsharp=5:5:%.2f:5:5:0.0' % min(sh, 2.0)
    vf += ',eq=contrast=1.03:saturation=1.06'
    out = tmp('.mp4')
    encode([FFMPEG, '-y', '-v', 'error', '-i', src, '-vf', vf, '-c:v', 'libx264', '-preset', PRESET,
            '-crf', '18', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', out], job, duration_of(src), 12)
    return out, {'duration': duration_of(out), 'quality': q}


def do_transcribe(b, job=None):
    """Suara jadi teks berwaktu sebagai tugas latar belakang (untuk fitur AI di aplikasi)."""
    wav = tmp('.wav')
    try:
        if not (b.get('id') or b.get('url')):
            raise ValueError('Sertakan "id" (hasil upload) atau "url".')
        src = get_source(b, job)
        ss = float(b['start']) if b.get('start') not in (None, '') else None
        dur = float(b['end']) - ss if ss is not None and b.get('end') not in (None, '') else None
        with POOL['ai'](job):
            prog(job, 20, 'Mendengarkan suara (Whisper)')
            to_wav(src, wav, ss=ss, dur=dur)
            return stt(wav, b.get('lang') or 'id', bool(b.get('short')))
    finally:
        for p in (wav, wav + '.out.json'):
            if os.path.exists(p):
                os.remove(p)


def job_run(jid, kind, b):
    j = JOBS[jid]
    try:
        j.update(state='run', msg='Memproses')
        if kind == 'transcribe':
            segs = do_transcribe(b, j)
            j.update(state='done', pct=100, msg='Selesai', segments=segs, engine=whisper_kind())
            return
        out, info = do_clip(b, j) if kind == 'clip' else do_hd(b, j)
        keep = os.path.join(WORK, 'out', os.path.basename(out))
        shutil.move(out, keep)
        nm = re.sub(r'[^\w\- ]', '', b.get('name') or 'klip')[:40] or 'klip'
        j.update(state='done', pct=100, msg='Selesai', file=os.path.basename(keep), name=nm + '.mp4', info=info)
    except subprocess.TimeoutExpired:
        j.update(state='error', error='Proses terlalu lama dan dihentikan.')
    except Exception as e:
        j.update(state='error', error=str(e))


# ---------------------------------------------------------------- HTTP
class H(BaseHTTPRequestHandler):
    server_version = 'EZFlowServer/' + VERSION
    protocol_version = 'HTTP/1.1'
    timeout = 900

    def log_message(self, fmt, *a):
        sys.stderr.write('[%s] %s\n' % (time.strftime('%H:%M:%S'), fmt % a))

    def cors(self):
        for k, v in (('Access-Control-Allow-Origin', '*'),
                     ('Access-Control-Allow-Headers', 'Content-Type, X-EZ-Key, X-Filename, Range, x-goog-api-key'),
                     ('Access-Control-Allow-Methods', 'GET, POST, OPTIONS'),
                     ('Access-Control-Allow-Private-Network', 'true'),
                     ('Access-Control-Expose-Headers', 'Content-Length, Content-Range, Accept-Ranges, X-EZ-Info, X-EZ-Err, Retry-After'),
                     ('Access-Control-Max-Age', '600')):
            self.send_header(k, v)

    def jsend(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        if isinstance(obj, dict) and obj.get('ok') is False:
            self.send_header('X-EZ-Err', '1')          # galat dari server ini, bukan dari Google
        self.cors()
        self.end_headers()
        self.wfile.write(body)

    def fsend(self, path, ctype=None, info=None, name=None):
        size = os.path.getsize(path)
        a, z, code = 0, size - 1, 200
        rng = self.headers.get('Range')
        if rng:
            m = re.match(r'bytes=(\d*)-(\d*)', rng)
            if m and (m.group(1) or m.group(2)):
                if m.group(1) == '':
                    a = max(0, size - int(m.group(2)))
                else:
                    a = int(m.group(1))
                    z = min(size - 1, int(m.group(2))) if m.group(2) else size - 1
                if a > z or a >= size:
                    self.send_response(416)
                    self.send_header('Content-Range', 'bytes */%d' % size)
                    self.send_header('Content-Length', '0')
                    self.cors()
                    self.end_headers()
                    return
                code = 206
        self.send_response(code)
        self.send_header('Content-Type', ctype or MIME.get(os.path.splitext(path)[1].lower(), 'application/octet-stream'))
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(z - a + 1))
        if code == 206:
            self.send_header('Content-Range', 'bytes %d-%d/%d' % (a, z, size))
        if info:
            self.send_header('X-EZ-Info', base64.b64encode(json.dumps(info).encode()).decode())
        if name:
            self.send_header('Content-Disposition', 'attachment; filename="%s"' % re.sub(r'[^\w.\- ]', '_', name))
        self.cors()
        self.end_headers()
        try:
            with open(path, 'rb') as f:
                f.seek(a)
                left = z - a + 1
                while left > 0:
                    buf = f.read(min(262144, left))
                    if not buf:
                        break
                    self.wfile.write(buf)
                    left -= len(buf)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def authed(self, q):
        if not TOKEN:
            return True
        k = (self.headers.get('X-EZ-Key') or ('' if self.path.startswith('/api/gemini/') else (q.get('key') or [''])[0])
             or re.sub(r'^Api-Key\s+', '', self.headers.get('Authorization') or '', flags=re.I))
        return hmac.compare_digest(k.encode(), TOKEN.encode())

    def body(self):
        n = int(self.headers.get('Content-Length') or 0)
        if n > MAX_UP:
            raise ValueError('Berkas terlalu besar (maks %d MB).' % (MAX_UP // 1048576))
        return self.rfile.read(n) if n else b''

    def cobalt(self, b):
        """Kompatibel Cobalt: kolom "Server unduhan lanjutan" di aplikasi cukup diisi alamat server ini."""
        url = check_url(b.get('url'))
        audio = b.get('downloadMode') == 'audio'
        h = re.sub(r'\D', '', str(b.get('videoQuality') or '720')) or '720'
        host = self.headers.get('Host') or '127.0.0.1:%d' % PORT
        qs = urlencode({'url': url, 'kind': 'audio' if audio else 'video', 'h': h, 'key': TOKEN})
        return self.jsend({'status': 'tunnel', 'url': 'http://%s/api/media?%s' % (host, qs),
                           'filename': 'EZFlow.' + ('mp3' if audio else 'mp4')})

    def gemini(self, u, q, raw):
        """Teruskan panggilan model Gemini lewat server ini: semua fitur AI aplikasi memakai satu alamat yang sama."""
        rest = u.path[len('/api/gemini/'):]
        if not re.fullmatch(r'v1(beta)?/models(/[\w.\-]+(:\w+)?)?', rest):
            return self.jsend({'ok': False, 'error': 'Alamat Gemini tidak didukung.'}, 400)
        qs = {k: v[0] for k, v in q.items()}
        if not qs.get('key') and not self.headers.get('x-goog-api-key'):
            if not GEMINI_KEY:
                return self.jsend({'ok': False, 'error': 'Kunci Gemini kosong di aplikasi dan di server (GEMINI_API_KEY).'}, 400)
            qs['key'] = GEMINI_KEY
        hd = {'Content-Type': self.headers.get('Content-Type') or 'application/json'}
        if self.headers.get('x-goog-api-key'):
            hd['x-goog-api-key'] = self.headers.get('x-goog-api-key')
        req = Request(GEMINI_BASE + rest + ('?' + urlencode(qs) if qs else ''),
                      data=raw if self.command == 'POST' else None, headers=hd, method=self.command)
        try:
            with POOL['llm']():
                try:
                    r = urlopen(req, timeout=180)
                except HTTPError as e:
                    r = e                               # teruskan galat Google apa adanya (kuota, kunci salah)
                code, data = r.getcode(), r.read()
                ct = r.headers.get('Content-Type', 'application/json')
        except (URLError, OSError) as e:
            return self.jsend({'ok': False, 'error': 'Server tidak bisa menjangkau Gemini: %s' % getattr(e, 'reason', e)}, 502)
        self.send_response(code)
        self.send_header('Content-Type', ct)
        self.send_header('Content-Length', str(len(data)))
        self.cors()
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Content-Length', '0')
        self.cors()
        self.end_headers()

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == '/':
                ft = features()
                html = ('<meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">'
                        '<body style="font:16px system-ui;background:#150726;color:#fff;padding:24px">'
                        '<h2>EZ Flow Server Pribadi v%s</h2><p>Server aktif.</p><ul><li>yt-dlp: %s</li><li>ffmpeg: %s</li>'
                        '<li>Whisper: %s</li></ul><p>Isi alamat ini di aplikasi EZ Flow (Kliper &gt; Server pribadi).</p>'
                        % (VERSION, 'siap' if ft['ytdlp'] else 'belum', 'siap' if ft['ffmpeg'] else 'belum',
                           ft['whisper'] or 'belum')).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if u.path == '/ping':
                return self.jsend({'ok': True, 'name': 'EZFlow Server', 'v': VERSION, 'needKey': bool(TOKEN),
                                   'keyOk': self.authed(q), 'features': features(), 'jobs': True, 'gemini': True,
                                   'pools': {k: {'use': p.use, 'max': p.n, 'wait': p.wait} for k, p in POOL.items()}})
            if not self.authed(q):
                return self.jsend({'ok': False, 'code': 'auth', 'error': 'Kata sandi server salah.'}, 401)
            if u.path == '/api/info':
                return self.jsend(dict(ok=True, **media_info((q.get('url') or [''])[0])))
            if u.path == '/api/media':
                p = media_path((q.get('url') or [''])[0], (q.get('kind') or ['video'])[0], (q.get('h') or ['720'])[0])
                if (q.get('prep') or [''])[0] == '1':      # hanya siapkan berkas, balas ringkas
                    return self.jsend({'ok': True, 'size': os.path.getsize(p)})
                return self.fsend(p)
            if u.path.startswith('/api/gemini/'):
                return self.gemini(u, q, b'')
            if u.path.startswith('/api/job/'):
                j = JOBS.get(os.path.basename(u.path))
                if not j:
                    return self.jsend({'ok': False, 'error': 'Tugas tidak ditemukan (server sempat dimulai ulang?).'}, 404)
                return self.jsend(dict({k: v for k, v in j.items() if k != 't'}, ok=True))
            if u.path.startswith('/api/out/'):
                p = os.path.join(WORK, 'out', os.path.basename(u.path))
                if os.path.isfile(p):
                    return self.fsend(p)
            return self.jsend({'ok': False, 'code': 'nf', 'error': 'Alamat tidak dikenal.'}, 404)
        except (ValueError, RuntimeError) as e:
            self.jsend({'ok': False, 'error': str(e)}, 400)
        except Exception as e:
            self.jsend({'ok': False, 'error': 'Kesalahan server: %s' % e}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if not self.authed(q):
                self.rfile.read(int(self.headers.get('Content-Length') or 0))
                return self.jsend({'ok': False, 'code': 'auth', 'error': 'Kata sandi server salah.'}, 401)
            if u.path.startswith('/api/gemini/'):
                return self.gemini(u, q, self.rfile.read(int(self.headers.get('Content-Length') or 0)))
            if u.path == '/api/upload':
                n = int(self.headers.get('Content-Length') or 0)
                if n > MAX_UP:
                    raise ValueError('Berkas terlalu besar (maks %d MB).' % (MAX_UP // 1048576))
                ext = os.path.splitext(self.headers.get('X-Filename') or '')[1].lower()
                ext = ext if re.fullmatch(r'\.[a-z0-9]{2,5}', ext) else '.mp4'
                fid = uuid.uuid4().hex[:12]
                dst = os.path.join(WORK, 'up', fid + ext)
                left = n
                with open(dst, 'wb') as f:
                    while left > 0:
                        buf = self.rfile.read(min(1 << 20, left))
                        if not buf:
                            break
                        f.write(buf)
                        left -= len(buf)
                return self.jsend({'ok': True, 'id': fid, 'size': n - left, 'duration': duration_of(dst)})
            raw = self.body()
            ctype = (self.headers.get('Content-Type') or '').lower()
            b = json.loads(raw.decode('utf-8') or '{}') if ctype.startswith('application/json') else {}
            if u.path == '/api/job':
                kind = b.get('kind') if b.get('kind') in ('hd', 'transcribe') else 'clip'
                jid = uuid.uuid4().hex[:10]
                JOBS[jid] = {'id': jid, 'state': 'wait', 'pct': 0, 'msg': 'Menunggu giliran', 't': time.time()}
                threading.Thread(target=job_run, args=(jid, kind, b), daemon=True).start()
                return self.jsend({'ok': True, 'id': jid})
            if u.path in ('/', '/api/cobalt'):
                return self.cobalt(b)
            if u.path == '/api/transcribe':
                wav = tmp('.wav')
                made = []
                try:
                    if b.get('audio'):
                        src = tmp('.bin')
                        made.append(src)
                        open(src, 'wb').write(base64.b64decode(b['audio']))
                    elif b.get('id') or b.get('url'):
                        src = get_source(b)
                    else:
                        src = tmp('.bin')
                        made.append(src)
                        open(src, 'wb').write(raw)
                    lang = b.get('lang') or (q.get('lang') or ['id'])[0]
                    short = bool(b.get('short')) or (q.get('short') or ['0'])[0] == '1'
                    with POOL['ai']():
                        to_wav(src, wav)
                        segs = stt(wav, lang, short)
                finally:
                    for p in made + [wav, wav + '.out.json']:
                        if os.path.exists(p):
                            os.remove(p)
                return self.jsend({'ok': True, 'segments': segs, 'engine': whisper_kind()})
            if u.path in ('/api/clip', '/api/hd'):
                out, info = do_clip(b) if u.path == '/api/clip' else do_hd(b)
                keep = os.path.join(WORK, 'out', os.path.basename(out))
                shutil.move(out, keep)
                nm = re.sub(r'[^\w\- ]', '', b.get('name') or 'klip')[:40] or 'klip'
                return self.fsend(keep, 'video/mp4', info, nm + '.mp4')
            return self.jsend({'ok': False, 'code': 'nf', 'error': 'Alamat tidak dikenal.'}, 404)
        except (ValueError, RuntimeError, json.JSONDecodeError) as e:
            self.jsend({'ok': False, 'error': str(e)}, 400)
        except subprocess.TimeoutExpired:
            self.jsend({'ok': False, 'error': 'Proses terlalu lama dan dihentikan.'}, 504)
        except Exception as e:
            self.jsend({'ok': False, 'error': 'Kesalahan server: %s' % e}, 500)


def cleaner():
    while True:
        time.sleep(600)
        now = time.time()
        for k in [k for k, v in JOBS.items() if now - v.get('t', now) > TTL]:
            JOBS.pop(k, None)
        for d in ('media', 'up', 'out', 'tmp'):
            for p in glob.glob(os.path.join(WORK, d, '*')):
                try:
                    if now - os.path.getmtime(p) > TTL:
                        os.remove(p)
                except OSError:
                    pass


def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('10.255.255.255', 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return '127.0.0.1'


def main():
    if '--version' in sys.argv[1:]:
        print(VERSION)
        return
    ft = features()
    print('=' * 56)
    print(' EZ Flow Server Pribadi v%s' % VERSION)
    print('=' * 56)
    print(' yt-dlp  :', 'siap' if ft['ytdlp'] else 'BELUM (pip install -U yt-dlp)')
    print(' ffmpeg  :', 'siap' if ft['ffmpeg'] else 'BELUM (pkg install ffmpeg)')
    print(' Whisper :', ft['whisper'] or 'BELUM (lihat README_TERMUX.md)')
    print(' Sandi   :', 'aktif' if TOKEN else 'tidak ada (aman bila hanya di HP sendiri)')
    print(' Alamat di HP ini   : http://127.0.0.1:%d' % PORT)
    print(' Alamat di jaringan : http://%s:%d' % (lan_ip(), PORT))
    print(' Skrip              :', os.path.abspath(__file__))
    print(' Folder kerja       :', WORK)
    print('=' * 56)
    threading.Thread(target=cleaner, daemon=True).start()
    try:
        srv = ThreadingHTTPServer((HOST, PORT), H)
    except OSError as e:
        print('\n[GAGAL] Port %d sudah dipakai: server lama kemungkinan masih berjalan.' % PORT)
        print('        Jalankan:  pkill -f ezflow_server.py   lalu mulai lagi.   (%s)' % e)
        sys.exit(1)
    srv.daemon_threads = True
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('\nServer dihentikan.')


if __name__ == '__main__':
    main()
