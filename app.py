from flask import Flask, request, render_template_string, redirect, url_for, session, jsonify
import pyotp
import base64
import os
import time
import logging
import uuid
import datetime
import urllib.request
import numpy as np
from werkzeug.security import generate_password_hash, check_password_hash
import pickle
import cv2
import psycopg2
import psycopg2.extras
import psycopg2.errors
import shutil
from functools import wraps
import io
import re
import threading
import qrcode
from insightface.app import FaceAnalysis
try:
    import onnxruntime as ort
    _ORT_AVAILABLE = True
except ImportError:
    _ORT_AVAILABLE = False


# ────────────────────────────────────────────────
#  Конфигурация
# ────────────────────────────────────────────────

app = Flask(__name__)
app.secret_key = os.urandom(32)

FACE_THRESHOLD     = 0.55
ENCODINGS_FILE     = "known_faces/encodings.pickle"
MAX_ATTEMPTS       = 5
BLOCK_TIME_SECONDS = 30
KNOWN_FACES_DIR    = "known_faces"
PG_DSN = {
    'host':     'localhost',
    'port':     5432,
    'user':     'postgres',
    'password': 'ravil2004',
    'dbname':   'biometric_auth',
}

ANTISPOOF_MODEL_DIR  = "models"
ANTISPOOF_MODEL_NAME = "2.7_80x80_MiniFASNetV2.onnx"
ANTISPOOF_MODEL_PATH = os.path.join(ANTISPOOF_MODEL_DIR, ANTISPOOF_MODEL_NAME)
ANTISPOOF_THRESHOLD  = 0.55   # выше → живое лицо
# URL модели из репозитория Silent-Face-Anti-Spoofing (minivision-ai)
ANTISPOOF_MODEL_URL  = (
    "https://github.com/minivision-ai/Silent-Face-Anti-Spoofing"
    "/raw/master/resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.onnx"
)

# ── Rate-limiter: скользящее окно ───────────────
RATE_LIMIT_REQUESTS = 10    # макс. запросов с одного IP ...
RATE_LIMIT_WINDOW   = 10    # ... за это количество секунд

os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────
#  База данных PostgreSQL
# ────────────────────────────────────────────────

class _PgConn:
    """Тонкая обёртка над psycopg2 с sqlite3-совместимым API."""

    def __init__(self):
        self._conn = psycopg2.connect(**PG_DSN)

    def execute(self, sql, params=None):
        sql = sql.replace('?', '%s')
        cur = self._conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
        cur.execute(sql, params)
        return cur

    def commit(self):
        self._conn.commit()

    def rollback(self):
        self._conn.rollback()

    def close(self):
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type:
            self._conn.rollback()
        else:
            self._conn.commit()
        self._conn.close()


def get_db():
    return _PgConn()


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id            SERIAL PRIMARY KEY,
                username      TEXT    UNIQUE NOT NULL,
                password      TEXT    NOT NULL,
                totp_secret   TEXT    NOT NULL,
                is_admin      INTEGER NOT NULL DEFAULT 0,
                blocked_until TEXT    DEFAULT NULL,
                created_at    TIMESTAMP NOT NULL DEFAULT NOW()
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS login_history (
                id         SERIAL PRIMARY KEY,
                username   TEXT    NOT NULL,
                ip         TEXT    NOT NULL,
                user_agent TEXT,
                success    INTEGER NOT NULL DEFAULT 0,
                stage      TEXT    NOT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT NOW()
            )
        """)

    # Создаём admin если не существует
    with get_db() as conn:
        if not conn.execute('SELECT 1 FROM users WHERE username=%s', ('admin',)).fetchone():
            conn.execute(
                'INSERT INTO users (username, password, totp_secret, is_admin) VALUES (%s,%s,%s,%s)',
                ('admin',
                 generate_password_hash('12345', method='pbkdf2:sha256:600000'),
                 'JBSWY3DPEHPK3PXP',
                 1)
            )
            conn.commit()
            logger.info('Создан пользователь admin (пароль: 12345, TOTP: JBSWY3DPEHPK3PXP)')


def get_user(username):
    with get_db() as conn:
        return conn.execute('SELECT * FROM users WHERE username=%s', (username,)).fetchone()


def get_all_users():
    with get_db() as conn:
        return conn.execute(
            'SELECT id, username, is_admin, totp_secret, created_at, blocked_until FROM users ORDER BY id'
        ).fetchall()


def block_user(username: str, minutes: int):
    until = (datetime.datetime.now() + datetime.timedelta(minutes=minutes)).isoformat(timespec='seconds')
    with get_db() as conn:
        conn.execute('UPDATE users SET blocked_until=%s WHERE username=%s', (until, username))
        conn.commit()
    logger.info(f'[ADMIN] Пользователь {username} заблокирован на {minutes} мин (до {until})')


def unblock_user(username: str):
    with get_db() as conn:
        conn.execute('UPDATE users SET blocked_until=NULL WHERE username=%s', (username,))
        conn.commit()
    logger.info(f'[ADMIN] Пользователь {username} разблокирован')


def get_user_block_remaining(user_row) -> int:
    """Возвращает секунды до разблокировки, 0 если не заблокирован."""
    blocked_until = user_row['blocked_until'] if user_row else None
    if not blocked_until:
        return 0
    try:
        until_dt = datetime.datetime.fromisoformat(blocked_until)
        remaining = int((until_dt - datetime.datetime.now()).total_seconds())
        return max(0, remaining)
    except Exception:
        return 0


def get_hourly_events(date_str: str, hour_str: str):
    """События за конкретный час (date_str='2026-05-02', hour_str='14')."""
    start = datetime.datetime.strptime(f"{date_str} {hour_str.zfill(2)}:00:00", "%Y-%m-%d %H:%M:%S")
    end = start + datetime.timedelta(hours=1)
    with get_db() as conn:
        return conn.execute("""
            SELECT id, username, ip, stage, success, created_at, user_agent
            FROM login_history
            WHERE created_at >= %s AND created_at < %s
            ORDER BY id DESC LIMIT 500
        """, (start, end)).fetchall()


def create_user(username, password, totp_secret, is_admin=0):
    try:
        with get_db() as conn:
            conn.execute(
                'INSERT INTO users (username, password, totp_secret, is_admin) VALUES (%s,%s,%s,%s)',
                (username,
                 generate_password_hash(password, method='pbkdf2:sha256:600000'),
                 totp_secret, is_admin)
            )
            conn.commit()
        return True, None
    except psycopg2.errors.UniqueViolation:
        return False, 'A user with this name already exists'


def create_user_hashed(username, password_hash, totp_secret, is_admin=0):
    """Создаёт пользователя с уже готовым хэшем (для регистрации)."""
    try:
        with get_db() as conn:
            conn.execute(
                "INSERT INTO users (username, password, totp_secret, is_admin) VALUES (%s,%s,%s,%s)",
                (username, password_hash, totp_secret, is_admin)
            )
            conn.commit()
        return True, None
    except psycopg2.errors.UniqueViolation:
        return False, "A user with this name already exists"


def delete_user(username):
    with get_db() as conn:
        conn.execute('DELETE FROM users WHERE username=%s', (username,))
        conn.commit()
    user_dir = os.path.join(KNOWN_FACES_DIR, username)
    if os.path.exists(user_dir):
        shutil.rmtree(user_dir)
    global FACE_DATA
    FACE_DATA = encode_known_faces(force_reload=True)


# ── НОВАЯ ФУНКЦИЯ: запись события в журнал ──────────────────────────────────
def log_login(username: str, stage: str, success: bool):
    """
    Записывает попытку аутентификации в таблицу login_history.

    Параметры
    ---------
    username : str
        Имя пользователя (может быть «unknown» при неверном логине).
    stage    : str
        Этап аутентификации: 'password' | 'totp' | 'face'.
    success  : bool
        True — успех, False — провал.
    """
    try:
        ip         = request.remote_addr or 'unknown'
        user_agent = (request.user_agent.string or '')[:512]   # обрезаем на всякий случай
        with get_db() as conn:
            conn.execute(
                '''INSERT INTO login_history (username, ip, user_agent, success, stage)
                   VALUES (%s, %s, %s, %s, %s)''',
                (username, ip, user_agent, int(success), stage)
            )
            conn.commit()
    except Exception:
        logger.exception('[AUDIT] Ошибка записи в login_history')


def get_login_history(limit: int = 50):
    """Возвращает последние `limit` записей из журнала (новые — первыми)."""
    with get_db() as conn:
        return conn.execute(
            '''SELECT * FROM login_history ORDER BY id DESC LIMIT %s''',
            (limit,)
        ).fetchall()


# ── АНАЛИТИКА: агрегированные данные из журнала ─────────────────────────────

def get_analytics():
    """
    Собирает все аналитические показатели одним вызовом.
    Возвращает dict с готовыми данными для шаблона.
    """
    with get_db() as conn:
        # 1. Счётчики за 24 часа
        row = conn.execute("""
            SELECT
                COUNT(*)                                        AS total,
                SUM(CASE WHEN success=0 THEN 1 ELSE 0 END)     AS failures,
                SUM(CASE WHEN success=1 THEN 1 ELSE 0 END)     AS successes,
                COUNT(DISTINCT ip)                              AS unique_ips
            FROM login_history
            WHERE created_at >= NOW() - INTERVAL '24 hours'
        """).fetchone()

        stats_24h = dict(row) if row else {'total': 0, 'failures': 0, 'successes': 0, 'unique_ips': 0}

        # 2. Счётчики за 1 час
        row1h = conn.execute("""
            SELECT
                SUM(CASE WHEN success=0 THEN 1 ELSE 0 END) AS failures,
                SUM(CASE WHEN success=1 THEN 1 ELSE 0 END) AS successes
            FROM login_history
            WHERE created_at >= NOW() - INTERVAL '1 hour'
        """).fetchone()
        stats_1h = dict(row1h) if row1h else {'failures': 0, 'successes': 0}

        # 3. Подозрительные IP: ≥3 провалов подряд без единого успеха за 24ч
        suspicious_ips = conn.execute("""
            SELECT ip,
                   COUNT(*) AS fail_count,
                   MAX(created_at) AS last_seen
            FROM login_history
            WHERE success=0
              AND created_at >= NOW() - INTERVAL '24 hours'
              AND ip NOT IN (
                  SELECT DISTINCT ip FROM login_history
                  WHERE success=1
                    AND created_at >= NOW() - INTERVAL '24 hours'
              )
            GROUP BY ip
            HAVING COUNT(*) >= 3
            ORDER BY fail_count DESC
            LIMIT 10
        """).fetchall()

        # 4. IP, которые впервые появились у конкретного пользователя
        new_ip_for_user = conn.execute("""
            SELECT h.username, h.ip, h.created_at
            FROM login_history h
            WHERE h.success = 1
              AND h.created_at >= NOW() - INTERVAL '24 hours'
              AND NOT EXISTS (
                  SELECT 1 FROM login_history old
                  WHERE old.username = h.username
                    AND old.ip = h.ip
                    AND old.success = 1
                    AND old.id < h.id
              )
            ORDER BY h.created_at DESC
            LIMIT 10
        """).fetchall()

        # 5. Активность по часам за последние 24ч (для мини-бара)
        hourly = conn.execute("""
            SELECT TO_CHAR(created_at, 'HH24') AS hour,
                   SUM(CASE WHEN success=0 THEN 1 ELSE 0 END) AS failures,
                   SUM(CASE WHEN success=1 THEN 1 ELSE 0 END) AS successes
            FROM login_history
            WHERE created_at >= NOW() - INTERVAL '24 hours'
            GROUP BY hour
            ORDER BY hour
        """).fetchall()

        # 6. Топ-5 пользователей по числу провалов за 24ч
        top_fail_users = conn.execute("""
            SELECT username, COUNT(*) AS cnt
            FROM login_history
            WHERE success=0
              AND created_at >= NOW() - INTERVAL '24 hours'
            GROUP BY username
            ORDER BY cnt DESC
            LIMIT 5
        """).fetchall()

        # 7. Самый последний успешный вход
        last_success = conn.execute("""
            SELECT username, ip, created_at FROM login_history
            WHERE success=1 AND stage='face'
            ORDER BY id DESC LIMIT 1
        """).fetchone()

        # 8. Всего в БД
        total_all = conn.execute("SELECT COUNT(*) FROM login_history").fetchone()[0]

    return {
        'stats_24h':       stats_24h,
        'stats_1h':        stats_1h,
        'suspicious_ips':  [dict(r) for r in suspicious_ips],
        'new_ip_for_user': [dict(r) for r in new_ip_for_user],
        'hourly':          [dict(r) for r in hourly],
        'top_fail_users':  [dict(r) for r in top_fail_users],
        'last_success':    dict(last_success) if last_success else None,
        'total_all':       total_all,
    }


# ── НОВАЯ ФУНКЦИЯ: переключение прав администратора ─────────────────────────
def toggle_admin(username: str, make_admin: bool):
    """Назначает или снимает права администратора у пользователя."""
    with get_db() as conn:
        conn.execute(
            'UPDATE users SET is_admin=%s WHERE username=%s',
            (1 if make_admin else 0, username)
        )
        conn.commit()


init_db()


# ────────────────────────────────────────────────
#  InsightFace
# ────────────────────────────────────────────────

logger.info('Загрузка InsightFace (buffalo_sc)...')
FACE_APP = FaceAnalysis(name='buffalo_sc', providers=['CPUExecutionProvider'])
FACE_APP.prepare(ctx_id=0, det_size=(640, 640))
logger.info('InsightFace готов')


def get_embedding(img_bgr):
    faces = FACE_APP.get(img_bgr)
    if not faces:
        return None
    face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
    return face.normed_embedding


def cosine_sim(a, b):
    return float(np.dot(a, b))


def embedding_stability(embeddings):
    sims = [cosine_sim(embeddings[i-1], embeddings[i]) for i in range(1, len(embeddings))]
    return float(np.mean(sims)) if sims else 1.0


def texture_variance(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(np.var(gray))


def get_face_info(img_bgr):
    faces = FACE_APP.get(img_bgr)
    if not faces:
        return None, None
    face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
    return face.normed_embedding, face.kps


def detect_blink(kps_seq, frames_bgr, eye_var_threshold=450, drop_ratio=0.65):
    if not kps_seq:
        return False
    eye_vars = []
    eye_w = int(frames_bgr[0].shape[1] * 0.14)
    eye_h = int(frames_bgr[0].shape[0] * 0.10)
    for i in range(len(frames_bgr)):
        if kps_seq[i] is None:
            eye_vars.append(9999)
            continue
        frame_vars = []
        for eye_idx in [0, 1]:
            pt = kps_seq[i][eye_idx]
            x, y = int(pt[0]), int(pt[1])
            x1 = max(0, x - eye_w // 2)
            y1 = max(0, y - eye_h // 2)
            x2 = min(frames_bgr[i].shape[1], x + eye_w // 2)
            y2 = min(frames_bgr[i].shape[0], y + eye_h // 2)
            eye_crop = frames_bgr[i][y1:y2, x1:x2]
            if eye_crop.size == 0:
                continue
            gray = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2GRAY)
            frame_vars.append(float(np.var(gray)))
        eye_vars.append(min(frame_vars) if frame_vars else 9999)
    if not eye_vars:
        return False
    max_var = max(eye_vars)
    min_var_global = min(eye_vars)
    logger.info(f'[BLINK] max={max_var:.1f} min={min_var_global:.1f}')
    if min_var_global < eye_var_threshold:
        return True
    for v in eye_vars:
        if v < eye_var_threshold and v <= max_var * drop_ratio:
            return True
    return False


def encode_known_faces(force_reload=False):
    if not force_reload and os.path.exists(ENCODINGS_FILE):
        with open(ENCODINGS_FILE, 'rb') as f:
            data = pickle.load(f)
        logger.info(f"Загружен кэш: {len(data['embeddings'])} эталонов")
        return data
    logger.info('Кодирование эталонных лиц...')
    embeddings_list, names_list = [], []
    for uname in sorted(os.listdir(KNOWN_FACES_DIR)):
        user_dir = os.path.join(KNOWN_FACES_DIR, uname)
        if not os.path.isdir(user_dir):
            continue
        for fname in sorted(os.listdir(user_dir)):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            path = os.path.join(user_dir, fname)
            try:
                img = cv2.imread(path)
                if img is None:
                    continue
                emb = get_embedding(img)
                if emb is not None:
                    embeddings_list.append(emb)
                    names_list.append(uname)
                    logger.info(f'Эталон {uname}/{fname}: закодирован')
                else:
                    logger.warning(f'Эталон {uname}/{fname}: лицо не найдено')
            except Exception as e:
                logger.warning(f'Эталон {uname}/{fname}: ошибка — {e}')
    data = {'embeddings': embeddings_list, 'names': names_list}
    os.makedirs(os.path.dirname(ENCODINGS_FILE), exist_ok=True)
    with open(ENCODINGS_FILE, 'wb') as f:
        pickle.dump(data, f)
    logger.info(f"Сохранено {len(embeddings_list)} кодировок")
    return data


FACE_DATA = encode_known_faces()


# ────────────────────────────────────────────────
#  MiniFASNetV2 — анти-спуф модель
# ────────────────────────────────────────────────

def _download_antispoof_model():
    os.makedirs(ANTISPOOF_MODEL_DIR, exist_ok=True)
    logger.info(f'Загрузка MiniFASNetV2 из {ANTISPOOF_MODEL_URL} ...')
    try:
        urllib.request.urlretrieve(ANTISPOOF_MODEL_URL, ANTISPOOF_MODEL_PATH)
        logger.info(f'MiniFASNetV2 сохранён: {ANTISPOOF_MODEL_PATH}')
        return True
    except Exception as e:
        logger.warning(f'Не удалось скачать MiniFASNetV2: {e}')
        return False


_antispoof_session = None


def _load_antispoof():
    global _antispoof_session
    if _antispoof_session is not None:
        return _antispoof_session
    if not _ORT_AVAILABLE:
        logger.warning('onnxruntime не установлен — MiniFASNetV2 отключён')
        return None
    if not os.path.exists(ANTISPOOF_MODEL_PATH):
        logger.info('MiniFASNetV2 не найден, скачиваю...')
        if not _download_antispoof_model():
            return None
    try:
        _antispoof_session = ort.InferenceSession(
            ANTISPOOF_MODEL_PATH, providers=['CPUExecutionProvider'])
        logger.info('MiniFASNetV2 готов')
    except Exception as e:
        logger.warning(f'MiniFASNetV2 не загружен: {e}')
    return _antispoof_session


def antispoof_score(img_bgr, bbox):
    """
    Возвращает (is_real: bool | None, score: float | None).
    None означает, что модель недоступна — вызывающий код должен пропустить проверку.
    """
    sess = _load_antispoof()
    if sess is None:
        return None, None
    try:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        half = int(max(x2 - x1, y2 - y1) * 2.7 / 2)
        x1_ = max(0, cx - half);  y1_ = max(0, cy - half)
        x2_ = min(img_bgr.shape[1], cx + half)
        y2_ = min(img_bgr.shape[0], cy + half)
        crop = img_bgr[y1_:y2_, x1_:x2_]
        if crop.size == 0:
            return None, None
        crop = cv2.resize(crop, (80, 80)).astype(np.float32)
        crop = (crop - 127.5) / 128.0
        crop = crop.transpose(2, 0, 1)[np.newaxis]
        out = sess.run(None, {sess.get_inputs()[0].name: crop})[0][0]
        # out: [background, real, fake]  (3 класса)
        e = np.exp(out - out.max())
        probs = e / e.sum()
        real_score = float(probs[1])
        return real_score >= ANTISPOOF_THRESHOLD, real_score
    except Exception as e:
        logger.warning(f'[ANTISPOOF] ошибка инференса: {e}')
        return None, None


def get_face_full(img_bgr):
    """Возвращает (embedding, kps, bbox) для самого крупного лица или (None, None, None)."""
    faces = FACE_APP.get(img_bgr)
    if not faces:
        return None, None, None
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return face.normed_embedding, face.kps, face.bbox


# Предзагрузка модели при старте (не блокирует, просто логирует)
_load_antispoof()


# ────────────────────────────────────────────────
#  Brute-force защита
# ────────────────────────────────────────────────

FAILED_ATTEMPTS = {}


def is_ip_blocked(ip):
    rec = FAILED_ATTEMPTS.get(ip)
    if not rec:
        return False, None
    if rec['until'] > 0:
        if time.time() >= rec['until']:
            del FAILED_ATTEMPTS[ip]
            return False, None
        return True, int(rec['until'])
    return False, None


def register_failed_attempt(ip):
    rec = FAILED_ATTEMPTS.setdefault(ip, {'count': 0, 'until': 0})
    rec['count'] += 1
    logger.info(f'[ATTEMPT] {ip} попытка {rec["count"]}/{MAX_ATTEMPTS}')
    if rec['count'] >= MAX_ATTEMPTS:
        rec['until'] = time.time() + BLOCK_TIME_SECONDS
        logger.warning(f'[BLOCK] {ip} заблокирован на {BLOCK_TIME_SECONDS} сек')


def clear_attempts(ip):
    FAILED_ATTEMPTS.pop(ip, None)


# ────────────────────────────────────────────────
#  Rate-limiter: скользящее окно (in-memory)
# ────────────────────────────────────────────────
# Структура: { ip: deque([timestamp, ...]) }

from collections import deque

RATE_WINDOWS: dict = {}


def is_rate_limited(ip: str) -> bool:
    """
    Возвращает True, если IP превысил RATE_LIMIT_REQUESTS запросов
    за последние RATE_LIMIT_WINDOW секунд.
    При каждом вызове фиксирует текущий запрос в скользящем окне.
    """
    now = time.time()
    window = RATE_WINDOWS.setdefault(ip, deque())

    # Удаляем устаревшие метки
    while window and now - window[0] > RATE_LIMIT_WINDOW:
        window.popleft()

    window.append(now)

    if len(window) > RATE_LIMIT_REQUESTS:
        logger.warning(
            f'[RATE-LIMIT] {ip}: {len(window)} запросов за {RATE_LIMIT_WINDOW}s '
            f'(лимит {RATE_LIMIT_REQUESTS})'
        )
        return True
    return False


# ────────────────────────────────────────────────
#  Защита от повторного использования TOTP-кода
# ────────────────────────────────────────────────
# Ключ: (username, code), значение: время истечения.
# Код хранится 90 секунд — покрывает valid_window=1 (3 × 30 с).

_USED_TOTP: dict[tuple, float] = {}
_USED_TOTP_LOCK = threading.Lock()


def _totp_already_used(username: str, code: str) -> bool:
    now = time.time()
    with _USED_TOTP_LOCK:
        expired = [k for k, exp in _USED_TOTP.items() if exp < now]
        for k in expired:
            del _USED_TOTP[k]
        return (username, code) in _USED_TOTP


def _mark_totp_used(username: str, code: str) -> None:
    with _USED_TOTP_LOCK:
        _USED_TOTP[(username, code)] = time.time() + 90


# ────────────────────────────────────────────────
#  Трекинг онлайн-пользователей
# ────────────────────────────────────────────────
# username → timestamp последнего heartbeat
ONLINE_USERS: dict[str, float] = {}
_ONLINE_LOCK = threading.Lock()
ONLINE_TIMEOUT = 15   # секунд без heartbeat → считать оффлайн


def mark_online(username: str) -> None:
    with _ONLINE_LOCK:
        ONLINE_USERS[username] = time.time()


def mark_offline(username: str) -> None:
    with _ONLINE_LOCK:
        ONLINE_USERS.pop(username, None)


def get_online_usernames() -> list:
    now = time.time()
    with _ONLINE_LOCK:
        expired = [u for u, t in ONLINE_USERS.items() if now - t > ONLINE_TIMEOUT]
        for u in expired:
            del ONLINE_USERS[u]
        return list(ONLINE_USERS.keys())


# ────────────────────────────────────────────────
#  Декораторы доступа
# ────────────────────────────────────────────────

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'username' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'username' not in session:
            return redirect(url_for('login'))
        user = get_user(session['username'])
        if not user or not user['is_admin']:
            return '<h2 style="color:red;font-family:Arial">Access denied</h2>', 403
        return f(*args, **kwargs)
    return decorated


# ────────────────────────────────────────────────
#  Шаблоны
# ────────────────────────────────────────────────

DARK_THEME_CSS = ''  # replaced by static/css/main.css

_CSS_LINK = '<link rel="stylesheet" href="/static/css/main.css">'

BLOCK_SCRIPT = (
    '<script>var blockEnd={{ block_end|default("null") }};'
    'if(blockEnd){'
    'var f=document.getElementById("main-form");if(f)f.style.display="none";'
    'var bl=document.getElementById("blocked-banner");if(bl)bl.style.display="block";'
    'var iv=setInterval(function(){'
    'var rem=blockEnd-Math.floor(Date.now()/1000);'
    'if(rem<=0){clearInterval(iv);location.reload();}'
    'var t=document.getElementById("timer");if(t)t.textContent=rem;},1000);'
    'var t=document.getElementById("timer");if(t)t.textContent=blockEnd-Math.floor(Date.now()/1000);'
    '}</script>'
)

LOGIN_FORM = '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Login — Gate</title>
  <link rel="stylesheet" href="/static/css/main.css">
</head>
<body>
<div class="page-center">
  <div class="container">

    <div class="brand">
      <div class="brand-icon">
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
          <path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.623 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z"/>
        </svg>
      </div>
      <div>
        <div class="brand-name">Gate</div>
        <div class="brand-tagline">Multi-Factor Authentication System</div>
      </div>
    </div>

    <div class="page-title">Welcome</div>
    <div class="page-subtitle">Enter your credentials to sign in</div>

    {% if error %}
    <div class="alert alert-error">
      <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
        <path stroke-linecap="round" stroke-linejoin="round" d="M12 9v3.75m9-.75a9 9 0 11-18 0 9 9 0 0118 0zm-9 3.75h.008v.008H12v-.008z"/>
      </svg>
      {{ error }}
    </div>
    {% endif %}

    <form method="post" id="main-form">
      <div class="input-wrap">
        <svg class="input-icon" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
          <path stroke-linecap="round" stroke-linejoin="round" d="M15.75 6a3.75 3.75 0 11-7.5 0 3.75 3.75 0 017.5 0zM4.501 20.118a7.5 7.5 0 0114.998 0A17.933 17.933 0 0112 21.75c-2.676 0-5.216-.584-7.499-1.632z"/>
        </svg>
        <input class="input-field" type="text" name="login" id="f-login" placeholder=" " autocomplete="username" required>
        <label class="input-label" for="f-login">Username</label>
      </div>

      <div class="input-wrap" style="position:relative">
        <svg class="input-icon" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
          <path stroke-linecap="round" stroke-linejoin="round" d="M16.5 10.5V6.75a4.5 4.5 0 10-9 0v3.75m-.75 11.25h10.5a2.25 2.25 0 002.25-2.25v-6.75a2.25 2.25 0 00-2.25-2.25H6.75a2.25 2.25 0 00-2.25 2.25v6.75a2.25 2.25 0 002.25 2.25z"/>
        </svg>
        <input class="input-field" type="password" name="password" id="f-pass" placeholder=" " autocomplete="current-password" required style="padding-right:44px">
        <label class="input-label" for="f-pass">Password</label>
        <button type="button" onclick="togglePass('f-pass','eye-login')" title="Show/hide password"
          style="position:absolute;right:10px;top:50%;transform:translateY(-50%);background:none;border:none;cursor:pointer;color:var(--text-muted);padding:4px;line-height:0;transition:color 0.15s">
          <svg id="eye-login" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:18px;height:18px">
            <path stroke-linecap="round" stroke-linejoin="round" d="M3.98 8.223A10.477 10.477 0 001.934 12C3.226 16.338 7.244 19.5 12 19.5c.993 0 1.953-.138 2.863-.395M6.228 6.228A10.45 10.45 0 0112 4.5c4.756 0 8.773 3.162 10.065 7.498a10.523 10.523 0 01-4.293 5.774M6.228 6.228L3 3m3.228 3.228l3.65 3.65m7.894 7.894L21 21m-3.228-3.228l-3.65-3.65m0 0a3 3 0 10-4.243-4.243m4.242 4.242L9.88 9.88"/>
          </svg>
        </button>
      </div>

      <button type="submit" class="btn-primary" style="margin-top:8px">
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:18px;height:18px">
          <path stroke-linecap="round" stroke-linejoin="round" d="M15.75 9V5.25A2.25 2.25 0 0013.5 3h-6a2.25 2.25 0 00-2.25 2.25v13.5A2.25 2.25 0 007.5 21h6a2.25 2.25 0 002.25-2.25V15M12 9l-3 3m0 0l3 3m-3-3h12.75"/>
        </svg>
        Sign In
      </button>
    </form>

    <div id="blocked-banner" class="blocked-banner">
      <div class="blocked-title">Access Temporarily Blocked</div>
      <div class="blocked-timer"><span id="timer">—</span></div>
      <div class="blocked-label">seconds until unblocked</div>
    </div>

    <p style="margin-top:24px;text-align:center;font-size:14px;color:var(--text-muted)">
      No account? <a href="/register">Register</a>
    </p>

  </div>
</div>
''' + BLOCK_SCRIPT + '''
<script>
function togglePass(inputId, iconId) {
  var inp = document.getElementById(inputId);
  var ico = document.getElementById(iconId);
  if (inp.type === 'password') {
    inp.type = 'text';
    ico.innerHTML = '<path stroke-linecap="round" stroke-linejoin="round" d="M2.036 12.322a1.012 1.012 0 010-.639C3.423 7.51 7.36 4.5 12 4.5c4.638 0 8.573 3.007 9.963 7.178.07.207.07.431 0 .639C20.577 16.49 16.64 19.5 12 19.5c-4.638 0-8.573-3.007-9.963-7.178z"/><path stroke-linecap="round" stroke-linejoin="round" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z"/>';
  } else {
    inp.type = 'password';
    ico.innerHTML = '<path stroke-linecap="round" stroke-linejoin="round" d="M3.98 8.223A10.477 10.477 0 001.934 12C3.226 16.338 7.244 19.5 12 19.5c.993 0 1.953-.138 2.863-.395M6.228 6.228A10.45 10.45 0 0112 4.5c4.756 0 8.773 3.162 10.065 7.498a10.523 10.523 0 01-4.293 5.774M6.228 6.228L3 3m3.228 3.228l3.65 3.65m7.894 7.894L21 21m-3.228-3.228l-3.65-3.65m0 0a3 3 0 10-4.243-4.243m4.242 4.242L9.88 9.88"/>';
  }
}
</script>
</body>
</html>'''

TOTP_FORM = '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>2FA — Gate</title>
  <link rel="stylesheet" href="/static/css/main.css">
</head>
<body>
<div class="page-center">
  <div class="container">

    <div class="brand">
      <div class="brand-icon">
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
          <path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.623 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z"/>
        </svg>
      </div>
      <div>
        <div class="brand-name">Gate</div>
        <div class="brand-tagline">Two-Factor Authentication</div>
      </div>
    </div>

    <div class="page-title">Verification Code</div>
    <div class="page-subtitle">Enter the 6-digit code from your authenticator app</div>

    <details class="totp-hint">
      <summary>How to get the code?</summary>
      <ol class="totp-hint-list">
        <li>Open your authenticator app on your phone<br><span class="totp-hint-apps">Google Authenticator · Authy · Microsoft Authenticator</span></li>
        <li>Find the entry <strong>Gate</strong></li>
        <li>Enter the displayed 6-digit code — it is valid for 30 seconds</li>
      </ol>
    </details>

    {% if error %}
    <div class="alert alert-error" id="totp-error">
      <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
        <path stroke-linecap="round" stroke-linejoin="round" d="M12 9v3.75m9-.75a9 9 0 11-18 0 9 9 0 0118 0zm-9 3.75h.008v.008H12v-.008z"/>
      </svg>
      {{ error }}
    </div>
    {% endif %}

    <div class="totp-timer-wrap">
      <div class="totp-timer-ring">
        <svg viewBox="0 0 64 64">
          <circle class="totp-ring-bg" cx="32" cy="32" r="26"/>
          <circle class="totp-ring-fg" id="totp-ring" cx="32" cy="32" r="26"/>
        </svg>
        <div class="totp-timer-num" id="totp-secs">30</div>
      </div>
      <div class="totp-timer-label">seconds until code refresh</div>
    </div>

    <form method="post" id="main-form">
      <input type="hidden" name="totp_code" id="totp-hidden">
      <div class="pin-row" id="pin-row">
        <input class="pin-cell" type="text" maxlength="1" inputmode="numeric" pattern="[0-9]" autocomplete="one-time-code">
        <input class="pin-cell" type="text" maxlength="1" inputmode="numeric" pattern="[0-9]">
        <input class="pin-cell" type="text" maxlength="1" inputmode="numeric" pattern="[0-9]">
        <input class="pin-cell" type="text" maxlength="1" inputmode="numeric" pattern="[0-9]">
        <input class="pin-cell" type="text" maxlength="1" inputmode="numeric" pattern="[0-9]">
        <input class="pin-cell" type="text" maxlength="1" inputmode="numeric" pattern="[0-9]">
      </div>
      <button type="submit" class="btn-primary" style="margin-top:20px">
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:18px;height:18px">
          <path stroke-linecap="round" stroke-linejoin="round" d="M4.5 12.75l6 6 9-13.5"/>
        </svg>
        Confirm
      </button>
    </form>

    <div id="blocked-banner" class="blocked-banner">
      <div class="blocked-title">Access Temporarily Blocked</div>
      <div class="blocked-timer"><span id="timer">—</span></div>
      <div class="blocked-label">seconds until unblocked</div>
    </div>

    <div style="margin-top:20px;text-align:center">
      <button type="button" class="btn-ghost btn-sm" onclick="location.href='/'">
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:16px;height:16px">
          <path stroke-linecap="round" stroke-linejoin="round" d="M10.5 19.5L3 12m0 0l7.5-7.5M3 12h18"/>
        </svg>
        Back
      </button>
    </div>

  </div>
</div>
<script>
(function(){
  var cells = document.querySelectorAll('.pin-cell');
  var hidden = document.getElementById('totp-hidden');
  var form   = document.getElementById('main-form');
  {% if error %}
  cells.forEach(function(c){ c.classList.add('error-state'); c.value=''; });
  setTimeout(function(){ cells.forEach(function(c){ c.classList.remove('error-state'); }); }, 600);
  {% endif %}
  cells.forEach(function(cell, i){
    cell.addEventListener('input', function(){
      var v = cell.value.replace(/\\D/g,'');
      cell.value = v.slice(-1);
      if(v && i < cells.length-1) cells[i+1].focus();
      cell.classList.toggle('filled', !!cell.value);
      updateHidden();
      if(allFilled()) form.requestSubmit ? form.requestSubmit() : form.submit();
    });
    cell.addEventListener('keydown', function(e){
      if(e.key==='Backspace' && !cell.value && i>0){ cells[i-1].focus(); cells[i-1].value=''; cells[i-1].classList.remove('filled'); updateHidden(); }
      if(e.key==='ArrowLeft'  && i>0) cells[i-1].focus();
      if(e.key==='ArrowRight' && i<cells.length-1) cells[i+1].focus();
    });
    cell.addEventListener('paste', function(e){
      var txt = (e.clipboardData||window.clipboardData).getData('text').replace(/\\D/g,'');
      if(txt.length===6){ cells.forEach(function(c,j){ c.value=txt[j]||''; c.classList.toggle('filled',!!c.value); }); updateHidden(); e.preventDefault(); if(allFilled()) setTimeout(function(){ form.requestSubmit ? form.requestSubmit() : form.submit(); },50); }
    });
  });
  function allFilled(){ return Array.from(cells).every(function(c){ return c.value; }); }
  function updateHidden(){ hidden.value = Array.from(cells).map(function(c){ return c.value; }).join(''); }
  if(cells[0]) cells[0].focus();

  /* TOTP ring countdown */
  var ring = document.getElementById('totp-ring');
  var secs = document.getElementById('totp-secs');
  var circumference = 2 * Math.PI * 26;
  ring.style.strokeDasharray = circumference;
  function tick(){
    var now = Math.floor(Date.now()/1000);
    var rem = 30 - (now % 30);
    if(secs) secs.textContent = rem;
    var offset = circumference * (1 - rem/30);
    ring.style.strokeDashoffset = offset;
    ring.classList.toggle('urgent', rem <= 7);
  }
  tick();
  setInterval(tick, 1000);
})();
</script>
''' + BLOCK_SCRIPT + '''
</body>
</html>'''

BIOMETRY_FORM = '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Biometrics — Gate</title>
  <link rel="stylesheet" href="/static/css/main.css">
</head>
<body>
<div class="page-center">
  <div class="container">

    <div class="brand">
      <div class="brand-icon">
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
          <path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.623 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z"/>
        </svg>
      </div>
      <div>
        <div class="brand-name">Gate</div>
        <div class="brand-tagline">Biometric Verification</div>
      </div>
    </div>

    <div class="page-title">Face Verification</div>
    <div class="page-subtitle">The system will verify that you are a real person</div>

    <div class="camera-wrap">
      <div class="camera-ring" id="camera-ring-wrap">
        <div class="camera-ring-border" id="ring-border"></div>
        <video class="camera-video" id="video" autoplay playsinline muted></video>
      </div>
      <div class="challenge-box" id="challenge-box"></div>
      <div class="progress-text" id="progress"></div>
      <div class="camera-status-text" id="status">Starting camera...</div>
    </div>

    <div id="result"></div>

    <div style="display:flex;gap:10px;justify-content:center;margin-top:8px">
      <button id="captureBtn" class="btn-primary" onclick="startLiveness()" disabled>
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:18px;height:18px">
          <path stroke-linecap="round" stroke-linejoin="round" d="M2.036 12.322a1.012 1.012 0 010-.639C3.423 7.51 7.36 4.5 12 4.5c4.638 0 8.573 3.007 9.963 7.178.07.207.07.431 0 .639C20.577 16.49 16.64 19.5 12 19.5c-4.638 0-8.573-3.007-9.964-7.178z"/>
          <path stroke-linecap="round" stroke-linejoin="round" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z"/>
        </svg>
        Start Verification
      </button>
      <button class="btn-ghost" onclick="location.href='/'">
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:16px;height:16px">
          <path stroke-linecap="round" stroke-linejoin="round" d="M10.5 19.5L3 12m0 0l7.5-7.5M3 12h18"/>
        </svg>
        Back
      </button>
    </div>

  </div>
</div>
<script>
var v  = document.getElementById('video');
var s  = document.getElementById('status');
var r  = document.getElementById('result');
var b  = document.getElementById('captureBtn');
var cb = document.getElementById('challenge-box');
var pr = document.getElementById('progress');
var rb = document.getElementById('ring-border');
var CHAL = ['Smile','Blink','Turn head left','Turn head right','Raise eyebrows'];

function setRing(state){
  rb.className = 'camera-ring-border' + (state ? ' '+state : '');
}
function setStatus(text, cls){
  s.textContent = text;
  s.className = 'camera-status-text' + (cls ? ' '+cls : '');
}

function startCamera(){
  if(!navigator.mediaDevices||!navigator.mediaDevices.getUserMedia){
    setStatus('Browser does not support camera','err'); return;
  }
  navigator.mediaDevices.getUserMedia({video:{width:640,height:480},audio:false})
    .then(function(stream){
      v.srcObject=stream;
      v.onloadedmetadata=function(){ setStatus('Camera ready — click Start Verification','active'); b.disabled=false; };
    })
    .catch(function(err){
      var m='Error: '+err.name;
      if(err.name==='NotAllowedError') m='No camera access. Allow it in your browser.';
      if(err.name==='NotFoundError')   m='Camera not found.';
      if(err.name==='NotReadableError') m='Camera is in use by another application.';
      setStatus(m,'err');
    });
}
startCamera();

function grabFrame(){
  var c=document.createElement('canvas');
  c.width=v.videoWidth||640; c.height=v.videoHeight||480;
  c.getContext('2d').drawImage(v,0,0,c.width,c.height);
  return c.toDataURL('image/jpeg',0.88);
}
function delay(ms){ return new Promise(function(res){ setTimeout(res,ms); }); }

async function startLiveness(){
  b.disabled=true; r.innerHTML='';
  var task=CHAL[Math.floor(Math.random()*CHAL.length)];
  cb.style.display='block'; cb.textContent=task;
  setRing('scanning');
  var frames=[];
  for(var i=1;i<=3;i++){
    pr.textContent='Frame '+i+' of 3...';
    setStatus('Perform the task...','active');
    await delay(i===1?800:900);
    frames.push(grabFrame());
  }
  cb.style.display='none'; pr.textContent='';
  setStatus('Analyzing biometrics...','active');
  r.innerHTML='';
  fetch('/verify_face',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({frames:frames,username:'{{ username }}'})})
  .then(function(res){ return res.json(); })
  .then(function(data){
    if(data.success){
      setRing('success');
      setStatus('Face confirmed!','ok');
      r.innerHTML='<div class="result-block success-result">Authentication successful</div>';
      setTimeout(function(){ location.href='/dashboard'; },1400);
    } else {
      setRing('error');
      setStatus('Try again','err');
      r.innerHTML='<div class="result-block danger-result">'+(data.message||'Verification error')+'</div>';
      b.disabled=false;
      setTimeout(function(){ setRing(''); r.innerHTML=''; setStatus('Click Start Verification',''); }, 3500);
    }
  })
  .catch(function(){ setRing('error'); r.innerHTML='<div class="result-block danger-result">Network error</div>'; b.disabled=false; });
}
</script>
</body>
</html>'''

DASHBOARD_PAGE = '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Dashboard — Gate</title>
  <link rel="stylesheet" href="/static/css/main.css">
</head>
<body>

<nav class="topbar">
  <a href="/dashboard" class="topbar-brand">
    <div class="topbar-brand-icon">
      <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
        <path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.623 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z"/>
      </svg>
    </div>
    <span class="topbar-brand-name">Gate</span>
  </a>
  <div class="topbar-spacer"></div>
  <div class="topbar-user">
    <div class="topbar-avatar">{{ username[0]|upper }}</div>
    <span class="topbar-username">{{ username }}</span>
    {% if is_admin %}<span class="badge badge-admin" style="margin-left:8px">Admin</span>{% endif %}
  </div>
</nav>

<div class="main-content" style="max-width:960px;margin:0 auto">

  <!-- Приветственный заголовок -->
  <div style="margin-bottom:28px;display:flex;align-items:flex-start;justify-content:space-between;flex-wrap:wrap;gap:12px">
    <div>
      <h1 style="font-size:26px;font-weight:800;letter-spacing:-0.5px;margin-bottom:6px">
        Welcome, {{ username }}!
      </h1>
      <p style="color:var(--text-secondary);font-size:15px;margin:0">
        You have successfully completed all stages of multi-factor authentication.
      </p>
    </div>
    <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
      {% if is_admin %}
      <a href="/admin" class="btn-success" style="text-decoration:none">
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:16px;height:16px">
          <path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.623 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z"/>
        </svg>
        Admin Panel
      </a>
      {% endif %}
      <a href="/logout" class="btn-danger" style="text-decoration:none">
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:16px;height:16px">
          <path stroke-linecap="round" stroke-linejoin="round" d="M15.75 9V5.25A2.25 2.25 0 0013.5 3h-6a2.25 2.25 0 00-2.25 2.25v13.5A2.25 2.25 0 007.5 21h6a2.25 2.25 0 002.25-2.25V15m3 0l3-3m0 0l-3-3m3 3H9"/>
        </svg>
        Sign Out
      </a>
    </div>
  </div>

  <!-- Карточки статусов -->
  <div class="stat-grid" style="grid-template-columns:repeat(auto-fit,minmax(200px,1fr));margin-bottom:28px">

    <div class="stat-card green">
      <div class="stat-card-accent"></div>
      <div class="stat-card-icon">
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
          <path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75L11.25 15 15 9.75M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/>
        </svg>
      </div>
      <div class="stat-num">3/3</div>
      <div class="stat-label">Stages completed</div>
      <div class="stat-sub">Password · TOTP · Biometrics</div>
    </div>

    <div class="stat-card blue">
      <div class="stat-card-accent"></div>
      <div class="stat-card-icon">
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
          <path stroke-linecap="round" stroke-linejoin="round" d="M15.75 6a3.75 3.75 0 11-7.5 0 3.75 3.75 0 017.5 0zM4.501 20.118a7.5 7.5 0 0114.998 0A17.933 17.933 0 0112 21.75c-2.676 0-5.216-.584-7.499-1.632z"/>
        </svg>
      </div>
      <div class="stat-num" style="font-size:20px;padding-top:6px">{{ username }}</div>
      <div class="stat-label">Current User</div>
      <div class="stat-sub">
        {% if is_admin %}Role: Administrator{% else %}Role: User{% endif %}
      </div>
    </div>

    <div class="stat-card yellow">
      <div class="stat-card-accent"></div>
      <div class="stat-card-icon">
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
          <path stroke-linecap="round" stroke-linejoin="round" d="M12 6v6h4.5m4.5 0a9 9 0 11-18 0 9 9 0 0118 0z"/>
        </svg>
      </div>
      <div class="stat-num" style="font-size:13px;padding-top:4px;line-height:1.5;word-break:break-all">{{ last_login }}</div>
      <div class="stat-label">Last Login</div>
      <div class="stat-sub">Successful authentication</div>
    </div>

    <div class="stat-card" style="border-color:var(--border)">
      <div class="stat-card-accent" style="background:var(--text-muted)"></div>
      <div class="stat-card-icon" style="color:var(--text-muted)">
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
          <path stroke-linecap="round" stroke-linejoin="round" d="M6.75 3v2.25M17.25 3v2.25M3 18.75V7.5a2.25 2.25 0 012.25-2.25h13.5A2.25 2.25 0 0121 7.5v11.25m-18 0A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75m-18 0v-7.5A2.25 2.25 0 015.25 9h13.5A2.25 2.25 0 0121 9v7.5"/>
        </svg>
      </div>
      <div class="stat-num" style="font-size:13px;padding-top:4px;line-height:1.5">{{ created_at }}</div>
      <div class="stat-label">Registration Date</div>
      <div class="stat-sub">Account active</div>
    </div>

  </div>

  <!-- Информация о методах защиты -->
  <div class="card" style="margin-bottom:24px;padding:20px 24px">
    <div style="font-size:15px;font-weight:700;margin-bottom:16px;display:flex;align-items:center;gap:8px">
      <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:18px;height:18px;color:var(--accent)">
        <path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.623 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z"/>
      </svg>
      Active Protection Methods
    </div>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px">
      <div style="display:flex;align-items:center;gap:10px;padding:12px 14px;background:var(--bg-input);border-radius:var(--radius-md);border:1px solid var(--border)">
        <span style="width:8px;height:8px;border-radius:50%;background:var(--success);flex-shrink:0"></span>
        <div>
          <div style="font-size:13px;font-weight:600;color:var(--text-primary)">Password</div>
          <div style="font-size:11px;color:var(--text-muted)">First factor</div>
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:10px;padding:12px 14px;background:var(--bg-input);border-radius:var(--radius-md);border:1px solid var(--border)">
        <span style="width:8px;height:8px;border-radius:50%;background:var(--success);flex-shrink:0"></span>
        <div>
          <div style="font-size:13px;font-weight:600;color:var(--text-primary)">TOTP Code</div>
          <div style="font-size:11px;color:var(--text-muted)">Second factor (30 sec)</div>
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:10px;padding:12px 14px;background:var(--bg-input);border-radius:var(--radius-md);border:1px solid var(--border)">
        <span style="width:8px;height:8px;border-radius:50%;background:var(--success);flex-shrink:0"></span>
        <div>
          <div style="font-size:13px;font-weight:600;color:var(--text-primary)">Biometrics</div>
          <div style="font-size:11px;color:var(--text-muted)">Face recognition</div>
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:10px;padding:12px 14px;background:var(--bg-input);border-radius:var(--radius-md);border:1px solid var(--border)">
        <span style="width:8px;height:8px;border-radius:50%;background:var(--success);flex-shrink:0"></span>
        <div>
          <div style="font-size:13px;font-weight:600;color:var(--text-primary)">Anti-spoofing</div>
          <div style="font-size:11px;color:var(--text-muted)">Protection against photo/video</div>
        </div>
      </div>
    </div>
  </div>

  <!-- Информационная плашка -->
  <div class="alert-box info" style="margin-bottom:0">
    <div class="alert-title">Session active</div>
    Your session is secured. To end your session, use the Sign Out button.
    If you lose your TOTP device, contact the administrator immediately.
  </div>

</div>
<script>
(function(){
  function heartbeat(){ fetch('/api/heartbeat',{method:'POST'}); }
  heartbeat();
  setInterval(heartbeat, 5000);
})();
</script>
</body>
</html>'''

ADMIN_PAGE = '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Administration — Gate</title>
  <link rel="stylesheet" href="/static/css/main.css">
</head>
<body>

<nav class="topbar">
  <a href="/dashboard" class="topbar-brand">
    <div class="topbar-brand-icon">
      <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
        <path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.623 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z"/>
      </svg>
    </div>
    <span class="topbar-brand-name">Gate</span>
  </a>
  <div class="topbar-spacer"></div>
  <div class="topbar-user">
    <a href="/dashboard" class="btn-ghost btn-sm">Home</a>
    <a href="/logout" class="btn-danger btn-sm">Sign Out</a>
  </div>
</nav>

<div class="main-content container-wide">

  <div style="margin-bottom:24px">
    <h1 style="font-size:24px;font-weight:800;letter-spacing:-0.5px">Admin Panel</h1>
  </div>

  {% if success %}
  <div class="alert alert-success" style="margin-bottom:16px">
    <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
      <path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75L11.25 15 15 9.75M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/>
    </svg>
    {{ success }}
  </div>
  {% endif %}
  {% if error %}
  <div class="alert alert-error" style="margin-bottom:16px">
    <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
      <path stroke-linecap="round" stroke-linejoin="round" d="M12 9v3.75m9-.75a9 9 0 11-18 0 9 9 0 0118 0zm-9 3.75h.008v.008H12v-.008z"/>
    </svg>
    {{ error }}
  </div>
  {% endif %}

  <div class="tabs">
    <button class="tab-btn active" data-tab="users" onclick="switchTab('users',this)">
      <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:16px;height:16px"><path stroke-linecap="round" stroke-linejoin="round" d="M15 19.128a9.38 9.38 0 002.625.372 9.337 9.337 0 004.121-.952 4.125 4.125 0 00-7.533-2.493M15 19.128v-.003c0-1.113-.285-2.16-.786-3.07M15 19.128v.106A12.318 12.318 0 018.624 21c-2.331 0-4.512-.645-6.374-1.766l-.001-.109a6.375 6.375 0 0111.964-3.07M12 6.375a3.375 3.375 0 11-6.75 0 3.375 3.375 0 016.75 0zm8.25 2.25a2.625 2.625 0 11-5.25 0 2.625 2.625 0 015.25 0z"/></svg>
      Users
    </button>
    <button class="tab-btn" data-tab="add" onclick="switchTab('add',this)">
      <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:16px;height:16px"><path stroke-linecap="round" stroke-linejoin="round" d="M19 7.5v3m0 0v3m0-3h3m-3 0h-3m-2.25-4.125a3.375 3.375 0 11-6.75 0 3.375 3.375 0 016.75 0zM4 19.235v-.11a6.375 6.375 0 0112.75 0v.109A12.318 12.318 0 0110.374 21a12.318 12.318 0 01-6.374-1.766z"/></svg>
      Add +
    </button>
    <button class="tab-btn" data-tab="analytics" onclick="switchTab('analytics',this)">
      <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:16px;height:16px"><path stroke-linecap="round" stroke-linejoin="round" d="M3 13.125C3 12.504 3.504 12 4.125 12h2.25c.621 0 1.125.504 1.125 1.125v6.75C7.5 20.496 6.996 21 6.375 21h-2.25A1.125 1.125 0 013 19.875v-6.75zM9.75 8.625c0-.621.504-1.125 1.125-1.125h2.25c.621 0 1.125.504 1.125 1.125v11.25c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V8.625zM16.5 4.125c0-.621.504-1.125 1.125-1.125h2.25C20.496 3 21 3.504 21 4.125v15.75c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V4.125z"/></svg>
      Analytics
    </button>
    <button class="tab-btn" data-tab="audit" onclick="switchTab('audit',this)">
      <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:16px;height:16px"><path stroke-linecap="round" stroke-linejoin="round" d="M9 12h3.75M9 15h3.75M9 18h3.75m3 .75H18a2.25 2.25 0 002.25-2.25V6.108c0-1.135-.845-2.098-1.976-2.192a48.424 48.424 0 00-1.123-.08m-5.801 0c-.065.21-.1.433-.1.664 0 .414.336.75.75.75h4.5a.75.75 0 00.75-.75 2.25 2.25 0 00-.1-.664m-5.8 0A2.251 2.251 0 0113.5 2.25H15c1.012 0 1.867.668 2.15 1.586m-5.8 0c-.376.023-.75.05-1.124.08C9.095 4.01 8.25 4.973 8.25 6.108V8.25m0 0H4.875c-.621 0-1.125.504-1.125 1.125v11.25c0 .621.504 1.125 1.125 1.125h9.75c.621 0 1.125-.504 1.125-1.125V9.375c0-.621-.504-1.125-1.125-1.125H8.25zM6.75 12h.008v.008H6.75V12zm0 3h.008v.008H6.75V15zm0 3h.008v.008H6.75V18z"/></svg>
      Login Log
    </button>
  </div>

  <!-- Пользователи -->
  <div id="tab-users" class="tab-content active">
    <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:16px">
      <h2 style="font-size:18px;font-weight:700">Users <span id="online-count" class="badge badge-info" style="font-size:13px;vertical-align:middle">…</span> online</h2>
    </div>
    <div id="no-online-msg" style="display:none;color:var(--text-muted);font-size:14px;padding:16px 0">No users registered.</div>
    <table class="data-table" id="users-table">
      <thead><tr>
        <th>ID</th><th>Username</th><th>Role</th><th>Status</th><th>TOTP Secret</th><th>Created</th><th>Actions</th>
      </tr></thead>
      <tbody>
      {% for u in users %}
      {% set block_remaining = block_remaining_map.get(u.username, 0) %}
      <tr data-username="{{ u.username }}">
        <td style="color:var(--text-muted);font-size:13px">{{ u.id }}</td>
        <td><b>{{ u.username }}</b></td>
        <td>
          {% if u.is_admin %}
            <span class="badge badge-admin">Administrator</span>
          {% else %}
            <span class="badge badge-user">User</span>
          {% endif %}
        </td>
        <td>
          {% if block_remaining > 0 %}
            {% set hrs = block_remaining // 3600 %}
            {% set mins = (block_remaining % 3600) // 60 %}
            <span class="badge badge-danger" title="Blocked until {{ u.blocked_until }}">
              🔒 {% if hrs %}{{ hrs }}h {% endif %}{{ mins }}min
            </span>
          {% else %}
            <span style="display:flex;align-items:center;gap:5px">
              <span class="status-dot live"></span>
              <span style="font-size:12px;color:var(--text-muted)">active</span>
            </span>
          {% endif %}
        </td>
        <td><code>{{ u.totp_secret }}</code></td>
        <td style="font-size:13px;color:var(--text-secondary);white-space:nowrap">{{ u.created_at }}</td>
        <td style="min-width:0">
          {% if u.username != current_user %}
            <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">
              {% if u.is_admin %}
              <form method="post" action="/admin/toggle_role" style="display:inline"
                    onsubmit="return confirm('Remove admin rights from {{ u.username }}?')">
                <input type="hidden" name="username" value="{{ u.username }}">
                <input type="hidden" name="action" value="demote">
                <button type="submit" class="btn-warning btn-sm">Demote</button>
              </form>
              {% else %}
              <form method="post" action="/admin/toggle_role" style="display:inline"
                    onsubmit="return confirm('Make {{ u.username }} an administrator?')">
                <input type="hidden" name="username" value="{{ u.username }}">
                <input type="hidden" name="action" value="promote">
                <button type="submit" class="btn-success btn-sm">Promote</button>
              </form>
              {% endif %}

              {% if block_remaining > 0 %}
              <form method="post" action="/admin/unblock_user" style="display:inline">
                <input type="hidden" name="username" value="{{ u.username }}">
                <button type="submit" class="btn-ghost btn-sm">Unblock</button>
              </form>
              {% else %}
              <form method="post" action="/admin/block_user" style="display:flex;gap:4px;align-items:center">
                <input type="hidden" name="username" value="{{ u.username }}">
                <select name="minutes" style="background:var(--bg-input);color:var(--text-primary);border:1px solid var(--border);border-radius:var(--radius-sm);padding:4px 8px;font-size:12px;outline:none">
                  <option value="15">15 min</option>
                  <option value="30">30 min</option>
                  <option value="60" selected>1 hour</option>
                  <option value="180">3 hours</option>
                  <option value="720">12 hours</option>
                  <option value="1440">24 hours</option>
                  <option value="10080">7 days</option>
                </select>
                <button type="submit" class="btn-danger btn-sm"
                        onclick="return confirm('Block {{ u.username }}?')">Block</button>
              </form>
              {% endif %}

              <form method="post" action="/admin/delete_user" style="display:inline"
                    onsubmit="return confirm('Delete user {{ u.username }}?')">
                <input type="hidden" name="username" value="{{ u.username }}">
                <button type="submit" class="btn-danger btn-sm">Delete</button>
              </form>
            </div>
          {% else %}
            <span style="color:var(--text-muted);font-size:13px">— you —</span>
          {% endif %}
        </td>
      </tr>
      {% endfor %}
      </tbody>
    </table>
  </div>

  <!-- Добавить пользователя -->
  <div id="tab-add" class="tab-content">
    <h2 style="font-size:18px;font-weight:700;margin-bottom:20px">Add User</h2>
    <div class="card" style="max-width:600px">
      <form method="post" action="/admin/add_user" enctype="multipart/form-data">
        <div class="form-row" style="flex-direction:column;gap:16px">
          <div class="field" style="width:100%">
            <label style="font-size:13px;color:var(--text-secondary);margin-bottom:6px;display:block">Username</label>
            <input type="text" name="username" placeholder="username"
              style="width:100%;max-width:280px;background:var(--bg-input);color:var(--text-primary);border:1px solid var(--border);border-radius:var(--radius-md);padding:10px 14px;font-size:14px;outline:none" required>
          </div>
          <div class="field" style="width:100%">
            <label style="font-size:13px;color:var(--text-secondary);margin-bottom:6px;display:block">Password</label>
            <div style="position:relative;display:inline-block;width:100%;max-width:280px">
              <input type="password" name="password" id="admin-add-pass" placeholder="password"
                style="width:100%;background:var(--bg-input);color:var(--text-primary);border:1px solid var(--border);border-radius:var(--radius-md);padding:10px 40px 10px 14px;font-size:14px;outline:none;box-sizing:border-box" required>
              <button type="button" onclick="togglePass('admin-add-pass','eye-admin-add')" title="Show/hide password"
                style="position:absolute;right:10px;top:50%;transform:translateY(-50%);background:none;border:none;cursor:pointer;color:var(--text-muted);padding:4px;line-height:0;transition:color 0.15s">
                <svg id="eye-admin-add" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:16px;height:16px">
                  <path stroke-linecap="round" stroke-linejoin="round" d="M2.036 12.322a1.012 1.012 0 010-.639C3.423 7.51 7.36 4.5 12 4.5c4.638 0 8.573 3.007 9.963 7.178.07.207.07.431 0 .639C20.577 16.49 16.64 19.5 12 19.5c-4.638 0-8.573-3.007-9.963-7.178z"/>
                  <path stroke-linecap="round" stroke-linejoin="round" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z"/>
                </svg>
              </button>
            </div>
          </div>
          <div class="field" style="width:100%">
            <label style="font-size:13px;color:var(--text-secondary);margin-bottom:6px;display:block">Face Photo (multiple allowed)</label>
            <input type="file" name="face_photos" accept="image/*" multiple
              style="color:var(--text-primary);background:var(--bg-input);border:1px solid var(--border);padding:8px 12px;border-radius:var(--radius-md);font-size:14px;width:100%;max-width:340px">
          </div>
          <div class="field">
            <label style="display:flex;align-items:center;gap:8px;cursor:pointer;font-size:14px;color:var(--text-secondary)">
              <input type="checkbox" name="is_admin" value="1"
                style="width:16px;height:16px;accent-color:var(--accent)">
              Make administrator
            </label>
          </div>
          <div>
            <button type="submit" class="btn-primary" style="width:auto">
              <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:18px;height:18px">
                <path stroke-linecap="round" stroke-linejoin="round" d="M19 7.5v3m0 0v3m0-3h3m-3 0h-3m-2.25-4.125a3.375 3.375 0 11-6.75 0 3.375 3.375 0 016.75 0zM4 19.235v-.11a6.375 6.375 0 0112.75 0v.109A12.318 12.318 0 0110.374 21a12.318 12.318 0 01-6.374-1.766z"/>
              </svg>
              Add User
            </button>
          </div>
        </div>
      </form>
    </div>
  </div>

  <!-- Аналитика -->
  <div id="tab-analytics" class="tab-content">
    <div class="stat-grid">
      <div class="stat-card red">
        <div class="stat-card-accent"></div>
        <div class="stat-card-icon">
          <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z"/></svg>
        </div>
        <div class="stat-num">{{ analytics.stats_24h.failures or 0 }}</div>
        <div class="stat-label">Failed logins (24h)</div>
        <div class="stat-sub">Last hour: {{ analytics.stats_1h.failures or 0 }}</div>
      </div>
      <div class="stat-card green">
        <div class="stat-card-accent"></div>
        <div class="stat-card-icon">
          <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75L11.25 15 15 9.75M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
        </div>
        <div class="stat-num">{{ analytics.stats_24h.successes or 0 }}</div>
        <div class="stat-label">Successful logins (24h)</div>
        <div class="stat-sub">Last hour: {{ analytics.stats_1h.successes or 0 }}</div>
      </div>
      <div class="stat-card blue">
        <div class="stat-card-accent"></div>
        <div class="stat-card-icon">
          <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M12 21a9.004 9.004 0 008.716-6.747M12 21a9.004 9.004 0 01-8.716-6.747M12 21c2.485 0 4.5-4.03 4.5-9S14.485 3 12 3m0 18c-2.485 0-4.5-4.03-4.5-9S9.515 3 12 3m0 0a8.997 8.997 0 017.843 4.582M12 3a8.997 8.997 0 00-7.843 4.582m15.686 0A11.953 11.953 0 0112 10.5c-2.998 0-5.74-1.1-7.843-2.918m15.686 0A8.959 8.959 0 0121 12c0 .778-.099 1.533-.284 2.253m0 0A17.919 17.919 0 0112 16.5c-3.162 0-6.133-.815-8.716-2.247m0 0A9.015 9.015 0 013 12c0-1.605.42-3.113 1.157-4.418"/></svg>
        </div>
        <div class="stat-num">{{ analytics.stats_24h.unique_ips or 0 }}</div>
        <div class="stat-label">Unique IPs (24h)</div>
        <div class="stat-sub">Total events in DB: {{ analytics.total_all }}</div>
      </div>
      <div class="stat-card yellow">
        <div class="stat-card-accent"></div>
        <div class="stat-card-icon">
          <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M12 6v6h4.5m4.5 0a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
        </div>
        <div class="stat-num">{{ analytics.stats_24h.total or 0 }}</div>
        <div class="stat-label">Total attempts (24h)</div>
        {% if analytics.last_success %}
        <div class="stat-sub">Last login: {{ analytics.last_success.username }}</div>
        {% endif %}
      </div>
    </div>

    <div class="section-title">Hourly Activity (last 24h)</div>
    {% if analytics.hourly %}
    <div class="bar-wrap" id="hourly-chart">
      {% set max_val = namespace(v=1) %}
      {% for h in analytics.hourly %}
        {% if (h.failures + h.successes) > max_val.v %}{% set max_val.v = h.failures + h.successes %}{% endif %}
      {% endfor %}
      {% for h in analytics.hourly %}
      {% set f_pct = [(h.failures / max_val.v * 60)|int, 2]|max %}
      {% set s_pct = [(h.successes / max_val.v * 60)|int, 2]|max %}
      <div class="bar-col">
        <div class="bar-fail" style="height:{{ f_pct }}px" title="{{ h.failures }} failures"></div>
        <div class="bar-ok"   style="height:{{ s_pct }}px" title="{{ h.successes }} successes"></div>
        <div class="bar-label">{{ h.hour }}h</div>
      </div>
      {% endfor %}
    </div>
    <div style="font-size:12px;color:var(--text-muted);margin-top:6px;display:flex;gap:16px">
      <span><span style="display:inline-block;width:10px;height:10px;background:rgba(239,68,68,0.7);border-radius:2px;margin-right:4px"></span>failures</span>
      <span><span style="display:inline-block;width:10px;height:10px;background:rgba(16,185,129,0.7);border-radius:2px;margin-right:4px"></span>successes</span>
    </div>
    {% else %}
    <p style="color:var(--text-muted);font-size:14px">No data for the last 24 hours.</p>
    {% endif %}

    <div class="section-title">Warnings and Anomalies</div>

    {% if analytics.suspicious_ips %}
      {% for sip in analytics.suspicious_ips %}
      <div class="alert-box">
        <div class="alert-title">Suspicious IP: {{ sip.ip }}</div>
        {{ sip.fail_count }} failed attempts with no successes in 24h. Last activity: {{ sip.last_seen }}
      </div>
      {% endfor %}
    {% else %}
      <div class="alert-box ok">
        <div class="alert-title">No Suspicious IPs Detected</div>
        All IPs with failures had at least one successful login in the last 24 hours.
      </div>
    {% endif %}

    {% if analytics.new_ip_for_user %}
      {% for n in analytics.new_ip_for_user %}
      <div class="alert-box warn">
        <div class="alert-title">New IP for user «{{ n.username }}»</div>
        Successful login from a previously unseen address <b>{{ n.ip }}</b> at {{ n.created_at }}
      </div>
      {% endfor %}
    {% endif %}

    {% if analytics.stats_24h.failures > 10 %}
    <div class="alert-box">
      <div class="alert-title">High Failure Rate</div>
      {{ analytics.stats_24h.failures }} failed attempts recorded in the last 24 hours.
      Review the log for signs of brute force.
    </div>
    {% endif %}

    {% if analytics.top_fail_users %}
    <div class="section-title">Top Accounts by Failures (24h)</div>
    <div style="overflow-x:auto">
    <table class="data-table">
      <thead><tr><th>User</th><th>Failed Attempts</th><th>Status</th></tr></thead>
      <tbody>
      {% for u in analytics.top_fail_users %}
      <tr>
        <td><b>{{ u.username }}</b></td>
        <td><span class="badge badge-danger">{{ u.cnt }}</span></td>
        <td>
          {% if u.cnt >= 5 %}<span style="color:var(--danger)">High Risk</span>
          {% elif u.cnt >= 3 %}<span style="color:var(--warning)">Moderate</span>
          {% else %}<span style="color:var(--text-muted)">Normal</span>{% endif %}
        </td>
      </tr>
      {% endfor %}
      </tbody>
    </table>
    </div>
    {% endif %}

    <div class="section-title">Rate-limiter</div>
    <div class="alert-box info">
      <div class="alert-title">Bot Protection Active</div>
      Limit: no more than <b>{{ rl_limit }}</b> requests from one IP per
      <b>{{ rl_window }}</b> seconds. When exceeded — 429 Too Many Requests.
    </div>
    {% if rate_limited_ips %}
    <div style="overflow-x:auto">
    <table class="data-table">
      <thead><tr><th>IP</th><th>Requests in Window</th></tr></thead>
      <tbody>
      {% for ip_item in rate_limited_ips %}
      <tr>
        <td><code>{{ ip_item.ip }}</code></td>
        <td><span class="badge badge-danger">{{ ip_item.count }}</span></td>
      </tr>
      {% endfor %}
      </tbody>
    </table>
    </div>
    {% else %}
    <p style="color:var(--text-muted);font-size:14px;margin-top:8px">No active violations.</p>
    {% endif %}
  </div>

  <!-- Журнал -->
  <div id="tab-audit" class="tab-content">

    <!-- Просмотр по часу -->
    <div class="card" style="margin-bottom:24px;padding:20px">
      <div class="section-title" style="margin-top:0">View Events for a Specific Hour</div>
      <div style="display:flex;gap:12px;align-items:flex-end;flex-wrap:wrap">
        <div>
          <label style="font-size:12px;color:var(--text-secondary);display:block;margin-bottom:4px">Date</label>
          <input type="date" id="hour-date"
            style="background:var(--bg-input);color:var(--text-primary);border:1px solid var(--border);border-radius:var(--radius-md);padding:9px 12px;font-size:14px;outline:none;width:160px">
        </div>
        <div>
          <label style="font-size:12px;color:var(--text-secondary);display:block;margin-bottom:4px">Hour (0–23)</label>
          <select id="hour-select"
            style="background:var(--bg-input);color:var(--text-primary);border:1px solid var(--border);border-radius:var(--radius-md);padding:9px 12px;font-size:14px;outline:none;width:110px">
            {% for h in range(24) %}
            <option value="{{ '%02d'|format(h) }}">{{ '%02d'|format(h) }}:00</option>
            {% endfor %}
          </select>
        </div>
        <button class="btn-primary" style="width:auto" onclick="loadHourlyEvents()">
          <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:16px;height:16px">
            <path stroke-linecap="round" stroke-linejoin="round" d="M21 21l-5.197-5.197m0 0A7.5 7.5 0 105.196 5.196a7.5 7.5 0 0010.607 10.607z"/>
          </svg>
          Show
        </button>
      </div>
      <div id="hourly-result" style="margin-top:16px"></div>
    </div>

    <!-- Последние 50 событий -->
    <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:16px">
      <h2 style="font-size:18px;font-weight:700">
        Recent Events
        <span class="badge badge-info" style="font-size:13px;vertical-align:middle;margin-left:8px">{{ history|length }}</span>
      </h2>
    </div>
    {% if history %}
    <div style="overflow-x:auto">
    <table class="data-table">
      <thead><tr>
        <th>#</th><th>Time</th><th>User</th><th>IP Address</th>
        <th>Stage</th><th>Result</th><th>User-Agent</th>
      </tr></thead>
      <tbody>
      {% for h in history %}
      <tr>
        <td style="color:var(--text-muted);font-size:12px">{{ h.id }}</td>
        <td style="white-space:nowrap;font-size:13px;color:var(--text-secondary)">{{ h.created_at }}</td>
        <td><b>{{ h.username }}</b></td>
        <td><code>{{ h.ip }}</code></td>
        <td><span class="badge badge-stage">{{ h.stage }}</span></td>
        <td>
          {% if h.success %}
            <span class="badge badge-success">success</span>
          {% else %}
            <span class="badge badge-danger">failure</span>
          {% endif %}
        </td>
        <td class="ua-cell" title="{{ h.user_agent }}">{{ h.user_agent }}</td>
      </tr>
      {% endfor %}
      </tbody>
    </table>
    </div>
    {% else %}
      <p style="color:var(--text-muted)">No records yet.</p>
    {% endif %}
  </div>

</div>

<script>
function switchTab(name, btn) {
  document.querySelectorAll('.tab-content').forEach(function(el){ el.classList.remove('active'); });
  document.querySelectorAll('.tab-btn').forEach(function(el){ el.classList.remove('active'); });
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
  window.location.hash = name;
}
var _hash = window.location.hash.replace('#','');
if (_hash) {
  var targetBtn = document.querySelector('.tab-btn[data-tab="' + _hash + '"]');
  if (targetBtn) { switchTab(_hash, targetBtn); }
}

// Устанавливаем сегодняшнюю дату в picker по умолчанию
(function(){
  var d = document.getElementById('hour-date');
  if(d){ var now = new Date(); d.value = now.toISOString().slice(0,10); }
  var s = document.getElementById('hour-select');
  if(s){ s.value = String(new Date().getHours()).padStart(2,'0'); }
})();

function togglePass(inputId, iconId) {
  var inp = document.getElementById(inputId);
  var ico = document.getElementById(iconId);
  if (inp.type === 'password') {
    inp.type = 'text';
    ico.innerHTML = '<path stroke-linecap="round" stroke-linejoin="round" d="M2.036 12.322a1.012 1.012 0 010-.639C3.423 7.51 7.36 4.5 12 4.5c4.638 0 8.573 3.007 9.963 7.178.07.207.07.431 0 .639C20.577 16.49 16.64 19.5 12 19.5c-4.638 0-8.573-3.007-9.963-7.178z"/><path stroke-linecap="round" stroke-linejoin="round" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z"/>';
  } else {
    inp.type = 'password';
    ico.innerHTML = '<path stroke-linecap="round" stroke-linejoin="round" d="M3.98 8.223A10.477 10.477 0 001.934 12C3.226 16.338 7.244 19.5 12 19.5c.993 0 1.953-.138 2.863-.395M6.228 6.228A10.45 10.45 0 0112 4.5c4.756 0 8.773 3.162 10.065 7.498a10.523 10.523 0 01-4.293 5.774M6.228 6.228L3 3m3.228 3.228l3.65 3.65m7.894 7.894L21 21m-3.228-3.228l-3.65-3.65m0 0a3 3 0 10-4.243-4.243m4.242 4.242L9.88 9.88"/>';
  }
}

function loadHourlyEvents() {
  var date = document.getElementById('hour-date').value;
  var hour = document.getElementById('hour-select').value;
  var res  = document.getElementById('hourly-result');
  if(!date){ res.innerHTML='<p style="color:var(--warning)">Select a date</p>'; return; }
  res.innerHTML = '<div class="skeleton skeleton-card" style="height:60px"></div>';
  fetch('/admin/hourly_events?date='+encodeURIComponent(date)+'&hour='+encodeURIComponent(hour))
    .then(function(r){ return r.json(); })
    .then(function(data){
      if(!data.length){
        res.innerHTML='<p style="color:var(--text-muted);font-size:14px">No events for '+date+' '+hour+':xx.</p>';
        return;
      }
      var stageColors = {password:'badge-info', totp:'badge-stage', face:'badge-warning'};
      var html = '<div style="overflow-x:auto"><p style="font-size:13px;color:var(--text-muted);margin-bottom:8px">'+data.length+' events for '+date+' '+hour+':00–'+hour+':59</p>';
      html += '<table class="data-table"><thead><tr><th>#</th><th>Time</th><th>User</th><th>IP</th><th>Stage</th><th>Result</th><th>User-Agent</th></tr></thead><tbody>';
      data.forEach(function(e){
        var sc = e.success ? '<span class="badge badge-success">success</span>' : '<span class="badge badge-danger">failure</span>';
        var stage = '<span class="badge badge-stage">'+e.stage+'</span>';
        var ua = (e.user_agent||'').substring(0,60)+(e.user_agent&&e.user_agent.length>60?'…':'');
        html += '<tr><td style="color:var(--text-muted);font-size:12px">'+e.id+'</td>'
              + '<td style="white-space:nowrap;font-size:13px;color:var(--text-secondary)">'+e.created_at+'</td>'
              + '<td><b>'+e.username+'</b></td>'
              + '<td><code>'+e.ip+'</code></td>'
              + '<td>'+stage+'</td><td>'+sc+'</td>'
              + '<td style="font-size:12px;color:var(--text-muted);max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="'+e.user_agent+'">'+ua+'</td>'
              + '</tr>';
      });
      html += '</tbody></table></div>';
      res.innerHTML = html;
    })
    .catch(function(){ res.innerHTML='<p style="color:var(--danger)">Error loading data</p>'; });
}

// ── Heartbeat: сообщаем серверу что admin онлайн ──
(function(){
  function heartbeat(){ fetch('/api/heartbeat',{method:'POST'}); }
  heartbeat();
  setInterval(heartbeat, 5000);
})();

// ── Online users polling: обновляем статусы каждые 5 секунд ──
function refreshOnlineUsers(){
  fetch('/api/online_users')
    .then(function(r){ return r.json(); })
    .then(function(data){
      var online = data.online || [];
      var rows = document.querySelectorAll('#users-table tbody tr[data-username]');
      var onlineCount = 0;
      rows.forEach(function(row){
        row.style.display = '';
        var uname = row.getAttribute('data-username');
        var isOnline = online.indexOf(uname) !== -1;
        if(isOnline) onlineCount++;
        var cell = row.cells[3];
        if(cell && !cell.querySelector('.badge-danger')){
          if(isOnline){
            cell.innerHTML = '<span style="display:flex;align-items:center;gap:5px">'
              + '<span class="status-dot live"></span>'
              + '<span style="font-size:12px;color:var(--text-muted)">online</span>'
              + '</span>';
          } else {
            cell.innerHTML = '<span style="display:flex;align-items:center;gap:5px">'
              + '<span class="status-dot" style="background:var(--text-muted)"></span>'
              + '<span style="font-size:12px;color:var(--text-muted)">offline</span>'
              + '</span>';
          }
        }
      });
      document.getElementById('online-count').textContent = onlineCount;
      var noMsg = document.getElementById('no-online-msg');
      var table = document.getElementById('users-table');
      if(rows.length === 0){
        noMsg.style.display = '';
        table.style.display = 'none';
      } else {
        noMsg.style.display = 'none';
        table.style.display = '';
      }
    })
    .catch(function(){});
}
refreshOnlineUsers();
setInterval(refreshOnlineUsers, 5000);
</script>
</body>
</html>'''


# ────────────────────────────────────────────────
#  Шаблоны регистрации
# ────────────────────────────────────────────────

REGISTER_FORM = '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Registration — Gate</title>
  <link rel="stylesheet" href="/static/css/main.css">
</head>
<body>
<div class="page-center">
  <div class="container">

    <div class="brand">
      <div class="brand-icon">
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
          <path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.623 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z"/>
        </svg>
      </div>
      <div>
        <div class="brand-name">Gate</div>
        <div class="brand-tagline">Multi-Factor Authentication</div>
      </div>
    </div>

    <!-- Stepper -->
    <div class="stepper">
      <div class="step-item active">
        <div class="step-circle">1</div>
        <div class="step-label">Account</div>
      </div>
      <div class="step-item">
        <div class="step-circle">2</div>
        <div class="step-label">Biometrics</div>
      </div>
      <div class="step-item">
        <div class="step-circle">3</div>
        <div class="step-label">TOTP</div>
      </div>
      <div class="step-item">
        <div class="step-circle">4</div>
        <div class="step-label">Done</div>
      </div>
    </div>

    <div class="page-title">Create an Account</div>
    <div class="page-subtitle">Step 1 of 4 — login credentials</div>

    {% if error %}
    <div class="alert alert-error">
      <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
        <path stroke-linecap="round" stroke-linejoin="round" d="M12 9v3.75m9-.75a9 9 0 11-18 0 9 9 0 0118 0zm-9 3.75h.008v.008H12v-.008z"/>
      </svg>
      {{ error }}
    </div>
    {% endif %}

    <form method="post" class="step-content">
      <div class="input-wrap">
        <svg class="input-icon" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
          <path stroke-linecap="round" stroke-linejoin="round" d="M15.75 6a3.75 3.75 0 11-7.5 0 3.75 3.75 0 017.5 0zM4.501 20.118a7.5 7.5 0 0114.998 0A17.933 17.933 0 0112 21.75c-2.676 0-5.216-.584-7.499-1.632z"/>
        </svg>
        <input class="input-field" type="text" name="username" id="r-login" placeholder=" " minlength="3" autocomplete="username" required>
        <label class="input-label" for="r-login">Username (min. 3 characters)</label>
      </div>

      <div class="input-wrap" style="position:relative">
        <svg class="input-icon" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
          <path stroke-linecap="round" stroke-linejoin="round" d="M16.5 10.5V6.75a4.5 4.5 0 10-9 0v3.75m-.75 11.25h10.5a2.25 2.25 0 002.25-2.25v-6.75a2.25 2.25 0 00-2.25-2.25H6.75a2.25 2.25 0 00-2.25 2.25v6.75a2.25 2.25 0 002.25 2.25z"/>
        </svg>
        <input class="input-field" type="password" name="password" id="r-pass" placeholder=" " minlength="6" autocomplete="new-password" required oninput="checkPassReqs(this.value)" style="padding-right:44px">
        <label class="input-label" for="r-pass">Password</label>
        <button type="button" onclick="togglePass('r-pass','eye-reg1')" title="Show/hide password"
          style="position:absolute;right:10px;top:50%;transform:translateY(-50%);background:none;border:none;cursor:pointer;color:var(--text-muted);padding:4px;line-height:0;transition:color 0.15s">
          <svg id="eye-reg1" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:18px;height:18px">
            <path stroke-linecap="round" stroke-linejoin="round" d="M3.98 8.223A10.477 10.477 0 001.934 12C3.226 16.338 7.244 19.5 12 19.5c.993 0 1.953-.138 2.863-.395M6.228 6.228A10.45 10.45 0 0112 4.5c4.756 0 8.773 3.162 10.065 7.498a10.523 10.523 0 01-4.293 5.774M6.228 6.228L3 3m3.228 3.228l3.65 3.65m7.894 7.894L21 21m-3.228-3.228l-3.65-3.65m0 0a3 3 0 10-4.243-4.243m4.242 4.242L9.88 9.88"/>
          </svg>
        </button>
      </div>

      <div id="pass-reqs" style="margin:-8px 0 12px 0;padding:10px 14px;background:var(--bg-secondary,#f4f6fa);border-radius:8px;font-size:13px;line-height:1.8;display:none">
        <span id="req-len"  class="req">&#x25CB; Min. 6 characters</span><br>
        <span id="req-upper" class="req">&#x25CB; At least 1 uppercase letter</span><br>
        <span id="req-digit" class="req">&#x25CB; At least 1 digit</span><br>
        <span id="req-spec"  class="req">&#x25CB; At least 1 special character (!@#$%^&amp;* etc.)</span>
      </div>

      <div class="input-wrap" style="position:relative">
        <svg class="input-icon" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
          <path stroke-linecap="round" stroke-linejoin="round" d="M16.5 10.5V6.75a4.5 4.5 0 10-9 0v3.75m-.75 11.25h10.5a2.25 2.25 0 002.25-2.25v-6.75a2.25 2.25 0 00-2.25-2.25H6.75a2.25 2.25 0 00-2.25 2.25v6.75a2.25 2.25 0 002.25 2.25z"/>
        </svg>
        <input class="input-field" type="password" name="password2" id="r-pass2" placeholder=" " minlength="6" autocomplete="new-password" required style="padding-right:44px">
        <label class="input-label" for="r-pass2">Repeat password</label>
        <button type="button" onclick="togglePass('r-pass2','eye-reg2')" title="Show/hide password"
          style="position:absolute;right:10px;top:50%;transform:translateY(-50%);background:none;border:none;cursor:pointer;color:var(--text-muted);padding:4px;line-height:0;transition:color 0.15s">
          <svg id="eye-reg2" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:18px;height:18px">
            <path stroke-linecap="round" stroke-linejoin="round" d="M3.98 8.223A10.477 10.477 0 001.934 12C3.226 16.338 7.244 19.5 12 19.5c.993 0 1.953-.138 2.863-.395M6.228 6.228A10.45 10.45 0 0112 4.5c4.756 0 8.773 3.162 10.065 7.498a10.523 10.523 0 01-4.293 5.774M6.228 6.228L3 3m3.228 3.228l3.65 3.65m7.894 7.894L21 21m-3.228-3.228l-3.65-3.65m0 0a3 3 0 10-4.243-4.243m4.242 4.242L9.88 9.88"/>
          </svg>
        </button>
      </div>

      <button type="submit" class="btn-primary" style="margin-top:8px">
        Next
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:18px;height:18px">
          <path stroke-linecap="round" stroke-linejoin="round" d="M13.5 4.5L21 12m0 0l-7.5 7.5M21 12H3"/>
        </svg>
      </button>
    </form>

    <p style="margin-top:24px;text-align:center;font-size:14px;color:var(--text-muted)">
      Already have an account? <a href="/">Sign In</a>
    </p>

  </div>
</div>
<style>
  .req { color: var(--text-muted, #888); transition: color .2s; }
  .req.ok { color: #22c55e; }
</style>
<script>
function togglePass(inputId, iconId) {
  var inp = document.getElementById(inputId);
  var ico = document.getElementById(iconId);
  if (inp.type === 'password') {
    inp.type = 'text';
    ico.innerHTML = '<path stroke-linecap="round" stroke-linejoin="round" d="M2.036 12.322a1.012 1.012 0 010-.639C3.423 7.51 7.36 4.5 12 4.5c4.638 0 8.573 3.007 9.963 7.178.07.207.07.431 0 .639C20.577 16.49 16.64 19.5 12 19.5c-4.638 0-8.573-3.007-9.963-7.178z"/><path stroke-linecap="round" stroke-linejoin="round" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z"/>';
  } else {
    inp.type = 'password';
    ico.innerHTML = '<path stroke-linecap="round" stroke-linejoin="round" d="M3.98 8.223A10.477 10.477 0 001.934 12C3.226 16.338 7.244 19.5 12 19.5c.993 0 1.953-.138 2.863-.395M6.228 6.228A10.45 10.45 0 0112 4.5c4.756 0 8.773 3.162 10.065 7.498a10.523 10.523 0 01-4.293 5.774M6.228 6.228L3 3m3.228 3.228l3.65 3.65m7.894 7.894L21 21m-3.228-3.228l-3.65-3.65m0 0a3 3 0 10-4.243-4.243m4.242 4.242L9.88 9.88"/>';
  }
}
function checkPassReqs(val) {
  var box = document.getElementById('pass-reqs');
  box.style.display = val.length ? 'block' : 'none';
  setReq('req-len',   val.length >= 6);
  setReq('req-upper', /[A-Z]/.test(val));
  setReq('req-digit', /[0-9]/.test(val));
  setReq('req-spec',  /[!@#$%^&*()\-_=+\[\]{};:'",.<>/?\\|`~]/.test(val));
}
function setReq(id, ok) {
  var el = document.getElementById(id);
  el.className = 'req' + (ok ? ' ok' : '');
  el.innerHTML = (ok ? '&#x2713; ' : '&#x25CB; ') + el.innerHTML.replace(/^[^\s]+\s/, '');
}
</script>
</body>
</html>'''

REGISTER_BIOMETRY_FORM = '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Biometrics — Gate</title>
  <link rel="stylesheet" href="/static/css/main.css">
</head>
<body>
<div class="page-center">
  <div class="container">

    <div class="brand">
      <div class="brand-icon">
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
          <path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.623 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z"/>
        </svg>
      </div>
      <div>
        <div class="brand-name">Gate</div>
        <div class="brand-tagline">Multi-Factor Authentication</div>
      </div>
    </div>

    <div class="stepper">
      <div class="step-item done">
        <div class="step-circle">
          <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="3" style="width:14px;height:14px"><path stroke-linecap="round" stroke-linejoin="round" d="M4.5 12.75l6 6 9-13.5"/></svg>
        </div>
        <div class="step-label">Account</div>
      </div>
      <div class="step-item active">
        <div class="step-circle">2</div>
        <div class="step-label">Biometrics</div>
      </div>
      <div class="step-item">
        <div class="step-circle">3</div>
        <div class="step-label">TOTP</div>
      </div>
      <div class="step-item">
        <div class="step-circle">4</div>
        <div class="step-label">Done</div>
      </div>
    </div>

    <div class="page-title">Face Capture</div>
    <div class="page-subtitle">Step 2 of 4 — take 3 photos from different angles</div>

    <div class="camera-wrap">
      <div class="camera-ring">
        <div class="camera-ring-border" id="ring-border"></div>
        <video class="camera-video" id="video" autoplay playsinline muted></video>
      </div>
      <div class="challenge-box" id="challenge-box"></div>
      <div class="progress-text" id="progress"></div>
      <div class="camera-status-text" id="status">Starting camera...</div>
    </div>

    <div id="result"></div>

    <button id="captureBtn" class="btn-primary" onclick="startCapture()" disabled>
      <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:18px;height:18px">
        <path stroke-linecap="round" stroke-linejoin="round" d="M6.827 6.175A2.31 2.31 0 015.186 7.23c-.38.054-.757.112-1.134.175C2.999 7.58 2.25 8.507 2.25 9.574V18a2.25 2.25 0 002.25 2.25h15A2.25 2.25 0 0021.75 18V9.574c0-1.067-.75-1.994-1.802-2.169a47.865 47.865 0 00-1.134-.175 2.31 2.31 0 01-1.64-1.055l-.822-1.316a2.192 2.192 0 00-1.736-1.039 48.774 48.774 0 00-5.232 0 2.192 2.192 0 00-1.736 1.039l-.821 1.316z"/>
        <path stroke-linecap="round" stroke-linejoin="round" d="M16.5 12.75a4.5 4.5 0 11-9 0 4.5 4.5 0 019 0zM18.75 10.5h.008v.008h-.008V10.5z"/>
      </svg>
      Start Capture
    </button>

  </div>
</div>
<script>
var v  = document.getElementById('video');
var s  = document.getElementById('status');
var r  = document.getElementById('result');
var b  = document.getElementById('captureBtn');
var cb = document.getElementById('challenge-box');
var pr = document.getElementById('progress');
var rb = document.getElementById('ring-border');
var POSES = ['Look straight at the camera','Slightly turn your head left','Slightly turn your head right'];

function setRing(state){ rb.className = 'camera-ring-border' + (state ? ' '+state : ''); }
function setStatus(text, cls){ s.textContent = text; s.className = 'camera-status-text' + (cls ? ' '+cls : ''); }

function startCamera(){
  if(!navigator.mediaDevices||!navigator.mediaDevices.getUserMedia){
    setStatus('Browser does not support camera','err'); return;
  }
  navigator.mediaDevices.getUserMedia({video:{width:640,height:480},audio:false})
    .then(function(stream){
      v.srcObject=stream;
      v.onloadedmetadata=function(){ setStatus('Camera ready — click Start Capture','active'); b.disabled=false; };
    })
    .catch(function(err){
      var m='Error: '+err.name;
      if(err.name==='NotAllowedError') m='No camera access.';
      if(err.name==='NotFoundError')   m='Camera not found.';
      if(err.name==='NotReadableError') m='Camera is in use by another application.';
      setStatus(m,'err');
    });
}
startCamera();

function grabFrame(){
  var c=document.createElement('canvas');
  c.width=v.videoWidth||640; c.height=v.videoHeight||480;
  c.getContext('2d').drawImage(v,0,0,c.width,c.height);
  return c.toDataURL('image/jpeg',0.92);
}
function delay(ms){ return new Promise(function(res){ setTimeout(res,ms); }); }

async function startCapture(){
  b.disabled=true; r.innerHTML='';
  var frames=[];
  for(var i=0;i<POSES.length;i++){
    cb.style.display='block'; cb.textContent=POSES[i];
    pr.textContent='Photo '+(i+1)+' of '+POSES.length;
    setStatus('Hold the pose...','active');
    setRing('scanning');
    await delay(1800);
    frames.push(grabFrame());
    cb.style.display='none';
    await delay(300);
  }
  pr.textContent=''; setStatus('Processing...','active');
  r.innerHTML='';
  fetch('/register/capture_face',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({frames:frames})})
  .then(function(res){ return res.json(); })
  .then(function(data){
    if(data.success){
      setRing('success');
      setStatus('Face saved!','ok');
      r.innerHTML='<div class="result-block success-result">Biometrics successfully recorded</div>';
      setTimeout(function(){ location.href='/register/totp'; },1200);
    } else {
      setRing('error');
      setStatus('Try again','err');
      r.innerHTML='<div class="result-block danger-result">'+(data.message||'Error')+'</div>';
      b.disabled=false;
    }
  })
  .catch(function(){ setRing('error'); r.innerHTML='<div class="result-block danger-result">Network error</div>'; b.disabled=false; });
}
</script>
</body>
</html>'''

REGISTER_TOTP_FORM = '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>TOTP Setup — Gate</title>
  <link rel="stylesheet" href="/static/css/main.css">
</head>
<body>
<div class="page-center">
  <div class="container">

    <div class="brand">
      <div class="brand-icon">
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
          <path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.623 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z"/>
        </svg>
      </div>
      <div>
        <div class="brand-name">Gate</div>
        <div class="brand-tagline">Multi-Factor Authentication</div>
      </div>
    </div>

    <div class="stepper">
      <div class="step-item done">
        <div class="step-circle">
          <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="3" style="width:14px;height:14px"><path stroke-linecap="round" stroke-linejoin="round" d="M4.5 12.75l6 6 9-13.5"/></svg>
        </div>
        <div class="step-label">Account</div>
      </div>
      <div class="step-item done">
        <div class="step-circle">
          <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="3" style="width:14px;height:14px"><path stroke-linecap="round" stroke-linejoin="round" d="M4.5 12.75l6 6 9-13.5"/></svg>
        </div>
        <div class="step-label">Biometrics</div>
      </div>
      <div class="step-item active">
        <div class="step-circle">3</div>
        <div class="step-label">TOTP</div>
      </div>
      <div class="step-item">
        <div class="step-circle">4</div>
        <div class="step-label">Done</div>
      </div>
    </div>

    <div class="page-title">Authenticator Setup</div>
    <div class="page-subtitle">Step 3 of 4 — link your 2FA app</div>

    <ol class="setup-steps">
      <li>Install Google Authenticator, Authy, or another TOTP app</li>
      <li>Press «+» and scan the QR code below</li>
      <li>Enter the 6-digit code from the app to confirm</li>
    </ol>

    <div style="text-align:center;margin:20px 0">
      <div class="qr-box">
        <img src="data:image/png;base64,{{ qr_b64 }}" width="200" height="200" alt="QR code">
      </div>
      <div style="margin-top:14px;font-size:13px;color:var(--text-muted)">Secret for manual entry:</div>
      <div class="secret-box">{{ totp_secret }}</div>
    </div>

    {% if error %}
    <div class="alert alert-error">
      <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
        <path stroke-linecap="round" stroke-linejoin="round" d="M12 9v3.75m9-.75a9 9 0 11-18 0 9 9 0 0118 0zm-9 3.75h.008v.008H12v-.008z"/>
      </svg>
      {{ error }}
    </div>
    {% endif %}

    <form method="post">
      <input type="hidden" name="totp_code" id="totp-hidden-reg">
      <div class="pin-row" id="pin-row-reg">
        <input class="pin-cell" type="text" maxlength="1" inputmode="numeric" pattern="[0-9]" autocomplete="one-time-code">
        <input class="pin-cell" type="text" maxlength="1" inputmode="numeric" pattern="[0-9]">
        <input class="pin-cell" type="text" maxlength="1" inputmode="numeric" pattern="[0-9]">
        <input class="pin-cell" type="text" maxlength="1" inputmode="numeric" pattern="[0-9]">
        <input class="pin-cell" type="text" maxlength="1" inputmode="numeric" pattern="[0-9]">
        <input class="pin-cell" type="text" maxlength="1" inputmode="numeric" pattern="[0-9]">
      </div>
      <button type="submit" class="btn-primary" style="margin-top:20px">
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="width:18px;height:18px">
          <path stroke-linecap="round" stroke-linejoin="round" d="M4.5 12.75l6 6 9-13.5"/>
        </svg>
        Confirm and complete registration
      </button>
    </form>

  </div>
</div>
<script>
(function(){
  var cells  = document.querySelectorAll('#pin-row-reg .pin-cell');
  var hidden = document.getElementById('totp-hidden-reg');
  var form   = hidden.closest('form');
  {% if error %}
  cells.forEach(function(c){ c.classList.add('error-state'); c.value=''; });
  setTimeout(function(){ cells.forEach(function(c){ c.classList.remove('error-state'); }); }, 600);
  {% endif %}
  cells.forEach(function(cell, i){
    cell.addEventListener('input', function(){
      var v = cell.value.replace(/\\D/g,'');
      cell.value = v.slice(-1);
      if(v && i < cells.length-1) cells[i+1].focus();
      cell.classList.toggle('filled', !!cell.value);
      updateHidden();
    });
    cell.addEventListener('keydown', function(e){
      if(e.key==='Backspace' && !cell.value && i>0){ cells[i-1].focus(); cells[i-1].value=''; cells[i-1].classList.remove('filled'); updateHidden(); }
      if(e.key==='ArrowLeft'  && i>0) cells[i-1].focus();
      if(e.key==='ArrowRight' && i<cells.length-1) cells[i+1].focus();
    });
    cell.addEventListener('paste', function(e){
      var txt = (e.clipboardData||window.clipboardData).getData('text').replace(/\\D/g,'');
      if(txt.length===6){ cells.forEach(function(c,j){ c.value=txt[j]||''; c.classList.toggle('filled',!!c.value); }); updateHidden(); e.preventDefault(); }
    });
  });
  function updateHidden(){ hidden.value = Array.from(cells).map(function(c){ return c.value; }).join(''); }
  if(cells[0]) cells[0].focus();
})();
</script>
</body>
</html>'''


# ────────────────────────────────────────────────
#  Маршруты — аутентификация
# ────────────────────────────────────────────────

@app.route('/', methods=['GET', 'POST'])
def login():
    ip = request.remote_addr

    # ── Rate-limiter ────────────────────────────────
    if is_rate_limited(ip):
        logger.warning(f'[RATE-LIMIT] Отклонён запрос к /login от {ip}')
        return jsonify(error='Too many requests. Please wait.'), 429

    blocked, until = is_ip_blocked(ip)
    if blocked:
        return render_template_string(LOGIN_FORM, block_end=until)

    if request.method == 'POST':
        username = request.form.get('login', '').strip()
        password = request.form.get('password', '')
        user = get_user(username)

        if user and check_password_hash(user['password'], password):
            # Проверка блокировки администратором
            remaining = get_user_block_remaining(user)
            if remaining > 0:
                hrs, rem = divmod(remaining, 3600)
                mins, secs = divmod(rem, 60)
                time_str = f"{hrs}h {mins}min" if hrs else f"{mins}min {secs}sec"
                log_login(username, stage='password', success=False)
                return render_template_string(LOGIN_FORM,
                    error=f'Account blocked by administrator. Remaining: {time_str}')
            clear_attempts(ip)
            session['pending_user'] = username
            log_login(username, stage='password', success=True)   # ✔ АУДИТ
            logger.info(f'[LOGIN OK] {username} {ip}')
            return redirect(url_for('totp_verify'))

        # Пишем в журнал провальную попытку; если логин не найден — пишем как есть
        log_login(username or 'unknown', stage='password', success=False)  # ✔ АУДИТ
        register_failed_attempt(ip)
        logger.warning(f'[LOGIN FAIL] user={username} ip={ip}')

        blocked, until = is_ip_blocked(ip)
        if blocked:
            return render_template_string(LOGIN_FORM, block_end=until,
                error=f'Exceeded {MAX_ATTEMPTS} attempts. Blocked for {BLOCK_TIME_SECONDS} sec.')

        remaining = MAX_ATTEMPTS - FAILED_ATTEMPTS.get(ip, {'count': 0})['count']
        return render_template_string(LOGIN_FORM,
            error=f'Invalid username or password. Attempts remaining: {remaining}')

    return render_template_string(LOGIN_FORM)


@app.route('/totp', methods=['GET', 'POST'])
def totp_verify():
    if 'pending_user' not in session:
        return redirect(url_for('login'))

    ip = request.remote_addr

    # ── Rate-limiter ────────────────────────────────
    if is_rate_limited(ip):
        logger.warning(f'[RATE-LIMIT] Отклонён запрос к /totp от {ip}')
        return jsonify(error='Too many requests. Please wait.'), 429

    blocked, until = is_ip_blocked(ip)
    if blocked:
        return render_template_string(TOTP_FORM, block_end=until)

    username = session['pending_user']
    user = get_user(username)
    if not user:
        return redirect(url_for('login'))

    if request.method == 'POST':
        code = request.form.get('totp_code', '').strip()
        totp = pyotp.TOTP(user['totp_secret'])

        if totp.verify(code, valid_window=1):
            if _totp_already_used(username, code):
                log_login(username, stage='totp', success=False)
                logger.warning(f'[TOTP REPLAY] {username} {ip} код уже использован')
                return render_template_string(TOTP_FORM,
                    error='This code has already been used. Please wait for a new code.')
            _mark_totp_used(username, code)
            clear_attempts(ip)
            session['biometry_user'] = username
            session.pop('pending_user')
            log_login(username, stage='totp', success=True)   # ✔ АУДИТ
            logger.info(f'[TOTP OK] {username} {ip}')
            return redirect(url_for('biometry'))

        log_login(username, stage='totp', success=False)       # ✔ АУДИТ
        register_failed_attempt(ip)
        logger.warning(f'[TOTP FAIL] {username} {ip}')

        blocked, until = is_ip_blocked(ip)
        if blocked:
            return render_template_string(TOTP_FORM, block_end=until,
                error=f'Exceeded {MAX_ATTEMPTS} attempts. Blocked for {BLOCK_TIME_SECONDS} sec.')

        remaining = MAX_ATTEMPTS - FAILED_ATTEMPTS.get(ip, {'count': 0})['count']
        return render_template_string(TOTP_FORM,
            error=f'Invalid code. Attempts remaining: {remaining}')

    return render_template_string(TOTP_FORM)


@app.route('/biometry')
def biometry():
    if 'biometry_user' not in session:
        return redirect(url_for('login'))
    session.setdefault('face_session_id', uuid.uuid4().hex)
    return render_template_string(BIOMETRY_FORM, username=session['biometry_user'])


@app.route('/verify_face', methods=['POST'])
def verify_face():
    if 'biometry_user' not in session:
        return jsonify(success=False, message='Session expired')

    username = session['biometry_user']
    ip = request.remote_addr

    # ── Rate-limiter ────────────────────────────────
    if is_rate_limited(ip):
        logger.warning(f'[RATE-LIMIT] Отклонён запрос к /verify_face от {ip}')
        return jsonify(success=False, message='Too many requests. Please wait.'), 429

    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify(success=False, message='No data')

        frames_raw = data.get('frames') or ([data['image']] if 'image' in data else [])
        if len(frames_raw) < 2:
            return jsonify(success=False, message='Not enough frames')

        frames_bgr = []
        for i, fd in enumerate(frames_raw):
            b64 = fd.split(',', 1)[-1] if ',' in fd else fd
            try:
                arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    frames_bgr.append(img)
            except Exception as e:
                logger.warning(f'[FACE] Кадр {i}: {e}')

        if len(frames_bgr) < 2:
            return jsonify(success=False, message='Failed to decode frames')

        LIVENESS_MIN_DIFF = 5.0
        LIVENESS_MAX_DIFF = 200.0

        h, w = frames_bgr[0].shape[:2]
        cy, cx = h // 2, w // 2
        zone = (slice(cy - h//4, cy + h//4), slice(cx - w//4, cx + w//4))

        diffs, embeddings_seq, kps_seq, bboxes_seq = [], [], [], []
        for i in range(len(frames_bgr)):
            if i > 0:
                g1 = cv2.cvtColor(frames_bgr[i-1], cv2.COLOR_BGR2GRAY)[zone].astype(float)
                g2 = cv2.cvtColor(frames_bgr[i],   cv2.COLOR_BGR2GRAY)[zone].astype(float)
                diffs.append(float(np.mean(np.abs(g1 - g2))))
            emb, kps, bbox = get_face_full(frames_bgr[i])
            if emb is not None:
                embeddings_seq.append(emb)
                kps_seq.append(kps)
                bboxes_seq.append(bbox)

        avg_diff = float(np.mean(diffs)) if diffs else 0.0
        logger.info(f'[LIVENESS] avg_diff={avg_diff:.2f} кадров={len(frames_bgr)} ip={ip}')

        if avg_diff < LIVENESS_MIN_DIFF:
            log_login(username, stage='face', success=False)   # ✔ АУДИТ
            return jsonify(success=False, message='Static image detected. Perform the task.')
        if avg_diff > LIVENESS_MAX_DIFF:
            log_login(username, stage='face', success=False)   # ✔ АУДИТ
            return jsonify(success=False, message='Movement too sharp. Move slowly.')

        if len(embeddings_seq) >= 2:
            stability = embedding_stability(embeddings_seq)
            logger.info(f'[ANTI-SPOOF] stability={stability:.4f}')
            if stability > 0.985:
                log_login(username, stage='face', success=False)   # ✔ АУДИТ
                return jsonify(success=False, message='Video recording or static photo detected.')

        texture = texture_variance(frames_bgr[len(frames_bgr)//2])
        logger.info(f'[ANTI-SPOOF] texture={texture:.2f}')
        if texture < 300:
            log_login(username, stage='face', success=False)   # ✔ АУДИТ
            return jsonify(success=False, message='Flat image detected.')

        blink_detected = detect_blink(kps_seq, frames_bgr)
        logger.info(f'[ANTI-SPOOF] blink={blink_detected}')
        if not blink_detected:
            log_login(username, stage='face', success=False)   # ✔ АУДИТ
            return jsonify(success=False, message='Blink not detected. Blink and try again.')

        # ── MiniFASNetV2: проверка на живое лицо ─────────────────────────────
        if bboxes_seq:
            mid = len(bboxes_seq) // 2
            is_real, spoof_score = antispoof_score(frames_bgr[mid], bboxes_seq[mid])
            if is_real is not None:
                logger.info(f'[ANTISPOOF] MiniFASNetV2 score={spoof_score:.3f} real={is_real} ip={ip}')
                if not is_real:
                    log_login(username, stage='face', success=False)
                    return jsonify(success=False,
                        message=f'Spoofing detected (MiniFASNetV2 score={spoof_score:.2f}). Use your live face.')

        live_emb = None
        for frame in [frames_bgr[len(frames_bgr)//2], frames_bgr[0], frames_bgr[-1]]:
            live_emb = get_embedding(frame)
            if live_emb is not None:
                break

        if live_emb is None:
            log_login(username, stage='face', success=False)   # ✔ АУДИТ
            return jsonify(success=False, message='Face not detected. Look straight at the camera.')

        global FACE_DATA
        if not FACE_DATA['embeddings']:
            FACE_DATA = encode_known_faces(force_reload=True)

        user_embs = [e for e, n in zip(FACE_DATA['embeddings'], FACE_DATA['names']) if n == username]
        if not user_embs:
            log_login(username, stage='face', success=False)   # ✔ АУДИТ
            return jsonify(success=False, message=f'No reference photos for {username}. Contact the administrator.')

        similarities = [cosine_sim(live_emb, e) for e in user_embs]
        max_sim = max(similarities)
        logger.info(f'[FACE] {username} max_sim={max_sim:.4f} порог={FACE_THRESHOLD} ip={ip}')

        if max_sim >= FACE_THRESHOLD:
            session['username'] = username
            session.pop('face_session_id', None)
            log_login(username, stage='face', success=True)    # ✔ АУДИТ
            logger.info(f'[FACE SUCCESS] {username} sim={max_sim:.4f} ip={ip}')
            return jsonify(success=True, confidence=round(max_sim * 100, 1))
        else:
            log_login(username, stage='face', success=False)   # ✔ АУДИТ
            return jsonify(success=False, message=f'Face did not match (similarity {max_sim:.2f}, threshold {FACE_THRESHOLD})')

    except Exception:
        logger.exception(f'[FACE CRITICAL] {username} {ip}')
        log_login(username, stage='face', success=False)       # ✔ АУДИТ
        return jsonify(success=False, message='Internal server error')


@app.route('/dashboard')
@login_required
def dashboard():
    user = get_user(session['username'])
    with get_db() as conn:
        last_row = conn.execute(
            "SELECT created_at FROM login_history WHERE username=%s AND stage='face' AND success=1 ORDER BY id DESC LIMIT 1",
            (session['username'],)
        ).fetchone()
    last_login = last_row['created_at'] if last_row else 'First login'
    return render_template_string(DASHBOARD_PAGE,
        username=session['username'],
        is_admin=bool(user and user['is_admin']),
        last_login=last_login,
        created_at=user['created_at'] if user else '—')


@app.route('/api/heartbeat', methods=['POST'])
@login_required
def api_heartbeat():
    mark_online(session['username'])
    return jsonify(ok=True)


@app.route('/api/online_users')
@admin_required
def api_online_users():
    return jsonify(online=get_online_usernames())


@app.route('/logout')
def logout():
    if 'username' in session:
        mark_offline(session['username'])
    session.clear()
    return redirect(url_for('login'))


# ────────────────────────────────────────────────
#  Маршруты — регистрация
# ────────────────────────────────────────────────

def _make_qr_b64(username, totp_secret):
    uri = pyotp.totp.TOTP(totp_secret).provisioning_uri(username, issuer_name='Gate')
    qr = qrcode.make(uri)
    buf = io.BytesIO()
    qr.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()


def _cleanup_reg_files(username):
    user_dir = os.path.join(KNOWN_FACES_DIR, username)
    if os.path.exists(user_dir):
        shutil.rmtree(user_dir)
    global FACE_DATA
    FACE_DATA = encode_known_faces(force_reload=True)


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username  = request.form.get('username', '').strip()
        password  = request.form.get('password', '')
        password2 = request.form.get('password2', '')

        if not username or not password:
            return render_template_string(REGISTER_FORM, error='All fields are required')
        if len(username) < 3:
            return render_template_string(REGISTER_FORM, error='Username must be at least 3 characters')
        if len(password) < 6:
            return render_template_string(REGISTER_FORM, error='Password must be at least 6 characters')
        if not re.search(r'[A-Z]', password):
            return render_template_string(REGISTER_FORM, error='Password must contain at least one uppercase letter')
        if not re.search(r'[0-9]', password):
            return render_template_string(REGISTER_FORM, error='Password must contain at least one digit')
        if not re.search(r'[!@#$%^&*()\-_=+\[\]{};:\'",.<>/?\\|`~]', password):
            return render_template_string(REGISTER_FORM, error='Password must contain at least one special character (!@#$%^&* etc.)')
        if password != password2:
            return render_template_string(REGISTER_FORM, error='Passwords do not match')
        if get_user(username):
            return render_template_string(REGISTER_FORM, error='This username is already taken')

        session['reg_user'] = {
            'username': username,
            'password_hash': generate_password_hash(password, method='pbkdf2:sha256:600000')
        }
        logger.info(f'[REGISTER] Начало регистрации: {username}')
        return redirect(url_for('register_biometry'))

    return render_template_string(REGISTER_FORM)


@app.route('/register/biometry')
def register_biometry():
    if 'reg_user' not in session:
        return redirect(url_for('register'))
    return render_template_string(REGISTER_BIOMETRY_FORM)


@app.route('/register/capture_face', methods=['POST'])
def register_capture_face():
    if 'reg_user' not in session:
        return jsonify(success=False, message='Registration session expired')

    username = session['reg_user']['username']
    data = request.get_json(force=True)
    if not data or 'frames' not in data:
        return jsonify(success=False, message='No data')

    user_dir = os.path.join(KNOWN_FACES_DIR, username)
    os.makedirs(user_dir, exist_ok=True)

    saved = 0
    for i, fd in enumerate(data['frames']):
        b64 = fd.split(',', 1)[-1] if ',' in fd else fd
        try:
            arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                continue
            if get_embedding(img) is None:
                logger.warning(f'[REGISTER] Кадр {i}: лицо не найдено')
                continue
            cv2.imwrite(os.path.join(user_dir, f'reg_{i+1}.jpg'), img)
            saved += 1
        except Exception as e:
            logger.warning(f'[REGISTER] Кадр {i}: {e}')

    if saved == 0:
        if os.path.exists(user_dir) and not os.listdir(user_dir):
            os.rmdir(user_dir)
        return jsonify(success=False,
            message='No face found in any frame. Check lighting and camera.')

    global FACE_DATA
    FACE_DATA = encode_known_faces(force_reload=True)

    session['reg_totp'] = pyotp.random_base32()
    logger.info(f'[REGISTER] Лицо сохранено для {username}: {saved} кадров')
    return jsonify(success=True, saved=saved)


@app.route('/register/totp', methods=['GET', 'POST'])
def register_totp():
    if 'reg_user' not in session or 'reg_totp' not in session:
        return redirect(url_for('register'))

    username    = session['reg_user']['username']
    totp_secret = session['reg_totp']

    if request.method == 'POST':
        code = request.form.get('totp_code', '').strip()
        totp_obj = pyotp.TOTP(totp_secret)
        if not totp_obj.verify(code, valid_window=1):
            return render_template_string(REGISTER_TOTP_FORM,
                qr_b64=_make_qr_b64(username, totp_secret),
                totp_secret=totp_secret,
                error='Invalid code. Check your app.')
        if _totp_already_used(username, code):
            return render_template_string(REGISTER_TOTP_FORM,
                qr_b64=_make_qr_b64(username, totp_secret),
                totp_secret=totp_secret,
                error='This code has already been used. Please wait for a new code.')
        _mark_totp_used(username, code)

        if get_user(username):
            _cleanup_reg_files(username)
            session.pop('reg_user', None)
            session.pop('reg_totp', None)
            return render_template_string(REGISTER_FORM,
                error='This username was taken while you were registering. Choose another.')

        ok, err = create_user_hashed(username, session['reg_user']['password_hash'], totp_secret)
        if not ok:
            _cleanup_reg_files(username)
            session.pop('reg_user', None)
            session.pop('reg_totp', None)
            return render_template_string(REGISTER_FORM, error=f'Creation error: {err}')

        logger.info(f'[REGISTER] Пользователь {username} зарегистрирован')
        session.pop('reg_user', None)
        session.pop('reg_totp', None)

        session['pending_user'] = username
        return redirect(url_for('totp_verify'))

    return render_template_string(REGISTER_TOTP_FORM,
        qr_b64=_make_qr_b64(username, totp_secret),
        totp_secret=totp_secret)


# ────────────────────────────────────────────────
#  Маршруты — панель администратора
# ────────────────────────────────────────────────

@app.route('/admin')
@admin_required
def admin():
    users   = [dict(u) for u in get_all_users()]
    history = [dict(h) for h in get_login_history(50)]
    analytics = get_analytics()

    # Список IP, у которых в скользящем окне накопилось > RATE_LIMIT_REQUESTS * 0.7 запросов
    now = time.time()
    rate_limited_ips = []
    for ip_addr, window in RATE_WINDOWS.items():
        recent = sum(1 for t in window if now - t <= RATE_LIMIT_WINDOW)
        if recent >= RATE_LIMIT_REQUESTS:
            rate_limited_ips.append({'ip': ip_addr, 'count': recent})
    rate_limited_ips.sort(key=lambda x: -x['count'])

    block_remaining_map = {
        u['username']: get_user_block_remaining(u) for u in users
    }

    return render_template_string(ADMIN_PAGE,
        users=users,
        history=history,
        analytics=analytics,
        rate_limited_ips=rate_limited_ips,
        rl_limit=RATE_LIMIT_REQUESTS,
        rl_window=RATE_LIMIT_WINDOW,
        current_user=session['username'],
        block_remaining_map=block_remaining_map,
        success=session.pop('flash_success', None),
        error=session.pop('flash_error', None))


@app.route('/admin/add_user', methods=['POST'])
@admin_required
def admin_add_user():
    username = request.form.get('username', '').strip()
    password = request.form.get('password', '')
    is_admin = 1 if request.form.get('is_admin') else 0
    photos   = request.files.getlist('face_photos')

    if not username or not password:
        session['flash_error'] = 'Username and password are required'
        return redirect(url_for('admin') + '#add')

    totp_secret = pyotp.random_base32()
    ok, err = create_user(username, password, totp_secret, is_admin)
    if not ok:
        session['flash_error'] = err
        return redirect(url_for('admin') + '#add')

    saved = 0
    valid_photos = [p for p in photos if p and p.filename]
    if valid_photos:
        user_dir = os.path.join(KNOWN_FACES_DIR, username)
        os.makedirs(user_dir, exist_ok=True)
        for i, photo in enumerate(valid_photos):
            ext = os.path.splitext(photo.filename)[1].lower() or '.jpg'
            photo.save(os.path.join(user_dir, f'photo{i+1}{ext}'))
            saved += 1
        global FACE_DATA
        FACE_DATA = encode_known_faces(force_reload=True)

    session['flash_success'] = (
        f'User {username} created. '
        f'TOTP secret: {totp_secret}. '
        f'Photos uploaded: {saved}.'
    )
    logger.info(f'[ADMIN] Создан {username} (admin={is_admin}, фото={saved})')
    return redirect(url_for('admin') + '#users')


@app.route('/admin/delete_user', methods=['POST'])
@admin_required
def admin_delete_user():
    username = request.form.get('username', '').strip()
    if not username:
        session['flash_error'] = 'No user specified'
        return redirect(url_for('admin'))
    if username == session['username']:
        session['flash_error'] = 'Cannot delete yourself'
        return redirect(url_for('admin'))
    delete_user(username)
    session['flash_success'] = f'User {username} deleted'
    logger.info(f'[ADMIN] Удалён {username}')
    return redirect(url_for('admin'))


# ── НОВЫЙ МАРШРУТ: назначение / снятие прав администратора ──────────────────
@app.route('/admin/toggle_role', methods=['POST'])
@admin_required
def admin_toggle_role():
    """
    Назначает или снимает права администратора.
    Параметры формы:
        username — имя целевого пользователя
        action   — 'promote' (дать права) или 'demote' (снять права)
    """
    username = request.form.get('username', '').strip()
    action   = request.form.get('action', '').strip()

    if not username or action not in ('promote', 'demote'):
        session['flash_error'] = 'Invalid request'
        return redirect(url_for('admin'))

    if username == session['username']:
        session['flash_error'] = 'Cannot change your own role'
        return redirect(url_for('admin'))

    target = get_user(username)
    if not target:
        session['flash_error'] = f'User {username} not found'
        return redirect(url_for('admin'))

    make_admin = (action == 'promote')
    toggle_admin(username, make_admin)

    role_str = 'Administrator' if make_admin else 'User'
    session['flash_success'] = f'Role of {username} changed → {role_str}'
    logger.info(f'[ADMIN] Роль {username} → {role_str} (выполнил: {session["username"]})')
    return redirect(url_for('admin'))


@app.route('/admin/block_user', methods=['POST'])
@admin_required
def admin_block_user():
    username = request.form.get('username', '').strip()
    try:
        minutes = int(request.form.get('minutes', 60))
    except (ValueError, TypeError):
        minutes = 60
    if not username:
        session['flash_error'] = 'No user specified'
        return redirect(url_for('admin') + '#users')
    if username == session['username']:
        session['flash_error'] = 'Cannot block yourself'
        return redirect(url_for('admin') + '#users')
    if not get_user(username):
        session['flash_error'] = f'User {username} not found'
        return redirect(url_for('admin') + '#users')
    block_user(username, minutes)
    hrs, rem = divmod(minutes, 60)
    time_str = f"{hrs}h {rem}min" if hrs else f"{minutes}min"
    session['flash_success'] = f'User {username} blocked for {time_str}'
    return redirect(url_for('admin') + '#users')


@app.route('/admin/unblock_user', methods=['POST'])
@admin_required
def admin_unblock_user():
    username = request.form.get('username', '').strip()
    if not username:
        session['flash_error'] = 'No user specified'
        return redirect(url_for('admin') + '#users')
    unblock_user(username)
    session['flash_success'] = f'User {username} unblocked'
    return redirect(url_for('admin') + '#users')


@app.route('/admin/hourly_events')
@admin_required
def admin_hourly_events():
    date_str = request.args.get('date', '').strip()
    hour_str = request.args.get('hour', '').strip()
    if not date_str or not hour_str:
        return jsonify([])
    rows = get_hourly_events(date_str, hour_str)
    return jsonify([dict(r) for r in rows])


# ────────────────────────────────────────────────
#  Запуск
# ────────────────────────────────────────────────

if __name__ == '__main__':
    @app.after_request
    def security_headers(response):
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['X-XSS-Protection'] = '1; mode=block'
        return response

    app.config.update(
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE='Lax',
    )

    logger.info(f'Настройки: {MAX_ATTEMPTS} попыток, блокировка {BLOCK_TIME_SECONDS} сек')
    app.run(debug=True, host='0.0.0.0', port=5000)