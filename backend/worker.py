import json
import os
import socket
import sys
import threading
import time

import numpy as np
from pgvector.psycopg import register_vector

from backend.ortak import AYAR_DOSYASI, KESIT, baglan, grup_bul, redis_baglan
from gardirop.pipeline import Pipeline

NAME = sys.argv[1] if len(sys.argv) > 1 else socket.gethostname()
BOARD = f"processing:{NAME}"
os.makedirs(KESIT, exist_ok=True)

r = redis_baglan()
conn = baglan()
register_vector(conn)
P = Pipeline(ayar_dosyasi=AYAR_DOSYASI)
assert P.vektor_boyutu == 768


def heartbeat():
    while True:
        r.set(f"alive:{NAME}", "1", ex=15)
        time.sleep(5)


def rescue():
    for board in r.scan_iter("processing:*"):
        owner = board.split(":", 1)[1]
        if owner == NAME or not r.exists(f"alive:{owner}"):
            while r.lmove(board, "queue", "RIGHT", "RIGHT"):
                print(f"{NAME}: {owner} panosundaki iş kuyruğa geri kondu", flush=True)


def process(job):
    pid, uid, path = job["photo_id"], job["user_id"], job["path"]
    row = conn.execute("SELECT status, taken_at FROM photos WHERE id=%s", (pid,)).fetchone()
    if row is None or row[0] == "done":
        return
    taken_at = row[1]
    conn.execute("UPDATE photos SET status='processing', started_at=clock_timestamp() WHERE id=%s", (pid,))
    sonuc = P.foto_isle(path, tarih=taken_at)
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (uid,))
        for p in sonuc["parcalar"]:
            grup = grup_bul(p["kategori"])
            v = np.array(p["vektor"], dtype=np.float32)
            near = conn.execute(
                """SELECT kiyafet_id, AVG(vektor <=> %s) AS mesafe FROM gorunum
                   WHERE kullanici_id=%s AND grup=%s
                   GROUP BY kiyafet_id ORDER BY mesafe LIMIT 1""",
                (v, uid, grup),
            ).fetchone()
            if near and near[1] < P.ayar.esik:
                kid = near[0]
            else:
                kid = conn.execute(
                    """INSERT INTO kiyafet (kullanici_id, grup, kategori, tur, renk, stil)
                       VALUES (%s, %s, %s, %s, %s, %s) RETURNING id""",
                    (uid, grup, p["kategori"], p["tur"], p["renk"], p["stil"]),
                ).fetchone()[0]
                kesit_yolu = f"{KESIT}/{kid}.png"
                with open(kesit_yolu, "wb") as f:
                    f.write(p["kesit_png"])
                conn.execute("UPDATE kiyafet SET kesit_url=%s WHERE id=%s", (kesit_yolu, kid))
            conn.execute(
                """INSERT INTO gorunum (kiyafet_id, foto_id, kullanici_id, grup, tarih, vektor)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                (kid, pid, uid, grup, taken_at, v),
            )
        conn.execute("UPDATE photos SET status='done', finished_at=clock_timestamp() WHERE id=%s", (pid,))
    r.delete(f"gardirop:{uid}")
    if os.path.exists(path):
        os.remove(path)


threading.Thread(target=heartbeat, daemon=True).start()
rescue()
print(f"{NAME} hazır ({P.ayar.cihaz})", flush=True)

last_rescue = time.time()
while True:
    if time.time() - last_rescue > 10:
        rescue()
        last_rescue = time.time()
    raw = r.blmove("queue", BOARD, 5, "RIGHT", "LEFT")
    if raw is None:
        continue
    job = json.loads(raw)
    try:
        process(job)
        print(f"{NAME}: fotoğraf {job['photo_id']} bitti", flush=True)
    except Exception as e:
        conn.execute("UPDATE photos SET status='failed' WHERE id=%s", (job["photo_id"],))
        if os.path.exists(job["path"]):
            os.remove(job["path"])
        print(f"{NAME}: fotoğraf {job['photo_id']} HATA {e}", flush=True)
    r.lrem(BOARD, 1, raw)
