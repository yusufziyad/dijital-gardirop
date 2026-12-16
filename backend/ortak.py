import os
import time

import psycopg
import redis

DB = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/postgres")
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
STORE = os.environ.get("STORE", "store")
KESIT = os.path.join(STORE, "kesit")
AYAR_DOSYASI = os.environ.get("AYAR_DOSYASI", "ayarlar.json")


def baglan(deneme=30):
    for i in range(deneme):
        try:
            return psycopg.connect(DB, autocommit=True)
        except psycopg.OperationalError:
            if i == deneme - 1:
                raise
            time.sleep(1)


def redis_baglan():
    return redis.Redis.from_url(REDIS_URL, decode_responses=True, socket_timeout=30)


def grup_bul(kategori):
    return kategori if kategori in ("alt", "elbise") else "ust"
