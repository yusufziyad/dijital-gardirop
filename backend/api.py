import io
import json
import os
import uuid
from datetime import date
from itertools import combinations

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.ortak import AYAR_DOSYASI, STORE, baglan, redis_baglan
from gardirop import Ayarlar, KUMAS_ETKI, foto_yukle, gardirop_skoru, parca_skoru, tarih_oku
from gardirop.oneri import az_giyilenler, kombin_oner
from gardirop.skor import VARSAYILAN_FIYAT, VARSAYILAN_KUMAS, VARSAYILAN_KUMAS_TUR
from PIL import Image

os.makedirs(STORE, exist_ok=True)
AYAR = Ayarlar.yukle(AYAR_DOSYASI)
r = redis_baglan()
conn = baglan()
with open(os.path.join(os.path.dirname(__file__), "schema.sql"), encoding="utf-8") as f:
    conn.execute(f.read())

app = FastAPI(title="Dijital Gardırop API")


class KiyafetGuncelle(BaseModel):
    fiyat: float | None = Field(default=None, ge=0)
    kumas: str | None = None


@app.get("/health")
def health():
    return {"status": "ok", "hazir_worker": sum(1 for _ in r.scan_iter("alive:*")), "kuyruk": r.llen("queue")}


@app.post("/photos")
def upload(user_id: int = Form(...), taken_at: date | None = Form(None), file: UploadFile = File(...)):
    veri = file.file.read()
    try:
        foto_yukle(veri, 64)
    except Exception:
        raise HTTPException(400, "dosya bir fotoğraf değil")
    if taken_at is None:
        taken_at = tarih_oku(file.filename, Image.open(io.BytesIO(veri)))
    if taken_at is None:
        raise HTTPException(422, "çekim tarihi bulunamadı: EXIF yok ve dosya adı GG-AA-YYYY biçiminde değil")
    ext = os.path.splitext(file.filename or "")[1].lower() or ".jpg"
    path = f"{STORE}/{uuid.uuid4().hex}{ext}"
    with open(path, "wb") as f:
        f.write(veri)
    pid = conn.execute(
        "INSERT INTO photos (user_id, taken_at, path) VALUES (%s, %s, %s) RETURNING id",
        (user_id, taken_at, path),
    ).fetchone()[0]
    r.lpush("queue", json.dumps({"photo_id": pid, "user_id": user_id, "path": path}))
    return {"photo_id": pid, "status": "queued", "taken_at": str(taken_at)}


@app.get("/photos/{pid}")
def photo_status(pid: int):
    row = conn.execute("SELECT status FROM photos WHERE id=%s", (pid,)).fetchone()
    if row is None:
        raise HTTPException(404, "fotoğraf yok")
    return {"photo_id": pid, "status": row[0]}


def gardirop_hesapla(uid):
    gun = conn.execute("SELECT COUNT(DISTINCT tarih) FROM gorunum WHERE kullanici_id=%s", (uid,)).fetchone()[0]
    donem = max(30, gun)
    rows = conn.execute(
        """SELECT k.id, k.grup, k.kategori, k.tur, k.renk, k.stil, k.fiyat, k.kumas,
                  COUNT(DISTINCT g.tarih), MAX(g.tarih)
           FROM kiyafet k JOIN gorunum g ON g.kiyafet_id = k.id
           WHERE k.kullanici_id = %s
           GROUP BY k.id ORDER BY 9 DESC, k.id""",
        (uid,),
    ).fetchall()
    items = []
    for kid, grup, kategori, tur, renk, stil, fiyat, kumas, giyilme, son in rows:
        fiyat = float(fiyat) if fiyat is not None else VARSAYILAN_FIYAT.get(tur, 800)
        kumas = kumas or VARSAYILAN_KUMAS_TUR.get(tur, VARSAYILAN_KUMAS)
        items.append({"id": kid, "grup": grup, "kategori": kategori, "tur": tur, "renk": renk, "stil": stil,
                      "giyilme": giyilme, "son_giyilme": str(son), "fiyat": fiyat, "kumas": kumas,
                      **parca_skoru(giyilme, fiyat, kumas, donem, AYAR)})
    return items


@app.get("/users/{uid}/wardrobe")
def wardrobe(uid: int):
    key = f"gardirop:{uid}"
    cached = r.get(key)
    if cached:
        items, source = json.loads(cached), "cache"
    else:
        items, source = gardirop_hesapla(uid), "db"
        r.set(key, json.dumps(items, ensure_ascii=False), ex=3600)
    return {"source": source, "gardirop_skoru": gardirop_skoru(items), "items": items}


@app.get("/users/{uid}/least-worn")
def least_worn(uid: int, en_fazla: int = 1):
    items = [x for x in wardrobe(uid)["items"] if x["grup"] != "elbise"]
    return {"items": az_giyilenler(items, en_fazla)}


@app.get("/users/{uid}/outfits/{kid}")
def outfits(uid: int, kid: int, n: int = 3):
    items = wardrobe(uid)["items"]
    hedef = next((x for x in items if x["id"] == kid), None)
    if hedef is None:
        raise HTTPException(404, "kıyafet yok")
    if hedef["grup"] == "elbise":
        return {"hedef": hedef, "oneriler": []}
    birlikte = set()
    for (ids,) in conn.execute(
        "SELECT array_agg(DISTINCT kiyafet_id) FROM gorunum WHERE kullanici_id=%s GROUP BY foto_id", (uid,)
    ):
        birlikte |= {frozenset(c) for c in combinations(ids, 2)}
    return {"hedef": hedef, "oneriler": kombin_oner(items, kid, n, birlikte)}


@app.patch("/items/{kid}")
def update_item(kid: int, yeni: KiyafetGuncelle):
    kumas = yeni.kumas.strip().lower() if yeni.kumas else None
    if kumas and kumas not in KUMAS_ETKI:
        raise HTTPException(422, f"bilinmeyen kumaş: {kumas}")
    row = conn.execute(
        "UPDATE kiyafet SET fiyat=COALESCE(%s, fiyat), kumas=COALESCE(%s, kumas) WHERE id=%s RETURNING kullanici_id",
        (yeni.fiyat, kumas, kid),
    ).fetchone()
    if row is None:
        raise HTTPException(404, "kıyafet yok")
    r.delete(f"gardirop:{row[0]}")
    return {"id": kid, "status": "updated"}


@app.get("/items/{kid}/image")
def item_image(kid: int):
    row = conn.execute("SELECT kesit_url FROM kiyafet WHERE id=%s", (kid,)).fetchone()
    if row is None or not row[0] or not os.path.exists(row[0]):
        raise HTTPException(404, "görsel yok")
    return FileResponse(row[0], media_type="image/png")


@app.get("/fabrics")
def fabrics():
    return KUMAS_ETKI
