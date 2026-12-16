import io
import os
import time

import gradio as gr
import httpx
import pandas as pd
from PIL import Image

API = os.environ.get("API_URL", "http://localhost:8000")
ORNEKLER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ornek_fotolar")
SUTUNLAR = ["id", "tür", "renk", "stil", "giyilme (gün)", "son giyilme", "kumaş", "fiyat (TL)", "skor"]
ETIKET = {"queued": "kuyrukta", "processing": "işleniyor", "done": "tamamlandı", "failed": "işlenemedi"}
CSS = ".galeri .grid-wrap { min-height: 0 !important; max-height: none !important; }"
c = httpx.Client(base_url=API, timeout=60)


def istek(yontem, yol, **kw):
    try:
        y = c.request(yontem, yol, **kw)
    except httpx.HTTPError:
        raise gr.Error("API'ye ulaşılamıyor")
    if y.is_error:
        try:
            mesaj = y.json()["detail"]
        except Exception:
            mesaj = y.text
        raise gr.Error(str(mesaj))
    return y


def gorsel(kid):
    return Image.open(io.BytesIO(istek("GET", f"/items/{kid}/image").content))


def ad(x):
    return f"#{x['id']} {x['tur'] or x['kategori']} ({x['renk']})"


def gardirop(uid):
    d = istek("GET", f"/users/{int(uid)}/wardrobe").json()
    items = d["items"]
    galeri = [(gorsel(x["id"]), f"#{x['id']} · {x['giyilme']} gün · skor {x['skor']}") for x in items]
    tablo = pd.DataFrame([[x["id"], x["tur"], x["renk"], x["stil"], x["giyilme"], x["son_giyilme"], x["kumas"],
                           x["fiyat"], x["skor"]] for x in items], columns=SUTUNLAR)
    if items:
        tek = sum(x["giyilme"] == 1 for x in items)
        ozet = (f"### Gardırop sürdürülebilirlik skoru: {d['gardirop_skoru']}/100\n"
                f"**{len(items)}** kıyafet · **{tek}** tanesi yalnızca bir gün giyilmiş")
    else:
        ozet = "### Gardırop boş\nFotoğraf yükle sekmesinden başlayın."
    az = istek("GET", f"/users/{int(uid)}/least-worn").json()["items"]
    isim = {x["id"]: f"{ad(x)} · {x['giyilme']} gün" for x in items}
    secenek = [(isim[k], k) for k in az]
    return ozet, galeri, tablo, gr.Dropdown(choices=secenek, value=secenek[0][1] if secenek else None)


def kaydet(uid, tablo):
    eski = {x["id"]: x for x in istek("GET", f"/users/{int(uid)}/wardrobe").json()["items"]}
    for _, s in tablo.iterrows():
        x = eski.get(int(s["id"]))
        if x is None:
            continue
        try:
            fiyat = float(s["fiyat (TL)"])
        except (TypeError, ValueError):
            raise gr.Error(f"#{x['id']}: fiyat sayı olmalı")
        kumas = str(s["kumaş"]).strip().lower()
        if fiyat != x["fiyat"] or kumas != x["kumas"]:
            istek("PATCH", f"/items/{x['id']}", json={"fiyat": fiyat, "kumas": kumas})
    return gardirop(uid)


def kombin(uid, kid):
    if kid is None:
        raise gr.Error("Önce gardıroba fotoğraf ekleyin")
    d = istek("GET", f"/users/{int(uid)}/outfits/{int(kid)}").json()
    items = {x["id"]: x for x in istek("GET", f"/users/{int(uid)}/wardrobe").json()["items"]}
    out = [(gorsel(kid), f"Az giyilen: #{kid}")]
    satirlar = [f"**Az giyilen parça:** {ad(d['hedef'])}", ""]
    for o in d["oneriler"]:
        out.append((gorsel(o["es_id"]), f"#{o['es_id']} · uyum {o['skor']:.2f}"))
        satirlar.append(f"- **{ad(items[o['es_id']])}**, uyum {o['skor']:.2f}: {o['gerekce']}")
    return out, "\n".join(satirlar)


def yukle(uid, yollar, tarih):
    if not yollar:
        raise gr.Error("Fotoğraf seçin")
    veri = {"user_id": int(uid)}
    if tarih and tarih.strip():
        try:
            veri["taken_at"] = time.strftime("%Y-%m-%d", time.strptime(tarih.strip(), "%d-%m-%Y"))
        except ValueError:
            raise gr.Error("Tarih GG-AA-YYYY biçiminde olmalı")
    ids = {}
    for yol in yollar:
        with open(yol, "rb") as f:
            y = istek("POST", "/photos", data=veri, files={"file": (os.path.basename(yol), f)})
        ids[y.json()["photo_id"]] = os.path.basename(yol)
    while True:
        durum = {i: istek("GET", f"/photos/{i}").json()["status"] for i in ids}
        biten = sum(s in ("done", "failed") for s in durum.values())
        satir = "\n".join(f"- {ids[i]}: {ETIKET[s]}" for i, s in durum.items())
        not_ = ""
        if biten < len(ids) and istek("GET", "/health").json()["hazir_worker"] == 0:
            not_ = "\n\nWorker modelleri yüklüyor. İlk açılışta yaklaşık 1 GB model indirilir."
        yield f"**{biten}/{len(ids)} fotoğraf tamamlandı**\n{satir}{not_}"
        if biten == len(ids):
            return
        time.sleep(1)


def ornekler(uid):
    yollar = sorted((os.path.join(ORNEKLER, a) for a in os.listdir(ORNEKLER) if a.endswith(".jpg")),
                    key=lambda p: os.path.basename(p)[6:10] + os.path.basename(p)[3:5])
    yield from yukle(uid, yollar, None)


with gr.Blocks(title="Dijital Gardırop") as demo:
    gr.Markdown("# Dijital Gardırop")
    uid = gr.Number(value=1, precision=0, label="Kullanıcı numarası")
    with gr.Tab("Fotoğraf yükle"):
        gr.Markdown("Çekim tarihi önce EXIF bilgisinden, yoksa dosya adından (GG-AA-YYYY) okunur.")
        dosya = gr.File(file_count="multiple", label="Fotoğraflar")
        tarih = gr.Textbox(label="Çekim tarihi (isteğe bağlı, GG-AA-YYYY)")
        with gr.Row():
            b_yukle = gr.Button("Yükle ve işle", variant="primary")
            b_ornek = gr.Button("Örnek fotoğrafları yükle")
        durum = gr.Markdown()
    with gr.Tab("Gardırobum"):
        ozet = gr.Markdown()
        galeri = gr.Gallery(columns=6, height="auto", label="Kıyafetler", elem_classes="galeri")
        gr.Markdown("Kumaş ve fiyat sütunlarını düzenleyip skoru yeniden hesaplayabilirsiniz. Girilmeyen değerler için "
                    "türe göre örnek değerler kullanılır.\n\nKumaşlar: " + ", ".join(
                        ["geri dönüştürülmüş pamuk", "kenevir", "keten", "lyocell", "viskon",
                         "geri dönüştürülmüş polyester", "polyester", "naylon", "akrilik", "karışım", "yün", "pamuk",
                         "organik pamuk", "deri"]))
        tablo = gr.Dataframe(headers=SUTUNLAR, interactive=True)
        with gr.Row():
            b_kaydet = gr.Button("Kaydet ve skoru hesapla", variant="primary")
            b_yenile = gr.Button("Yenile")
    with gr.Tab("Kombin önerisi"):
        hedef = gr.Dropdown(label="Az giyilen parça")
        b_kombin = gr.Button("Öner", variant="primary")
        kombinler = gr.Gallery(columns=4, height="auto", label="Öneriler", elem_classes="galeri")
        gerekceler = gr.Markdown()

    cikti = [ozet, galeri, tablo, hedef]
    b_yukle.click(yukle, [uid, dosya, tarih], durum).success(gardirop, uid, cikti)
    b_ornek.click(ornekler, uid, durum).success(gardirop, uid, cikti)
    b_kaydet.click(kaydet, [uid, tablo], cikti)
    b_yenile.click(gardirop, uid, cikti)
    b_kombin.click(kombin, [uid, hedef], [kombinler, gerekceler])
    uid.change(gardirop, uid, cikti)
    demo.load(gardirop, uid, cikti)

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("ARAYUZ_HOST", "127.0.0.1"), server_port=7860, css=CSS)
