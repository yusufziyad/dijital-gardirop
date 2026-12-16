"""Kıyafet segmentasyonu: üç aday model ve F-1 (yanlış pozitif azaltma) filtreleri.

Her segmenter aynı çıktıyı verir: `Parca` listesi. Böylece model değiştirmek tek satırlık iştir.
  * segformer : SegFormer-B2, ATR ile ince ayarlı (semantik segmentasyon; her pikseli bir sınıfa atar)
  * yolo_df2  : YOLOv8s-seg, DeepFashion2 ile eğitilmiş (örnek segmentasyonu; her giysi ayrı nesne, dış giyimi tanır)
  * gdino_sam : Grounding DINO (yazıyla istenen nesneyi kutular) + SAM (kutuyu maskeye çevirir); açık sözlüklü
"""
from dataclasses import dataclass, field
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


@dataclass
class Parca:
    kategori: str
    maske: np.ndarray
    guven: float
    etiket: str = ""
    alan: float = field(default=0.0)

    def __post_init__(self):
        if not self.alan:
            self.alan = float(self.maske.mean())


def kesit(img, maske, arka_plan=255):
    """Maskeyi kutuya kırpar, arka planı beyaza boyar (FashionCLIP'in alışık olduğu ürün görünümü)."""
    ys, xs = np.where(maske)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    arr = np.array(img)[y0:y1, x0:x1].copy()
    arr[~maske[y0:y1, x0:x1]] = arka_plan
    return Image.fromarray(arr)


def filtrele(parcalar, min_alan=0.003, min_guven=0.0, elbise_kurali=False, tek_parca=True):
    """Ham segmenter çıktısına F-1 kurallarını uygular.

    1) alan eşiği, 2) güven eşiği, 3) kategori başına en büyük parça, 4) elbise kuralı.
    Prototipteki eski davranış: min_alan=0.003, tek_parca=True, diğerleri kapalı.
    """
    p = [x for x in parcalar if x.alan >= min_alan and x.guven >= min_guven]
    if tek_parca:
        enb = {}
        for x in p:
            if x.kategori not in enb or x.alan > enb[x.kategori].alan:
                enb[x.kategori] = x
        p = list(enb.values())
    if elbise_kurali:
        ust_var = any(x.kategori in ("ust", "dis") for x in p)
        alt_var = any(x.kategori == "alt" for x in p)
        if ust_var and alt_var:
            p = [x for x in p if x.kategori != "elbise"]
    return p


VARSAYILAN_FILTRE = {
    "segformer": dict(min_alan=0.015, min_guven=0.5, elbise_kurali=True, tek_parca=True),
    "yolo_df2": dict(min_alan=0.015, min_guven=0.0, elbise_kurali=True, tek_parca=True),
    "gdino_sam": dict(min_alan=0.003, min_guven=0.0, elbise_kurali=True, tek_parca=True),
}


def filtre_ayarlardan(a):
    f = dict(VARSAYILAN_FILTRE.get(a.segmenter, VARSAYILAN_FILTRE["segformer"]))
    if a.min_alan is not None and a.min_alan >= 0:
        f["min_alan"] = a.min_alan
    if a.min_guven is not None and a.min_guven >= 0:
        f["min_guven"] = a.min_guven
    f["elbise_kurali"], f["tek_parca"] = a.elbise_kurali, a.tek_parca
    return f


def _cihaz(c="auto"):
    import torch
    if c == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return c


def _kutu_iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def nms(kutular, skorlar, gruplar, esik=0.6):
    """Aynı kategori grubunda üst üste binen kutulardan en güvenlisini tutar. Tutulan indeksleri döner."""
    sira = sorted(range(len(kutular)), key=lambda i: -skorlar[i])
    tut = []
    for i in sira:
        if all(gruplar[i] != gruplar[j] or _kutu_iou(kutular[i], kutular[j]) < esik for j in tut):
            tut.append(i)
    return tut


class SegFormerSegmenter:
    ad = "segformer"
    MODEL = "mattmdjaga/segformer_b2_clothes"
    ESLEME = {"Upper-clothes": "ust", "Pants": "alt", "Skirt": "alt", "Dress": "elbise",
              "Left-shoe": "ayakkabi", "Right-shoe": "ayakkabi", "Bag": "canta", "Hat": "sapka",
              "Scarf": "atki", "Sunglasses": "gozluk", "Belt": "kemer"}

    def __init__(self, cihaz="auto"):
        import torch
        from transformers import SegformerImageProcessor, AutoModelForSemanticSegmentation
        self.torch = torch
        self.cihaz = _cihaz(cihaz)
        self.proc = SegformerImageProcessor.from_pretrained(self.MODEL)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(self.MODEL).to(self.cihaz).eval()
        id2 = {int(k): v for k, v in self.model.config.id2label.items()}
        self.kat_ids = {}
        for i, ad in id2.items():
            if ad in self.ESLEME:
                self.kat_ids.setdefault(self.ESLEME[ad], []).append(i)

    def __call__(self, img):
        torch = self.torch
        import torch.nn.functional as F
        with torch.no_grad():
            x = self.proc(images=img, return_tensors="pt").to(self.cihaz)
            logits = self.model(**x).logits
            up = F.interpolate(logits, size=img.size[::-1], mode="bilinear", align_corners=False)
            prob = up.softmax(1)[0]
            guven, etiket = prob.max(0)
        etiket = etiket.cpu().numpy()
        guven = guven.cpu().numpy()
        parcalar = []
        for kat, ids in self.kat_ids.items():
            m = np.isin(etiket, ids)
            if not m.any():
                continue
            if kat == "ayakkabi":
                parcalar.append(Parca(kat, m, float(guven[m].mean()), "shoes"))
                continue
            lab, n = ndimage.label(m)
            for k in range(1, n + 1):
                mk = lab == k
                if mk.sum() < 50:
                    continue
                parcalar.append(Parca(kat, mk, float(guven[mk].mean()), kat))
        return parcalar


def df2_kategori(ad):
    a = ad.lower().replace(" ", "_")
    if "dress" in a:
        return "elbise"
    if "outwear" in a or "outerwear" in a:
        return "dis"
    if a in ("shorts", "trousers", "skirt") or "trouser" in a or "skirt" in a or a.endswith("shorts"):
        return "alt"
    return "ust"


class YoloDF2Segmenter:
    ad = "yolo_df2"
    REPO, DOSYA = "Bingsu/adetailer", "deepfashion2_yolov8s-seg.pt"

    def __init__(self, cihaz="auto", conf=0.25):
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO
        self.cihaz = _cihaz(cihaz)
        self.model = YOLO(hf_hub_download(self.REPO, self.DOSYA))
        self.conf = conf

    def __call__(self, img):
        r = self.model(img, conf=self.conf, device=0 if self.cihaz == "cuda" else "cpu", verbose=False)[0]
        if r.masks is None:
            return []
        parcalar = []
        for poli, cls, cf in zip(r.masks.xy, r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            if len(poli) < 3:
                continue
            m = Image.new("L", img.size, 0)
            ImageDraw.Draw(m).polygon([tuple(map(float, p)) for p in poli], fill=1)
            m = np.array(m, dtype=bool)
            if m.sum() < 50:
                continue
            ad = r.names[int(cls)]
            parcalar.append(Parca(df2_kategori(ad), m, float(cf), ad))
        return parcalar


def gdino_kategori(etiket):
    e = etiket.lower()
    if any(k in e for k in ("jacket", "coat")):
        return "dis"
    if "dress" in e:
        return "elbise"
    if any(k in e for k in ("pant", "jean", "short", "skirt", "trouser")):
        return "alt"
    if any(k in e for k in ("shirt", "sweater", "sweatshirt", "top", "polo")):
        return "ust"
    return None


class GDinoSamSegmenter:
    ad = "gdino_sam"
    DINO = "IDEA-Research/grounding-dino-tiny"
    SAM = "facebook/sam-vit-base"
    METIN = "jacket. coat. shirt. t-shirt. sweater. sweatshirt. pants. jeans. shorts. skirt. dress."

    def __init__(self, cihaz="auto", kutu_esik=0.35, metin_esik=0.25):
        import torch
        from transformers import (AutoProcessor, AutoModelForZeroShotObjectDetection, SamModel, SamProcessor)
        self.torch = torch
        self.cihaz = _cihaz(cihaz)
        self.dp = AutoProcessor.from_pretrained(self.DINO)
        self.dm = AutoModelForZeroShotObjectDetection.from_pretrained(self.DINO).to(self.cihaz).eval()
        self.sp = SamProcessor.from_pretrained(self.SAM)
        self.sm = SamModel.from_pretrained(self.SAM).to(self.cihaz).eval()
        self.kutu_esik, self.metin_esik = kutu_esik, metin_esik

    def _kutular(self, img):
        torch = self.torch
        x = self.dp(images=img, text=self.METIN, return_tensors="pt").to(self.cihaz)
        with torch.no_grad():
            out = self.dm(**x)
        hedef = [img.size[::-1]]
        try:
            r = self.dp.post_process_grounded_object_detection(
                out, x.input_ids, threshold=self.kutu_esik, text_threshold=self.metin_esik, target_sizes=hedef)[0]
        except TypeError:
            r = self.dp.post_process_grounded_object_detection(
                out, x.input_ids, box_threshold=self.kutu_esik, text_threshold=self.metin_esik, target_sizes=hedef)[0]
        etiketler = r.get("text_labels", r.get("labels"))
        return r["boxes"].cpu().tolist(), r["scores"].cpu().tolist(), [str(e) for e in etiketler]

    def __call__(self, img):
        torch = self.torch
        kutular, skorlar, etiketler = self._kutular(img)
        kats = [gdino_kategori(e) for e in etiketler]
        sec = [i for i, k in enumerate(kats) if k]
        kutular, skorlar, etiketler, kats = ([kutular[i] for i in sec], [skorlar[i] for i in sec],
                                             [etiketler[i] for i in sec], [kats[i] for i in sec])
        if not kutular:
            return []
        tut = nms(kutular, skorlar, kats, 0.6)
        kutular = [kutular[i] for i in tut]
        x = self.sp(img, input_boxes=[kutular], return_tensors="pt").to(self.cihaz)
        with torch.no_grad():
            out = self.sm(**x, multimask_output=False)
        maskeler = self.sp.image_processor.post_process_masks(
            out.pred_masks.cpu(), x["original_sizes"].cpu(), x["reshaped_input_sizes"].cpu())[0]
        parcalar = []
        for j, i in enumerate(tut):
            m = maskeler[j, 0].numpy().astype(bool)
            if m.sum() < 50:
                continue
            parcalar.append(Parca(kats[i], m, float(skorlar[i]), etiketler[i]))
        return parcalar


SEGMENTERLER = {"segformer": SegFormerSegmenter, "yolo_df2": YoloDF2Segmenter, "gdino_sam": GDinoSamSegmenter}


def segmenter_olustur(ad, cihaz="auto"):
    return SEGMENTERLER[ad](cihaz=cihaz)


def zamanla(seg, img):
    """(parçalar, milisaniye)"""
    t0 = time.perf_counter()
    p = seg(img)
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass
    return p, (time.perf_counter() - t0) * 1000
