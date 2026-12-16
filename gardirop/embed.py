"""Görsel parmak izi (embedding) modelleri. Hepsi L2-normalize edilmiş numpy vektör döner.

  * fashionclip  : patrickjohncyh/fashion-clip (mevcut sistem; 512 boyut; metin de anlar)
  * marqo_siglip : Marqo/marqo-fashionSigLIP (daha yeni moda modeli; metin de anlar)
  * dinov2       : facebook/dinov2-base (öz-denetimli; aynı nesneyi tanımada güçlü; metin anlamaz)
  * clip         : openai/clip-vit-base-patch32 (genel amaçlı alt sınır; metin de anlar)
"""
import numpy as np


def _cihaz(c="auto"):
    import torch
    return ("cuda" if torch.cuda.is_available() else "cpu") if c == "auto" else c


def _norm(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8, None)


class _HFClip:
    metin_destegi = True

    def __init__(self, model_id, cihaz="auto"):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.cihaz = _cihaz(cihaz)
        self.model = CLIPModel.from_pretrained(model_id).to(self.cihaz).eval()
        self.proc = CLIPProcessor.from_pretrained(model_id)
        self.boyut = self.model.config.projection_dim

    def gorsel(self, imgs, bs=32):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(imgs), bs):
                x = self.proc(images=imgs[i:i + bs], return_tensors="pt").to(self.cihaz)
                vo = self.model.vision_model(pixel_values=x["pixel_values"])
                out.append(self.model.visual_projection(vo.pooler_output).cpu().numpy())
        return _norm(np.concatenate(out)) if out else np.zeros((0, self.boyut), np.float32)

    def metin(self, metinler):
        with self.torch.no_grad():
            x = self.proc(text=metinler, return_tensors="pt", padding=True).to(self.cihaz)
            to = self.model.text_model(input_ids=x["input_ids"], attention_mask=x["attention_mask"])
            return _norm(self.model.text_projection(to.pooler_output).cpu().numpy())


class FashionCLIP(_HFClip):
    ad = "fashionclip"

    def __init__(self, cihaz="auto"):
        super().__init__("patrickjohncyh/fashion-clip", cihaz)


class GenelCLIP(_HFClip):
    ad = "clip"

    def __init__(self, cihaz="auto"):
        super().__init__("openai/clip-vit-base-patch32", cihaz)


class MarqoSigLIP:
    ad = "marqo_siglip"
    metin_destegi = True
    HUB = "hf-hub:Marqo/marqo-fashionSigLIP"

    def __init__(self, cihaz="auto"):
        import torch
        import open_clip
        self.torch = torch
        self.cihaz = _cihaz(cihaz)
        self.model, _, self.on_isleme = open_clip.create_model_and_transforms(self.HUB)
        self.model = self.model.to(self.cihaz).eval()
        self.tok = open_clip.get_tokenizer(self.HUB)
        self.boyut = None

    def gorsel(self, imgs, bs=32):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(imgs), bs):
                x = self.torch.stack([self.on_isleme(im) for im in imgs[i:i + bs]]).to(self.cihaz)
                out.append(self.model.encode_image(x).float().cpu().numpy())
        r = _norm(np.concatenate(out)) if out else np.zeros((0, self.boyut or 768), np.float32)
        self.boyut = r.shape[1]
        return r

    def metin(self, metinler):
        with self.torch.no_grad():
            t = self.tok(metinler).to(self.cihaz)
            return _norm(self.model.encode_text(t).float().cpu().numpy())


class DINOv2:
    ad = "dinov2"
    metin_destegi = False
    MODEL = "facebook/dinov2-base"

    def __init__(self, cihaz="auto"):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        self.torch = torch
        self.cihaz = _cihaz(cihaz)
        self.proc = AutoImageProcessor.from_pretrained(self.MODEL)
        self.model = AutoModel.from_pretrained(self.MODEL).to(self.cihaz).eval()
        self.boyut = self.model.config.hidden_size

    def gorsel(self, imgs, bs=32):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(imgs), bs):
                x = self.proc(images=imgs[i:i + bs], return_tensors="pt").to(self.cihaz)
                out.append(self.model(**x).pooler_output.cpu().numpy())
        return _norm(np.concatenate(out)) if out else np.zeros((0, self.boyut), np.float32)

    def metin(self, metinler):
        raise NotImplementedError("DINOv2 metin anlamaz; tür için linear probe gerekir")


EMBEDDERLAR = {"fashionclip": FashionCLIP, "marqo_siglip": MarqoSigLIP, "dinov2": DINOv2, "clip": GenelCLIP}


def embedder_olustur(ad, cihaz="auto"):
    return EMBEDDERLAR[ad](cihaz=cihaz)
