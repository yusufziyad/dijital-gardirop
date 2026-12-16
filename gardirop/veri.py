"""Fotoğraf yükleme ve tarih okuma."""
import io
import re
from datetime import date, datetime

from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:
    pass

_DOSYA_TARIHI = re.compile(r"(\d{2})[-_.](\d{2})[-_.](\d{4})")
_ISO_TARIHI = re.compile(r"(\d{4})[-_.](\d{2})[-_.](\d{2})")


def foto_yukle(kaynak, max_kenar=1024):
    """Dosya yolu, bayt dizisi ya da PIL görüntüsünden RGB görüntü döner (EXIF yönü uygulanmış, küçültülmüş)."""
    if isinstance(kaynak, Image.Image):
        img = kaynak
    elif isinstance(kaynak, (bytes, bytearray)):
        img = Image.open(io.BytesIO(kaynak))
    else:
        img = Image.open(kaynak)
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max_kenar:
        img.thumbnail((max_kenar, max_kenar))
    return img


def _exif_tarihi(img):
    try:
        ex = img.getexif()
        ham = ex.get_ifd(0x8769).get(36867) or ex.get(306)
        if ham:
            return datetime.strptime(str(ham).strip()[:19], "%Y:%m:%d %H:%M:%S").date()
    except Exception:
        pass
    return None


def tarih_oku(dosya_adi=None, img=None):
    """Çekim tarihi: önce EXIF, yoksa dosya adı (GG-AA-YYYY ya da YYYY-AA-GG). Bulunamazsa None.

    Gizlilik için yüzleri kapatılmış fotoğraflarda EXIF silindiği için dosya adı yolu kullanılır.
    """
    if img is None and dosya_adi:
        try:
            img = Image.open(dosya_adi)
        except Exception:
            img = None
    if img is not None:
        t = _exif_tarihi(img)
        if t:
            return t
    if dosya_adi:
        ad = str(dosya_adi).replace("\\", "/").split("/")[-1]
        m = _DOSYA_TARIHI.search(ad)
        if m:
            g, a, y = map(int, m.groups())
            try:
                return date(y, a, g)
            except ValueError:
                pass
        m = _ISO_TARIHI.search(ad)
        if m:
            y, a, g = map(int, m.groups())
            try:
                return date(y, a, g)
            except ValueError:
                pass
    return None
