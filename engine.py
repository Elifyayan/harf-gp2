import os
import io
import zipfile
import cv2
import torch
import numpy as np



from PIL import Image, ImageOps

import torch.nn as nn

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen


# =========================
# CONFIG
# =========================

device = torch.device(
    "cpu"
)

# Full character set the app knows about: A-Z, a-z and 0-9 (62 classes).
# The characters actually used depend on the loaded checkpoint (see load_model).
UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LOWER = "abcdefghijklmnopqrstuvwxyz"
DIGITS = "0123456789"
ALL_CHARACTERS = UPPER + LOWER + DIGITS
characters = ALL_CHARACTERS

# Character order of each checkpoint size (must match training order)
CHARSETS = {26: UPPER, 36: UPPER + DIGITS, 62: ALL_CHARACTERS}

# Glyphs smaller than this (in pixels) are treated as noise in the TTF export
MIN_COMPONENT_AREA = 25

# Vertical extent (bottom, top) of every glyph in font units, cap height = 700.
# Lowercase values are medians measured on the 10 training fonts.
GLYPH_METRICS = {
    # uppercase letters and digits: common cap height
    "A": (0, 700),
    "B": (0, 700),
    "C": (0, 700),
    "D": (0, 700),
    "E": (0, 700),
    "F": (0, 700),
    "G": (0, 700),
    "H": (0, 700),
    "I": (0, 700),
    "J": (0, 700),
    "K": (0, 700),
    "L": (0, 700),
    "M": (0, 700),
    "N": (0, 700),
    "O": (0, 700),
    "P": (0, 700),
    "Q": (0, 700),
    "R": (0, 700),
    "S": (0, 700),
    "T": (0, 700),
    "U": (0, 700),
    "V": (0, 700),
    "W": (0, 700),
    "X": (0, 700),
    "Y": (0, 700),
    "Z": (0, 700),
    "0": (0, 700),
    "1": (0, 700),
    "2": (0, 700),
    "3": (0, 700),
    "4": (0, 700),
    "5": (0, 700),
    "6": (0, 700),
    "7": (0, 700),
    "8": (0, 700),
    "9": (0, 700),
    # lowercase letters: median of the 10 training fonts (cap height = 700)
    "a": (0, 495),
    "b": (0, 760),
    "c": (0, 495),
    "d": (0, 760),
    "e": (0, 495),
    "f": (0, 760),
    "g": (-240, 490),
    "h": (0, 745),
    "i": (0, 690),
    "j": (-255, 690),
    "k": (0, 755),
    "l": (0, 745),
    "m": (0, 495),
    "n": (0, 495),
    "o": (0, 490),
    "p": (-250, 500),
    "q": (-235, 490),
    "r": (0, 495),
    "s": (0, 495),
    "t": (0, 665),
    "u": (0, 495),
    "v": (0, 495),
    "w": (0, 500),
    "x": (0, 495),
    "y": (-240, 490),
    "z": (0, 495),
}


def char_file(ch):
    # A.png and a.png are the SAME file on Windows, so lowercase gets a suffix
    return f"{ch}_lower.png" if ch.islower() else f"{ch}.png"

# Font glyph names must not start with a digit, so digits get proper names.
DIGIT_NAMES = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
}


def glyph_name(ch):
    if ord(ch)>127: return f"uni{ord(ch):04X}"
    if ch in DIGIT_NAMES:
        return DIGIT_NAMES[ch]
    return PUNCT_NAMES.get(ch, ch)


# =========================
# MODEL
# =========================

class StyleEncoder(nn.Module):

    def __init__(self, style_channels=4, style_dim=256):

        super().__init__()

        self.encoder = nn.Sequential(

            nn.Conv2d(style_channels, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(512, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.AdaptiveAvgPool2d(1)
        )

        self.fc = nn.Linear(512, style_dim)

    def forward(self, style_imgs):

        x = self.encoder(style_imgs)

        x = x.view(x.size(0), -1)

        return self.fc(x)


class FontGenerator(nn.Module):

    def __init__(
        self,
        num_chars=26,
        style_dim=256,
        char_dim=128,
        latent_dim=384
    ):

        super().__init__()

        self.style_encoder = StyleEncoder(
            4,
            style_dim
        )

        self.char_embedding = nn.Embedding(
            num_chars,
            char_dim
        )

        self.fc = nn.Linear(
            style_dim + char_dim,
            latent_dim * 4 * 4
        )

        self.decoder = nn.Sequential(

            nn.ConvTranspose2d(
                latent_dim,
                512,
                4,
                2,
                1
            ),

            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(
                512,
                256,
                4,
                2,
                1
            ),

            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(
                256,
                128,
                4,
                2,
                1
            ),

            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(
                128,
                64,
                4,
                2,
                1
            ),

            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(
                64,
                32,
                4,
                2,
                1
            ),

            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(
                32,
                1,
                4,
                2,
                1
            ),

            nn.Tanh()
        )

    def forward(self, style_imgs, char_labels):

        style_vec = self.style_encoder(style_imgs)

        char_vec = self.char_embedding(char_labels)

        z = torch.cat([style_vec, char_vec], dim=1)

        x = self.fc(z)

        x = x.view(x.size(0), -1, 4, 4)

        return self.decoder(x)


# =========================
# IMAGE PREPROCESS
# =========================

def crop_and_center_character(
    img,
    output_size=(256, 256),
    padding=25
):

    mask = img < 250

    coords = np.argwhere(mask)

    if coords.size == 0:
        return cv2.resize(img, output_size)

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)

    cropped = img[y0:y1+1, x0:x1+1]

    h, w = cropped.shape

    scale = (
        output_size[0] - 2 * padding
    ) / max(h, w)

    new_w = max(1,int(w * scale))
    new_h = max(1,int(h * scale))

    resized = cv2.resize(
        cropped,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.ones(
        output_size,
        dtype=np.uint8
    ) * 255

    x = (output_size[0] - new_w) // 2
    y = (output_size[1] - new_h) // 2

    canvas[y:y+new_h, x:x+new_w] = resized

    return canvas


def paper_mask(uploaded_file):
    uploaded_file.seek(0)
    im = ImageOps.exif_transpose(Image.open(uploaded_file))
    im.thumbnail((1800,1800))
    rgba = im.convert("RGBA")
    paper = Image.new("RGB",rgba.size,"white")
    paper.paste(rgba,mask=rgba.getchannel("A"))
    gray = np.array(paper.convert("L"))
    dark, light = np.percentile(gray,[2,90])
    dark = min(dark,float(gray.min())+25)
    if light-dark < 25:
        raise ValueError("Not enough contrast. Use dark ink and plain white paper.")
    cutoff = min(95 if dark<70 else 255,dark+.45*(light-dark))
    ink=(gray<cutoff).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(ink)
    if n<2 or ink.mean()>.65:
        raise ValueError("Cannot isolate the letter. Check lighting and crop.")
    keep=stats[:,4]>max(2,stats[1:,4].max()*.015)
    keep[0]=False
    if not keep.any():
        raise ValueError("No letter found.")
    return np.where(keep[labels],0,255).astype(np.uint8)

def stroke_info(img,ch):
    ink=(img<128).astype(np.uint8)
    _,_,w,h=cv2.boundingRect(ink)
    if not h:
        return 0,0
    bottom,top=GLYPH_METRICS.get(ch,(0,700))
    scale=min((top-bottom)/h,850/w)
    dist=cv2.distanceTransform(ink,cv2.DIST_L2,5)
    ridge=dist[(dist>=cv2.dilate(dist,np.ones((3,3),np.uint8))) & (dist>1)]
    return (2*float(np.median(ridge))*scale if ridge.size else 0),scale

def topology(mask):
    contours,tree=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    return (len(contours),int((tree[0,:,3]<0).sum()) if tree is not None else 0)

def match_weight(img,ch,target):
    width,scale=stroke_info(img,ch)
    if not width or not target:
        return img
    radius=int(np.clip(round((width-target)/(2*scale)),-2,4))
    ink=(img<128).astype(np.uint8)
    original=topology(ink)
    for k in range(abs(radius),0,-1):
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1))
        adjusted=(cv2.erode if radius>0 else cv2.dilate)(ink,kernel)
        if topology(adjusted)!=original or adjusted.sum()<.60*ink.sum():
            continue
        candidate=255-255*adjusted
        if radius>0 and ch in FRAGILE and integrity(candidate,ch)>integrity(img,ch)+.25: continue
        if abs(stroke_info(candidate,ch)[0]-target)<abs(width-target):
            return candidate
    return img

MATCH_WEIGHT=True

def preprocess_uploaded_image(uploaded_file, size=None, mask=None):
    # size of the reference letter on the 256x256 canvas (default: STYLE_SIZE slider)
    size = STYLE_SIZE if size is None else size
    pad = max(0, (256 - size) // 2)

    img = paper_mask(uploaded_file) if mask is None else mask
    img = crop_and_center_character(img, padding=pad)

    img = cv2.GaussianBlur(img, (3, 3), 0)

    _, img = cv2.threshold(
        img,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    img = img.astype(np.float32)

    img = (img / 127.5) - 1.0

    return img


# =========================
# CLEAN GENERATED
# =========================

def clean_generated_image(img):

    img = ((img + 1) * 127.5).astype(np.uint8)

    img = cv2.medianBlur(img, 3)

    _, img = cv2.threshold(
        img,
        180,
        255,
        cv2.THRESH_BINARY
    )

    inv = 255 - img

    kernel = np.ones((1,1), np.uint8)

    inv = cv2.morphologyEx(
        inv,
        cv2.MORPH_OPEN,
        kernel
    )

    img = 255 - inv

    return img


# =========================
# EXPORT HELPERS
# =========================

def image_to_png_bytes(img):

    buffer = io.BytesIO()

    Image.fromarray(img).save(
        buffer,
        format="PNG"
    )

    buffer.seek(0)

    return buffer


def create_zip_from_results(results,encoded=None):

    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(
        zip_buffer,
        "w",
        zipfile.ZIP_DEFLATED
    ) as zip_file:

        for i, img in enumerate(results):

            char = EXPORT[i]

            png_buffer = encoded[char] if encoded is not None else image_to_png_bytes(img)

            zip_file.writestr(
                char_file(char),
                png_buffer.getvalue()
            )

    zip_buffer.seek(0)

    return zip_buffer


# =========================
# TTF EXPORT
# =========================

# ---------------------------------------------------------------------------
# Punctuation: not generated by the model. Drawn geometrically with the stroke
# thickness and cap height measured on the generated letters, then exported
# through the same contour pipeline as every other glyph.
# ---------------------------------------------------------------------------
PUNCT_NAMES = {
    ".": "period", ",": "comma", ":": "colon", ";": "semicolon",
    "!": "exclam", "?": "question", "-": "hyphen", "'": "quotesingle",
    '"': "quotedbl", "(": "parenleft", ")": "parenright", "/": "slash",
    "+": "plus", "=": "equal",
}
PUNCT_CHARS = list(PUNCT_NAMES.keys())


def _glyph_mask(img):
    mask = (img < 128).astype(np.uint8) * 255
    num_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for comp in range(1, num_lbl):
        if stats[comp, cv2.CC_STAT_AREA] < MIN_COMPONENT_AREA:
            mask[lbl == comp] = 0
    return mask


def build_punctuation(results):
    """Returns (chars, bitmaps, metrics) for the punctuation glyphs."""
    cap_list = []
    thick_list = []

    for ch in "HEFLTIN":
        if ch in characters:
            mask = _glyph_mask(results[characters.index(ch)])
            rows = np.where(mask.any(axis=1))[0]
            if rows.size:
                cap_list.append(rows.max() - rows.min() + 1)

    for ch in "ILHTEli":
        if ch in characters:
            mask = _glyph_mask(results[characters.index(ch)])
            if mask.any():
                dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
                ridge = dist[dist >= 0.6 * dist.max()]
                if ridge.size:
                    thick_list.append(2.0 * float(np.median(ridge)))

    cap_px = float(np.median(cap_list)) if cap_list else 170.0
    t_px = float(np.median(thick_list)) if thick_list else 18.0
    t_px = min(max(t_px, 6.0), 40.0)

    s = cap_px / 700.0              # pixels per font unit
    size = 640
    x0, y0 = size // 2, int(size * 0.62)   # origin: centre x, baseline y

    def P(xu, yu):
        return (int(round(x0 + xu * s)), int(round(y0 - yu * s)))

    def new():
        return np.full((size, size), 255, np.uint8)

    def line(c, a, b, th=1.0):
        cv2.line(c, P(*a), P(*b), 0, max(2, int(round(t_px * th))), cv2.LINE_8)

    def poly(c, pts, th=1.0):
        arr = np.array([P(*p) for p in pts], np.int32).reshape(-1, 1, 2)
        cv2.polylines(c, [arr], False, 0, max(2, int(round(t_px * th))), cv2.LINE_8)

    r_px = max(3, int(round(t_px * 0.62)))
    r_u = r_px / s

    def dot(c, cx, cy):
        cv2.circle(c, P(cx, cy), r_px, 0, -1, cv2.LINE_8)

    def comma(c, cx=0.0):
        dot(c, cx, r_u)
        poly(c, [(cx + 0.35 * r_u, r_u * 0.3), (cx - 0.1 * r_u, -r_u * 1.3), (cx - 0.9 * r_u, -r_u * 2.3)], 0.8)

    def arc(cx, cy, rx, ry, a0, a1, n=24):
        return [(cx + rx * np.cos(np.radians(a)), cy + ry * np.sin(np.radians(a)))
                for a in np.linspace(a0, a1, n)]

    drawn = {}

    c = new(); dot(c, 0, r_u); drawn["."] = c
    c = new(); comma(c); drawn[","] = c
    c = new(); dot(c, 0, r_u); dot(c, 0, 330); drawn[":"] = c
    c = new(); comma(c); dot(c, 0, 330); drawn[";"] = c
    c = new(); line(c, (0, 700 - t_px / s / 2), (0, 260)); dot(c, 0, r_u); drawn["!"] = c
    c = new()
    poly(c, arc(0, 520, 150, 150, 165, -35) + [(40, 360), (0, 290), (0, 250)])
    dot(c, 0, r_u); drawn["?"] = c
    c = new(); line(c, (-150, 250), (150, 250)); drawn["-"] = c
    c = new(); line(c, (0, 700 - t_px / s / 2), (-25, 520), 0.9); drawn["'"] = c
    c = new()
    line(c, (-55, 700 - t_px / s / 2), (-80, 520), 0.9)
    line(c, (55, 700 - t_px / s / 2), (30, 520), 0.9)
    drawn['"'] = c
    c = new(); poly(c, arc(160, 300, 300, 700, 140, 220)); drawn["("] = c
    c = new(); poly(c, arc(-160, 300, 300, 700, 40, -40)); drawn[")"] = c
    c = new(); line(c, (-120, -80), (120, 740)); drawn["/"] = c
    c = new(); line(c, (-140, 300), (140, 300)); line(c, (0, 160), (0, 440)); drawn["+"] = c
    c = new(); line(c, (-140, 220), (140, 220)); line(c, (-140, 380), (140, 380)); drawn["="] = c

    chars, bitmaps, metrics = [], [], {}
    for ch in PUNCT_CHARS:
        img = drawn[ch]
        rows = np.where((img < 128).any(axis=1))[0]
        top_u = (y0 - rows.min()) / s
        bottom_u = (y0 - (rows.max() + 1)) / s
        chars.append(ch)
        bitmaps.append(img)
        metrics[ch] = (bottom_u, top_u)
    return chars, bitmaps, metrics


def create_ttf_font_bytes(results, spacing=0):

    buffer = io.BytesIO()

    # model characters + geometric punctuation
    p_chars, p_imgs, p_metrics = build_punctuation(results)
    all_chars = list(EXPORT[:len(results)]) + p_chars
    all_imgs = list(results) + p_imgs
    metrics_lookup = {**GLYPH_METRICS, **p_metrics}

    glyph_order = [".notdef", "space"] + [glyph_name(c) for c in all_chars]

    fb = FontBuilder(1024, isTTF=True)

    fb.setupGlyphOrder(glyph_order)

    glyphs = {}
    metrics = {}

    # .notdef
    pen = TTGlyphPen(None)

    pen.moveTo((100, 0))
    pen.lineTo((100, 700))
    pen.lineTo((700, 700))
    pen.lineTo((700, 0))
    pen.closePath()

    glyphs[".notdef"] = pen.glyph()

    metrics[".notdef"] = (800, 0)

    # space
    pen = TTGlyphPen(None)

    glyphs["space"] = pen.glyph()

    metrics["space"] = (400+spacing, 0)

    for i, char in enumerate(all_chars):

        img = all_imgs[i]

        mask = (img < 128).astype(np.uint8) * 255

        kernel = np.ones((1,1), np.uint8)

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

        # remove tiny isolated specks (noise) before measuring the glyph
        num_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        for comp in range(1, num_lbl):
            if stats[comp, cv2.CC_STAT_AREA] < MIN_COMPONENT_AREA:
                mask[lbl == comp] = 0

        coords = np.argwhere(mask > 0)

        pen = TTGlyphPen(None)

        if coords.size > 0:

            y0, x0 = coords.min(axis=0)
            y1, x1 = coords.max(axis=0)

            cropped = mask[y0:y1+1, x0:x1+1]

            cropped = cv2.flip(cropped, 0)

            h, w = cropped.shape

            y_bottom, y_top = metrics_lookup.get(char, (0, 700))

            # scale so the glyph reaches its typographic height
            scale = (y_top - y_bottom) / h

            # very wide glyphs: shrink uniformly instead of overflowing the advance width
            scale = min(scale, 850 / w)

            offset_x = 66 if char in "HIKMNWimnlwıİ" else 50 if char in "OoÖöCGĞÇceç0" else 56
            offset_y = y_bottom

            contours, hierarchy = cv2.findContours(
                cropped,
                cv2.RETR_TREE,
                cv2.CHAIN_APPROX_NONE
            )

            if hierarchy is not None:

                hierarchy = hierarchy[0]

                for idx, contour in enumerate(contours):

                    epsilon = 0.85

                    approx = cv2.approxPolyDP(
                        contour,
                        epsilon,
                        True
                    )

                    if len(approx) < 3:
                        continue

                    points = []

                    for p in approx:

                        x, y = p[0]

                        fx = int(offset_x + x * scale)

                        fy = int(offset_y + y * scale)

                        points.append((fx, fy))

                    # Nesting depth: even = outer outline, odd = hole (counter)
                    depth = 0
                    parent = hierarchy[idx][3]

                    while parent != -1:
                        depth += 1
                        parent = hierarchy[parent][3]

                    # Signed area (y-up): positive = counter-clockwise
                    area = 0
                    for k in range(len(points)):
                        x_a, y_a = points[k]
                        x_b, y_b = points[(k + 1) % len(points)]
                        area += x_a * y_b - x_b * y_a

                    # TrueType: outer contours clockwise, holes counter-clockwise
                    is_hole = depth % 2 == 1

                    if (not is_hole and area > 0) or (is_hole and area < 0):
                        points = points[::-1]

                    # Use implied on-curve midpoints between quadratic controls.
                    start = tuple(round((a+b)/2) for a,b in zip(points[-1],points[0]))
                    pen.moveTo(start)
                    pen.qCurveTo(*points, start)
                    pen.closePath()

            glyphs[glyph_name(char)] = pen.glyph()

            advance_width = int(w * scale + 2 * offset_x)

            advance_width = max(
                190,
                min(1000, advance_width)
            )

            metrics[glyph_name(char)] = (advance_width+spacing, offset_x)

        else:

            glyphs[glyph_name(char)] = pen.glyph()

            metrics[glyph_name(char)] = (700, 0)

    fb.setupCharacterMap({
        32: "space",
        **{ord(c): glyph_name(c) for c in all_chars},
        # if the model has no lowercase letters, map them to the uppercase glyphs
        **{ord(c.lower()): glyph_name(c) for c in characters
           if c.isupper() and c.lower() not in characters}
    })

    fb.setupGlyf(glyphs)

    fb.setupHorizontalMetrics(metrics)

    fb.setupHorizontalHeader(
        ascent=900,
        descent=-300
    )

    fb.setupNameTable({
        "familyName": "GP2 ABCD",
        "styleName": "Regular",
        "uniqueFontIdentifier": "GP2ABCD-Regular",
        "fullName": "GP2 ABCD Regular",
        "psName": "GP2ABCD-Regular",
        "version": "Version 1.0",
    })

    fb.setupOS2(
        sTypoAscender=900,
        sTypoDescender=-300,
        usWinAscent=900,
        usWinDescent=300
    )

    fb.setupPost()

    fb.save(buffer)

    buffer.seek(0)

    return buffer.getvalue()


# =========================
# LOAD MODEL
# =========================


def load_model():

    model_path = os.environ["MODEL_PATH"]

    if not os.path.exists(model_path):

        raise FileNotFoundError(model_path)
    state_dict = torch.load(
        model_path,
        weights_only=True, map_location=device, mmap=True
    )

    # Number of supported characters comes from the checkpoint itself,
    # so both the old A-Z model (26) and the new A-Z + 0-9 model (36) load.
    num_chars = state_dict["char_embedding.weight"].shape[0]

    with torch.device('meta'):
        model = FontGenerator(num_chars=num_chars)
    model.load_state_dict(state_dict, assign=True)

    model.eval()
    model.decoder.to(memory_format=torch.channels_last)

    return model


# =========================
# GENERATE ALPHABET
# =========================

def smooth(a, ch, threshold=.36):
    mask = (cv2.GaussianBlur(a,(0,0),2.0)<threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    mask = (cv2.GaussianBlur(mask.astype(np.float32),(0,0),2.3)>.48).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return np.full_like(mask,255), 100
    areas = stats[:,4]
    keep = areas >= max(32,areas[1:].max()*(.008 if ch in 'ij' else .045))
    keep[0] = False
    ink = keep[labels].astype(np.uint8)
    contours, hier = cv2.findContours(ink,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    holes = 0
    for i,c in enumerate(contours):
        if hier[0,i,3] >= 0:
            if cv2.contourArea(c)<100:
                cv2.drawContours(ink,[c],0,1,-1)
            else:
                holes += 1
    wanted = 2 if ch in 'B8' else int(ch in 'ADOPQRabdegopq069')
    penalty = abs(int(keep.sum())-(2 if ch in 'ij' else 1))
    if ch not in '4g':
        penalty += abs(holes-wanted)
    return 255-ink*255, penalty

# Prefer predictions that survive slight thinning at display sizes.
FRAGILE = "HKMNPRSUWghijmw2"
def integrity(img,ch):
    mask=(img<128).astype(np.uint8)
    if not mask.any(): return 100
    _,_,w,h=cv2.boundingRect(mask)
    cost=0
    for radius,importance in [(0,6),(2,2),(4,.6)]:
        ink=mask if not radius else cv2.erode(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius*2+1,)*2))
        n,_,stats,_=cv2.connectedComponentsWithStats(ink)
        valid=stats[1:,4]>max(24,mask.sum()*.008)
        count=int(valid.sum())
        cost+=importance*abs(count-(2 if ch in 'ij' else 1))
        if count and ch not in 'ij':
            cost+=importance*max(0, .92-stats[1:,3].max()/h)
    if ch in 'OPRg08p':
        parts,outer=topology(mask)
        cost+=7*abs(parts-outer-(2 if ch=='8' else 1))
    if ch in 'WwmM':
        cost+=12*max(0,mask.sum()/(w*h)-.50)
    return cost

def best(samples,ch,processed=None):
    candidates=list(processed) if processed is not None else [smooth(r,ch) for r in samples]
    if ch in FRAGILE and len(samples)>1:
        merged=np.mean(samples,axis=0)
        candidates.extend(smooth(merged,ch,t) for t in (.18,.44,.66))
    if all(penalty for _,penalty in candidates) and ch not in 'ij':
        for threshold in (.56,.74,.86):
            repaired=[smooth(r,ch,threshold) for r in samples]
            if any(not penalty for _,penalty in repaired):
                candidates.extend(repaired)
                break
    consensus=np.mean([im<128 for im,_ in candidates],axis=0)
    def score(pair):
        im,penalty=pair
        ink=im<128
        extra=integrity(im,ch) if ch in FRAGILE else 0
        return penalty+extra+np.abs(ink-consensus).sum()/max(1,ink.sum()+consensus.sum())
    return min(candidates,key=score)[0]

def refine_weight(img, ch, target):
    # Estimate the local pen radius so thin joins survive near heavier stems.
    if ch == "6":
        ink = (img < 128).astype(np.uint8)
        # Reinforce the thin entry stroke without filling the lower loop.
        thick = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        _, y, _, h = cv2.boundingRect(ink)
        cut = y + round(.48*h)
        thick[cut:] = ink[cut:]
        if topology(thick) == topology(ink):
            return 255 - 255*thick
    if ch not in "HKMNPRWgmwn04" or target <= 0:
        return img
    width, scale = stroke_info(img, ch)
    if not width:
        return img
    ink = (img < 128).astype(np.uint8)
    radius = max(2., target / (2 * scale))
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    k = 2 * round(radius * 1.35) + 1
    local = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k,k)))
    excess = cv2.GaussianBlur(np.maximum(local - radius, 0), (0,0), radius*.6)
    for strength in (.58, .32, .16):
        reduced = (dist > .5 + np.minimum(excess * strength, radius*.48)).astype(np.float32)
        mask = (cv2.GaussianBlur(reduced, (0,0), max(.8, radius*.22)) > .48).astype(np.uint8)
        if topology(mask) != topology(ink) or mask.sum() < ink.sum()*.77:
            continue
        candidate = 255 - 255*mask
        if abs(stroke_info(candidate,ch)[0]-target) > abs(width-target)+2:
            continue
        if ch in FRAGILE and integrity(candidate,ch)>integrity(img,ch)+.1:
            continue
        return candidate
    return img

def finish_strokes(img,ch):
    ink=(img<128).astype(np.uint8)
    x,y,w,h=cv2.boundingRect(ink)
    if h<20:return img
    if ch in 'ij':
        n,lab,stats,_=cv2.connectedComponentsWithStats(ink)
        body=1+int(np.argmax(stats[1:,4]))
        ink=(lab==body).astype(np.uint8)
        x,y,w,h=cv2.boundingRect(ink)
        ys,xs=np.where(ink)
        cx=round(np.median(xs[ys<y+.2*h]))
        ink=cv2.copyMakeBorder(ink,round(.5*h),0,0,0,cv2.BORDER_CONSTANT)
        cv2.circle(ink,(cx,round(y+(.29 if ch=="j" else .22)*h)),max(4,round(h*(.072 if ch=="j" else .098))),1,-1)
    elif ch=='1' and w<.45*h:
        # Extend the entry stroke from the observed tip to distinguish 1 from I.
        ink=cv2.copyMakeBorder(ink,0,0,h//3,0,cv2.BORDER_CONSTANT)
        xs=np.where(ink[y:y+max(3,h//12)])[1]
        tip=int(np.median(xs))
        t=int(np.clip(ink.sum()/h,.065*h,.126*h))
        cv2.line(ink,(tip,y+t//2),(tip-round(.23*h),y+round(.24*h)),1,t)
    elif ch in FRAGILE:
        # Keep thin bridges intact and soften isolated spikes.
        for sigma in (2.6,1.6):
            soft=(cv2.GaussianBlur(ink.astype(np.float32),(0,0),sigma)>.47).astype(np.uint8)
            if topology(soft)==topology(ink):
                ink=soft
                break
    if ch in "PRg":
        # Smooth the counter independently of the outside contour.
        if ch in 'PR':
            stem=ink[y+int(.68*h):y+int(.9*h),x:x+max(1,w//3)]
            xs=np.where(stem)[1]
            if xs.size:
                left=x+int(np.median(xs))
                t=max(4,round(.094*h))
                cv2.line(ink,(left,y+t//2),(left,y+h-1-t//2),1,t)
        contours,hier=cv2.findContours(ink,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        holes=[c for i,c in enumerate(contours) if hier[0,i,3]>=0]
        if holes:
            inner=max(holes,key=cv2.contourArea)
            # Stay inside the filled silhouette and retain a minimum wall.
            hull=np.zeros_like(ink)
            cv2.drawContours(hull,[cv2.convexHull(inner)],0,1,-1)
            body=ink.copy()
            cv2.drawContours(body,holes,-1,1,-1)
            clearance=cv2.distanceTransform(body,cv2.DIST_L2,5)
            room=(clearance>h*.084)&(np.arange(ink.shape[0])[:,None]<y+h*.57)
            for _ in range(max(1,round(.054*h))):
                hull |= cv2.dilate(hull,np.ones((3,3),np.uint8)) & room.astype(np.uint8)
            trial=body*(1-hull)
            if topology(trial)==(2,1):ink=trial
    if ch in '0O' and topology(ink)==(2,1):
        # Protect thin sides without closing the counter.
        radius=max(1,round(.025*h))
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)
        if topology(cv2.erode(ink,kernel))!=(2,1):
            thicker=cv2.dilate(ink,kernel)
            if topology(thicker)==(2,1):ink=thicker
    if ch in 'KPRgwWMm10Ojpyl':
        clean=(cv2.GaussianBlur(ink.astype(np.float32),(0,0),max(1.2,h*.028))>.48).astype(np.uint8)
        if topology(clean)==topology(ink):ink=clean
    return 255-255*ink

@torch.inference_mode()
def generate_alphabet(model, uploaded_files, STYLE_SIZE=170, GEN_MODE="Automatic", MATCH_WEIGHT=True, KEEP_REFS=True, PERSONAL=True):
    masks = {c:paper_mask(uploaded_files[c]) for c in "ABCD"}
    refs = []
    for c in 'ABCD':
        uploaded_files[c].seek(0)
        ref = preprocess_uploaded_image(uploaded_files[c],size=STYLE_SIZE,mask=masks[c])
        if np.ptp(ref)==0:
            raise ValueError(f"Letter {c} is blank. Please upload a clearer image.")
        refs.append(ref)
    sizes = [STYLE_SIZE] if GEN_MODE.startswith('Single') else ([140] if GEN_MODE=='Fast' else [110,120,140,170,180,190])
    start = 4 if KEEP_REFS else 0
    def predict(size,indices):
        inputs = []
        for c in 'ABCD':
            uploaded_files[c].seek(0)
            inputs.append(preprocess_uploaded_image(uploaded_files[c],size=size,mask=masks[c]))
        x = torch.from_numpy(np.stack(inputs)).unsqueeze(0).to(device)
        style = model.style_encoder(x).expand(len(indices),-1)
        z = model.fc(torch.cat([style,model.char_embedding.weight[indices]],1)).reshape(len(indices),-1,4,4)
        return torch.cat([model.decoder(t.contiguous(memory_format=torch.channels_last)) for t in z.split(2)])[:,0].cpu().numpy()
    indices=list(range(start,len(characters)))
    predictions=[predict(size,indices) for size in sizes]
    if GEN_MODE=='Fast':
        # Retry fragile letters and predictions with unexpected components.
        samples={i:[a] for i,a in zip(indices,predictions[0])}
        processed={i:[smooth(samples[i][0],characters[i])] for i in indices}
        retry=[i for i in indices if characters[i] in FRAGILE or processed[i][0][1]]
        for size in (170,120):
            if not retry: break
            for i,a in zip(retry,predict(size,retry)):
                samples[i].append(a)
                processed[i].append(smooth(a,characters[i]))
            retry=[i for i in retry if characters[i] in 'KPRgm' or processed[i][-1][1]]
        results=[best(samples[i],characters[i],processed[i]) for i in indices]
    else:
        results = [best(samples,ch) for samples,ch in zip(zip(*predictions),characters[start:])]
    if MATCH_WEIGHT:
        target=np.median([stroke_info(np.where(ref<0,0,255),c)[0] for c,ref in zip("ABCD",refs)])
        results=[match_weight(img,c,target) for c,img in zip(characters[start:],results)]
    results=[finish_strokes(join_breaks(a,ch),ch) for ch,a in zip(characters[start:],results)]
    if PERSONAL:
        results=transfer_style(refs,dict(zip(characters[start:],results)))
    if MATCH_WEIGHT:
        results = [refine_weight(a,c,target) for c,a in zip(characters[start:],results)]
    if KEEP_REFS:
        results[:0] = [np.where(ref<0,0,255).astype(np.uint8) for ref in refs]
    return results


STYLE_SIZE=170
GEN_MODE="Automatic"
KEEP_REFS=True

# Derive Turkish letters without changing the trained class order.
TR_BASE = dict(zip("ÇĞİÖŞÜçğıöşü", "CGIOSUcgIosu"))
EXPORT = characters + "".join(TR_BASE)
for letter, base in TR_BASE.items():
    low, high = GLYPH_METRICS[base]
    GLYPH_METRICS[letter] = ((0, GLYPH_METRICS["n"][1]) if letter=="ı"
        else (low-165,high) if letter in "ÇçŞş" else (low,high+175))

def accent(img, ch):
    x,y,w,h=cv2.boundingRect((img<128).astype(np.uint8))
    if not h: raise ValueError("Empty base")
    shape=img[y:y+h,x:x+w]
    if ch=="ı":
        shape=cv2.resize(shape,(max(1,round(w*.72)),max(1,round(h*.72))))
        return cv2.copyMakeBorder(shape,12,12,12,12,cv2.BORDER_CONSTANT,value=255)
    low,high=GLYPH_METRICS[TR_BASE[ch]]
    u=h/(high-low)
    below=ch in "ÇçŞş"
    extra=round((165 if below else 175)*u)
    a=cv2.copyMakeBorder(shape,12 if below else 12+extra,12+extra if below else 12,14,14,cv2.BORDER_CONSTANT,value=255)
    mid=14+w//2
    t=max(4,round(52*u))
    if below:
        # Anchor the cedilla to the lowest stroke, even on slanted handwriting.
        rows,cols=np.nonzero(shape<128)
        candidates=np.where(rows>=h-1-max(1,round(18*u)))[0]
        anchor=candidates[np.argmin(abs(cols[candidates]-w//2))]
        mid=14+int(cols[anchor])
        points=[(mid,12+int(rows[anchor]))]+[(mid+round(dx*u),11+h+round(dy*u)) for dx,dy in [(0,0),(-24,55),(26,75),(20,110),(-40,138)]]
        cv2.polylines(a,[np.int32(points)],False,0,t)
    elif ch in "Ğğ":
        cv2.ellipse(a,(mid,12+t//2),(max(4,round(118*u)),max(4,round(104*u))),0,0,180,0,t)
    else:
        for dx in ([0] if ch=="İ" else [-104,104]):
            cv2.circle(a,(mid+round(dx*u),12+round(50*u)),max(4,round(50*u)),0,-1)
    return a

def customize(img, weight, angle):
    a=cv2.copyMakeBorder(img,10,10,10,10,cv2.BORDER_CONSTANT,value=255)
    if weight:
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
        a=(cv2.erode if weight>0 else cv2.dilate)(a,kernel,iterations=abs(weight))
    if angle:
        h,w=a.shape
        delta=np.tan(np.deg2rad(angle))
        a=cv2.warpAffine(a,np.float32([[1,-delta,max(0,h*delta)],[0,1,0]]),(w+int(abs(h*delta))+1,h),borderValue=255)
    if np.min(a)>=128: raise ValueError("Empty glyph")
    return a


def png_canvas(img, ch):
    # Same scale and baseline as the TTF. Keep the original ink aspect ratio.
    x,y,w,h=cv2.boundingRect((img<128).astype(np.uint8))
    if not h:
        raise ValueError('Empty glyph')
    low, high=GLYPH_METRICS[ch]
    scale=min((high-low)/h,850/w)*.2
    width,height=max(1,round(w*scale)),max(1,round(h*scale))
    left=(256-width)//2
    top=188-round(.2*low)-height
    tile=np.full((256,256),255,np.uint8)
    tile[top:top+height,left:left+width]=cv2.resize(
        img[y:y+h,x:x+w],(width,height),
        interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
    return tile


def join_breaks(img,ch):
    # Join nearby fragments of normally continuous strokes only.
    if ch not in 'WwKgP01': return img
    mask=(img<128).astype(np.uint8)
    h=cv2.boundingRect(mask)[3]
    if ch in 'W1':
        # Only close vertical interruptions, leaving adjacent stems separate.
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((2*round(h*.08)+1,1),np.uint8))
    for _ in range(3):
        parts=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
        if len(parts)<2: break
        main=max(parts,key=cv2.contourArea)
        a=main[:,0,:]
        shortest=(float('inf'),None,None)
        for part in parts:
            if part is main: continue
            b=part[:,0,:]
            dist=((a[:,None]-b)**2).sum(axis=2)
            i,j=np.unravel_index(dist.argmin(),dist.shape)
            if dist[i,j]<shortest[0]: shortest=(dist[i,j],a[i],b[j])
        dist,u,v=shortest
        if dist>(h*.18)**2: break
        radius=cv2.distanceTransform(mask,cv2.DIST_L2,3)
        width=max(3,round(np.percentile(radius[mask>0],75)*1.55))
        cv2.line(mask,tuple(u),tuple(v),1,width)
    if ch=='w' and topology(mask)==(1,1):
        x,y,w,h=cv2.boundingRect(mask)
        for _ in range(4):
            if mask.sum()<.46*w*h: break
            thinner=cv2.erode(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
            if topology(thinner)!=(1,1): break
            mask=thinner
    return 255-255*mask


def stem_slope(img):
    # Estimate the left stem only in the middle band, away from terminals.
    mask=img<128
    _,top,_,h=cv2.boundingRect(mask.astype(np.uint8))
    rows=np.arange(top+round(.22*h),top+round(.76*h))
    rows=rows[mask[rows].any(axis=1)]
    if len(rows)<max(8,.42*h): return None
    xs=mask[rows].argmax(axis=1)
    slope,offset=np.polyfit(rows,xs,1)
    if abs(slope)>.35 or np.median(abs(xs-slope*rows-offset))>.045*h:
        return None
    return -slope

def transfer_style(refs,generated):
    source={ch:np.where(ref<0,0,255).astype(np.uint8) for ch,ref in zip("ABCD",refs)}
    def proportions(images):
        ratios=[]
        for img in images:
            _,_,w,h=cv2.boundingRect((img<128).astype(np.uint8))
            if h and w: ratios.append(w/h)
        return np.median(ratios) if ratios else 1.
    # Use medians so a single unusually wide letter cannot dominate.
    target=proportions(source.values())
    current=proportions(generated[c] for c in 'EFGHJKLMNOPQRSTUVWXYZ')
    width=float(np.clip(1+.75*(target/current-1),.86,1.16))
    def stems(group,keys):
        return [v for c in keys if (v:=stem_slope(group[c])) is not None]
    ref=stems(source,'BD')
    base=stems(generated,'EFL')
    shear=0.
    if len(ref)==2 and abs(ref[0]-ref[1])<.17 and len(base)>=2:
        shear=float(np.clip(.85*(np.mean(ref)-width*np.median(base)),-.19,.19))
    # Shearing also changes the bounding box. Estimate the final width
    # on the same uppercase sample before rasterizing the whole alphabet.
    projected=[]
    for c in 'EFGHJKLMNOPQRSTUVWXYZ':
        ys,xs=np.nonzero(generated[c]<128)
        if len(xs):
            projected.append((np.ptp(width*xs-shear*ys)+1)/(np.ptp(ys)+1))
    if projected:
        width=float(np.clip(width+(target-np.median(projected))/current,.84,1.20))
    def transform(a):
        h,w=a.shape
        pad=round(h*abs(shear)/2)+3
        matrix=np.float32([[width,-shear,pad+shear*h/2],[0,1,0]])
        result=cv2.warpAffine(a,matrix,(round(w*width)+2*pad,h),borderValue=255)
        if topology((a<128).astype(np.uint8))!=topology((result<128).astype(np.uint8)):
            return a
        return result
    return [transform(a) for a in generated.values()]
