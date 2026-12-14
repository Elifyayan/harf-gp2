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


def create_zip_from_results(results):

    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(
        zip_buffer,
        "w",
        zipfile.ZIP_DEFLATED
    ) as zip_file:

        for i, img in enumerate(results):

            char = characters[i]

            png_buffer = image_to_png_bytes(img)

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


def create_ttf_font_bytes(results):

    buffer = io.BytesIO()

    # model characters + geometric punctuation
    p_chars, p_imgs, p_metrics = build_punctuation(results)
    all_chars = list(characters) + p_chars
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

    metrics["space"] = (400, 0)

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

            offset_x = 56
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

            advance_width = int(w * scale + 112)

            advance_width = max(
                190,
                min(1000, advance_width)
            )

            metrics[glyph_name(char)] = (advance_width, 56)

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

def smooth(a, ch):
    mask = (cv2.GaussianBlur(a,(0,0),2.0)<.36).astype(np.uint8)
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

def best(samples,ch):
    candidates = [smooth(r,ch) for r in samples]
    consensus = np.mean([im<128 for im,_ in candidates],axis=0)
    def score(pair):
        im, penalty = pair
        ink = im<128
        return penalty + np.abs(ink-consensus).sum()/max(1,ink.sum()+consensus.sum())
    return min(candidates,key=score)[0]

@torch.inference_mode()
def generate_alphabet(model, uploaded_files, STYLE_SIZE=170, GEN_MODE="Automatic", MATCH_WEIGHT=True, KEEP_REFS=True):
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
    predictions = []
    for size in sizes:
        inputs = []
        for c in 'ABCD':
            uploaded_files[c].seek(0)
            inputs.append(preprocess_uploaded_image(uploaded_files[c],size=size,mask=masks[c]))
        x = torch.from_numpy(np.stack(inputs)).unsqueeze(0).to(device)
        style = model.style_encoder(x).expand(len(characters),-1)
        z = model.fc(torch.cat([style,model.char_embedding.weight],1)).reshape(len(characters),-1,4,4)
        predictions.append(torch.cat([model.decoder(t.contiguous(memory_format=torch.channels_last)) for t in z[start:].split(2)])[:,0].cpu().numpy())
    results = [best(samples,ch) for samples,ch in zip(zip(*predictions),characters[start:])]
    if MATCH_WEIGHT:
        target=np.median([stroke_info(np.where(ref<0,0,255),c)[0] for c,ref in zip("ABCD",refs)])
        results=[match_weight(img,c,target) for c,img in zip(characters[start:],results)]
    if KEEP_REFS:
        results[:0] = [np.where(ref<0,0,255).astype(np.uint8) for ref in refs]
    return results


STYLE_SIZE=170
GEN_MODE="Automatic"
KEEP_REFS=True

