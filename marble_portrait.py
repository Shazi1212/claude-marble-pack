"""Turn any photo into a portrait made of falling glass marbles.

    python3 marble_portrait.py my-photo.jpg            -> my-photo-marbles.png  (the finished picture, a few seconds)
    python3 marble_portrait.py my-photo.jpg --video    -> also my-photo-marbles.mp4 (the marbles falling, 24 s)

Options: --cols 84 (marbles across; more = sharper, slower), --glass 24 (colours of glass), --seconds 24,
         --face (macOS: centre on the face, make it big, and spend more colours on skin), --bright 1.15.
Needs Python 3 with numpy and pillow (pip install numpy pillow); --video also needs ffmpeg.

How it works: the photo is cut to the board and softened to the size of one marble. Every resting place on the
board gets the colour of the photo under it, matched to a small set of glass colours. Then the marbles are dropped
in an order where a marble only lands once the two under it are there, so the picture grows from the floor up.
Each marble knows its place before it falls: the picture is aimed, not found.
"""
import argparse, math, os, subprocess, sys
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

W, H, FPS = 1080, 1920, 30
NIGHT = (7, 9, 14)
X0, Y0, BW, BH = 40, 230, 1000, 1500
GRAVITY, RELEASE_Y, BOUNCE = 2600.0, 120.0, 0.24


FACE_SWIFT = r"""
import Vision; import AppKit
let u = URL(fileURLWithPath: CommandLine.arguments[1])
guard let img = NSImage(contentsOf: u), let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { exit(1) }
let r = VNDetectFaceRectanglesRequest()
try? VNImageRequestHandler(cgImage: cg, options: [:]).perform([r])
for f in (r.results ?? []) { let b = f.boundingBox; print(b.minX, 1 - b.maxY, b.width, b.height) }
"""


def find_face(im):
    """Biggest face as (x, y, w, h) in pixels, using the face finder built into macOS. None elsewhere."""
    import tempfile
    try:
        with tempfile.TemporaryDirectory() as d:
            src, pic = os.path.join(d, 'face.swift'), os.path.join(d, 'pic.jpg')
            open(src, 'w').write(FACE_SWIFT); im.save(pic, quality=90)
            out = subprocess.run(['swift', src, pic], capture_output=True, text=True, timeout=120).stdout.split()
    except Exception:
        return None
    boxes = [tuple(map(float, out[i:i + 4])) for i in range(0, len(out) - 3, 4)]
    if not boxes: return None
    x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
    return x * im.width, y * im.height, w * im.width, h * im.height


def fit_photo(im):
    """The whole photo on the board, nothing cut off: the gaps around it are filled with a blurred copy of it."""
    k = max(BW / im.width, BH / im.height)
    back = im.resize((math.ceil(im.width * k), math.ceil(im.height * k)), Image.LANCZOS)
    x, y = (back.width - BW) // 2, (back.height - BH) // 2
    back = back.crop((x, y, x + BW, y + BH)).filter(ImageFilter.GaussianBlur(40))
    k = min(BW / im.width, BH / im.height)
    front = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    back.paste(front, ((BW - front.width) // 2, (BH - front.height) // 2))
    return back


def read_photo(path, face=False, bright=1.0, whole=False):
    if whole:                                                  # the full picture; the face only guides the colours
        im = fit_photo(ImageOps.exif_transpose(Image.open(path)).convert('RGB'))
        f = find_face(im) if face else None
        im = ImageEnhance.Brightness(im).enhance(bright)
        return ImageEnhance.Color(ImageEnhance.Contrast(im).enhance(1.08)).enhance(1.0), f
    """The photo cut to the board. With face=True the crop is centred on the face, which fills about 40% of the width."""
    im = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    box = None
    if face:
        f = find_face(im.resize((im.width * 1600 // max(im.size), im.height * 1600 // max(im.size))))
        if f:
            k0 = max(im.size) / 1600
            fx, fy, fw, fh = (v * k0 for v in f)
            cw = min(im.width, im.height * BW / BH, fw / .40)                  # crop width in photo pixels
            ch = cw * BH / BW
            cx = min(max(fx + fw / 2 - cw / 2, 0), im.width - cw)
            cy = min(max(fy + fh / 2 - ch * .36, 0), im.height - ch)       # eyes a bit above the middle
            im = im.crop((int(cx), int(cy), int(cx + cw), int(cy + ch)))
            s = BW / cw
            box = ((fx - cx) * s, (fy - cy) * s, fw * s, fh * s)
            print('face found, crop centred on it')
        else:
            print('no face found, using the middle of the photo')
    k = max(BW / im.width, BH / im.height)
    im = im.resize((math.ceil(im.width * k), math.ceil(im.height * k)), Image.LANCZOS)
    x, y = (im.width - BW) // 2, (im.height - BH) // 2
    im = im.crop((x, y, x + BW, y + BH))
    if box: box = (box[0] - x, box[1] - y, box[2], box[3])
    im = ImageEnhance.Brightness(im).enhance(bright)
    return ImageEnhance.Color(ImageEnhance.Contrast(im).enhance(1.08)).enhance(1.0), box


def places(cols):
    D = BW / cols; R = D / 2; ROW = D * math.sqrt(3) / 2
    out, k = [], 0
    while Y0 + BH - R - k * ROW - R >= Y0:
        cy = Y0 + BH - R - k * ROW
        for j in range(cols if k % 2 == 0 else cols - 1):
            out.append((X0 + R + j * D + (R if k % 2 else 0), cy, k, j))
        k += 1
    return np.array(out), R


def colours(im, P, R, glass, face=None, fix=True):
    """One colour per marble from the photo under it, matched to `glass` colours of glass.
    face: the palette spends more of its colours on the face, so skin gets more tones.
    fix: glass colours are corrected so a marble, with its shading, highlight and the dark gaps around it,
    looks on average like the photo did (otherwise the picture comes out about a third too dark and grey)."""
    soft = np.asarray(im.filter(ImageFilter.GaussianBlur(R * .6)), dtype=np.float32)
    px = soft[np.clip((P[:, 1] - Y0).astype(int), 0, BH - 1), np.clip((P[:, 0] - X0).astype(int), 0, BW - 1)]
    train = px
    if face is not None:
        fx, fy, fw, fh = face
        inside = (P[:, 0] - X0 > fx - fw * .1) & (P[:, 0] - X0 < fx + fw * 1.1) & (P[:, 1] - Y0 > fy - fh * .2) & (P[:, 1] - Y0 < fy + fh * 1.15)
        train = np.concatenate([px] + [px[inside]] * 6)                     # the face counts seven times
    q = Image.fromarray(train.astype(np.uint8)[None]).quantize(glass, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal = np.array(q.getpalette()[:glass * 3], dtype=np.float32).reshape(-1, 3)
    idx = np.asarray(Image.fromarray(px.astype(np.uint8)[None]).quantize(palette=q, dither=Image.Dither.NONE))[0]
    target = pal.copy()
    if fix:
        gain, offset = look(R)                                  # lift the brightness only, keep the hue and the
        lum = lambda c: c @ np.array([.299, .587, .114], np.float32)  # colourfulness, or skin turns orange
        need = (lum(target) - lum(offset)) / float(lum(gain))
        pal = need[:, None] + (target - lum(target)[:, None]) * 1.25          # a little colour back for the shading
        over = np.maximum(pal.max(1) - 255, 0)                                # a bright colour that would clip (sky, light skin):
        pal = np.clip(pal - over[:, None], 0, 255)                            # give up some brightness, keep its colour
    return idx, pal


def look(R):
    """How a marble changes a colour on screen: shown = colour * gain + offset (measured on one cell)."""
    D = 2 * R
    cell = D * D * math.sqrt(3) / 2
    c1, a = sprite((255, 255, 255), R * .97, spec=0); c0, _ = sprite((0, 0, 0), R * .97)
    gain = c1.sum((0, 1)) / 255 / cell
    bg = np.array(NIGHT, np.float32) * .62 + 8
    offset = (c0.sum((0, 1)) + bg * (cell - a.sum())) / cell
    return gain, offset


def order(P, cols, rng):
    row, col = P[:, 2].astype(int), P[:, 3].astype(int)
    index = {(r, c): i for i, (r, c) in enumerate(zip(row, col))}
    hill = np.convolve(rng.normal(size=cols + 40), np.ones(17) / 17, 'same')[20:20 + cols] * 22
    key = np.zeros(len(P))
    for i in np.argsort(row, kind='stable'):
        r, c = row[i], col[i]
        k = r + hill[min(c, cols - 1)] + rng.random() * 2.2
        if r:
            under = [(r - 1, c), (r - 1, c + 1)] if r % 2 else [(r - 1, c - 1), (r - 1, c)]
            k = max([k] + [key[index[u]] + .04 for u in under if u in index])
        key[i] = k
    return np.argsort(key, kind='stable')


def sprite(rgb, r, spec=.45):
    s, ss = int(math.ceil(r * 2)) + 2, 4
    y, x = (np.mgrid[0:s * ss, 0:s * ss] + .5) / ss - s / 2
    d = np.hypot(x, y) / r
    a = np.clip((1 - d) * r * 1.2, 0, 1)
    shade = .62 + .5 * np.clip(1 - np.hypot(x + r * .28, y + r * .3) / (r * 1.45), 0, 1)
    spec = np.exp(-(np.hypot(x + r * .36, y + r * .38) / (r * .26)) ** 2) * spec
    rim = np.clip((d - .72) / .28, 0, 1) * .3
    c = np.clip(np.array(rgb, np.float32)[None, None] * (shade - rim)[..., None] + 255 * spec[..., None], 0, 255)
    f = lambda m: m.reshape(s, ss, s, ss, -1).mean((1, 3))
    return f(c * a[..., None]), f(a[..., None])


def stamp(canvas, spr, x, y, alpha=1.0):
    c, a = spr
    s = c.shape[0]
    x0, y0 = int(round(x - s / 2)), int(round(y - s / 2))
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + s, canvas.shape[1]), min(y0 + s, canvas.shape[0])
    if xa >= xb or ya >= yb: return
    aa = a[ya - y0:yb - y0, xa - x0:xb - x0] * alpha
    canvas[ya:yb, xa:xb] = canvas[ya:yb, xa:xb] * (1 - aa) + c[ya - y0:yb - y0, xa - x0:xb - x0] * alpha


def backdrop():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    g = 1 - np.clip(np.hypot((x - 540) / 900, (y - 980) / 1300), 0, 1)
    img = np.array(NIGHT, np.float32)[None, None] + g[..., None] * np.array([16, 19, 28], np.float32)
    inside = (x > X0 - 6) & (x < X0 + BW + 6) & (y > Y0 - 40) & (y < Y0 + BH + 6)
    img[inside] *= .62
    img[inside & ((x < X0 - 2) | (x > X0 + BW + 2) | (y > Y0 + BH + 2))] = (70, 78, 96)
    return img


def save(img, path):
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)


def video(P, col, spr, R, out, seconds, rng):
    n = len(P)
    s = np.linspace(0, 1, n)
    T = .5 + (seconds - 2.5) * (s ** .55)                    # slow start, then the rain
    fall = np.sqrt(2 * (P[:, 1] - RELEASE_Y) / GRAVITY)
    drift = rng.normal(0, 5, n)
    done = T + 2 * GRAVITY * fall * BOUNCE / GRAVITY * (1 + BOUNCE)
    start = T - fall
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                           '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', out],
                          stdin=subprocess.PIPE)
    still = backdrop()
    oa, ob = np.argsort(done), np.argsort(start)
    a = b = 0; live = set()
    for f in range(int(seconds * FPS)):
        t = f / FPS
        while b < n and start[ob[b]] <= t: live.add(int(ob[b])); b += 1
        while a < n and done[oa[a]] <= t:
            i = int(oa[a]); live.discard(i); a += 1; stamp(still, spr[col[i]], P[i, 0], P[i, 1])
        frame = still.copy()
        for i in live:
            if t < T[i]:
                u = T[i] - t; y = P[i, 1] - .5 * GRAVITY * u * (2 * fall[i] - u)
            else:
                v, u, y = GRAVITY * fall[i], t - T[i], P[i, 1]
                for _ in range(2):
                    v *= BOUNCE; d = 2 * v / GRAVITY
                    if u < d: y = P[i, 1] - (v * u - .5 * GRAVITY * u * u); break
                    u -= d
            stamp(frame, spr[col[i]], P[i, 0] + drift[i] * max(0., min(1., (T[i] - t) / .5)), y)
        ff.stdin.write(np.clip(frame, 0, 255).astype(np.uint8).tobytes())
        if f % (FPS * 4) == 0: print(f'{t:.0f}s of {seconds:.0f}s', flush=True)
    ff.stdin.close(); ff.wait()


def main():
    ap = argparse.ArgumentParser(description='Any photo as a portrait of falling marbles.')
    ap.add_argument('photo'); ap.add_argument('--video', action='store_true')
    ap.add_argument('--cols', type=int, default=84); ap.add_argument('--glass', type=int, default=24)
    ap.add_argument('--seconds', type=float, default=24.0)
    ap.add_argument('--face', action='store_true', help='centre on the face and give skin more colours (macOS)')
    ap.add_argument('--bright', type=float, default=1.0, help='brighten the photo first, e.g. 1.15')
    ap.add_argument('--whole', action='store_true', help='use the whole photo, nothing cut off (blurred edges fill the gaps)')
    ap.add_argument('--raw', action='store_true', help='no colour correction (darker, like the first version)')
    ap.add_argument('--out', help='output name without extension')
    o = ap.parse_args()
    base = o.out or os.path.splitext(o.photo)[0] + '-marbles'
    rng = np.random.default_rng(7)
    P, R = places(o.cols)
    im, box = read_photo(o.photo, o.face, o.bright, o.whole)
    col, pal = colours(im, P, R, o.glass, box, not o.raw)
    spr = [sprite(c, R * .97) for c in pal]
    img = backdrop()
    for i in range(len(P)): stamp(img, spr[col[i]], P[i, 0], P[i, 1])
    save(img, base + '.png')
    print(f'{len(P):,} marbles, {o.glass} colours of glass -> {base}.png')
    if o.video:
        k = order(P, o.cols, rng)
        video(P[k], col[k], spr, R, base + '.mp4', o.seconds, rng)
        print('->', base + '.mp4')


if __name__ == '__main__':
    sys.exit(main())
