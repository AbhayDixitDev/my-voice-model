"""Render the Awaaz logo into every icon format the app needs.

Logo: white speech bubble with teal sound-wave bars, on a teal rounded square.
Outputs (paths relative to awaaz/app):
  res/mipmap-*/ic_launcher.png            legacy launcher icon (Android < 8)
  res/mipmap-*/ic_launcher_foreground.png adaptive-icon foreground (Android 8+)
  res/mipmap-anydpi-v26/ic_launcher.xml   adaptive icon definition
  res/values/ic_launcher_colors.xml       adaptive background colour
  assets/icon.png (256) , assets/icon.ico (16-256)  window + Windows exe icon
  assets/logo.svg                         vector master (for docs / store page)

Run:  python -I awaaz/tools/make_icons.py
"""
from pathlib import Path
from PIL import Image, ImageDraw

APP = Path(__file__).resolve().parents[1] / "app"
TEAL_TOP = (20, 184, 166)     # #14b8a6
TEAL_BOT = (15, 118, 110)     # #0f766e
TEAL_BAR = (13, 148, 136)     # #0d9488
WHITE = (255, 255, 255)
S = 2048                      # master size (supersampled, scaled down with LANCZOS)


def gradient_square(size, radius_frac):
    """Diagonal teal gradient inside a rounded square."""
    grad = Image.new("RGB", (size, size))
    px = grad.load()
    for y in range(size):
        for x in range(size):
            t = (x + y) / (2 * size - 2)
            px[x, y] = tuple(round(a + (b - a) * t) for a, b in zip(TEAL_TOP, TEAL_BOT))
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size - 1, size - 1], radius=int(size * radius_frac), fill=255)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(grad, (0, 0), mask)
    return out


def mark(size, scale):
    """Speech bubble + sound bars, centred; `scale` = bubble width / canvas width."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    bw = size * scale
    bh = bw * 0.74
    cx, cy = size / 2, size / 2 - bh * 0.06
    x0, y0, x1, y1 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
    d.rounded_rectangle([x0, y0, x1, y1], radius=bh * 0.30, fill=WHITE)
    # tail, bottom-left
    tw = bw * 0.20
    d.polygon([(x0 + bw * 0.16, y1 - 2), (x0 + bw * 0.16 + tw, y1 - 2), (x0 + bw * 0.08, y1 + bh * 0.24)], fill=WHITE)
    # sound bars (symmetric), rounded caps
    heights = [0.30, 0.58, 0.82, 0.58, 0.30]
    bar_w = bw * 0.085
    gap = bw * 0.065
    total = len(heights) * bar_w + (len(heights) - 1) * gap
    bx = cx - total / 2
    for h in heights:
        hh = bh * h
        d.rounded_rectangle([bx, cy - hh / 2, bx + bar_w, cy + hh / 2], radius=bar_w / 2, fill=TEAL_BAR)
        bx += bar_w + gap
    return img


def full_icon(size):
    big = gradient_square(S, 0.23)
    big.alpha_composite(mark(S, 0.66))
    return big.resize((size, size), Image.LANCZOS)


def main():
    # legacy launcher + adaptive foreground (108dp canvas, art inside the 72dp safe zone)
    dens = {"mdpi": 1, "hdpi": 1.5, "xhdpi": 2, "xxhdpi": 3, "xxxhdpi": 4}
    fg_master = mark(S, 0.66 * 72 / 108 * 0.95)
    for name, f in dens.items():
        d = APP / "res" / f"mipmap-{name}"
        d.mkdir(parents=True, exist_ok=True)
        full_icon(round(48 * f)).save(d / "ic_launcher.png")
        fg_master.resize((round(108 * f),) * 2, Image.LANCZOS).save(d / "ic_launcher_foreground.png")
    any26 = APP / "res" / "mipmap-anydpi-v26"
    any26.mkdir(parents=True, exist_ok=True)
    (any26 / "ic_launcher.xml").write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">\n'
        '    <background android:drawable="@color/ic_launcher_background" />\n'
        '    <foreground android:drawable="@mipmap/ic_launcher_foreground" />\n'
        '    <monochrome android:drawable="@mipmap/ic_launcher_foreground" />\n'
        '</adaptive-icon>\n', encoding="utf-8")
    vals = APP / "res" / "values"
    vals.mkdir(parents=True, exist_ok=True)
    (vals / "ic_launcher_colors.xml").write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n<resources>\n'
        '    <color name="ic_launcher_background">#0F9488</color>\n</resources>\n', encoding="utf-8")

    # desktop: window icon + multi-size .ico for the exe
    assets = APP / "assets"
    full_icon(256).save(assets / "icon.png")
    full_icon(256).save(assets / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    full_icon(512).save(Path(__file__).resolve().parents[1] / "logo.png")

    (assets / "logo.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">'
        '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#14b8a6"/>'
        '<stop offset="1" stop-color="#0f766e"/></linearGradient></defs>'
        '<rect width="512" height="512" rx="118" fill="url(#g)"/>'
        '<rect x="87" y="129" width="338" height="250" rx="75" fill="#fff"/>'
        '<path d="M141 377h68l-95 82z" fill="#fff"/>'
        '<g fill="#0d9488"><rect x="154" y="216" width="29" height="76" rx="14.5"/><rect x="205" y="181" width="29" height="146" rx="14.5"/>'
        '<rect x="256" y="150" width="29" height="208" rx="14.5" transform="translate(-14.5 0)"/>'
        '<rect x="293" y="181" width="29" height="146" rx="14.5"/><rect x="344" y="216" width="29" height="76" rx="14.5"/></g></svg>',
        encoding="utf-8")
    print("icons written under", APP)


if __name__ == "__main__":
    main()
