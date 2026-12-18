"""Usage:
  python fetch_data.py
  python main.py train            HOG + kNN baseline, then fine-tune the CNN (about 10 minutes on a laptop CPU)
  python main.py read line.jpg    read separately written letters from a photo
  python main.py demo
"""
import argparse
import re
from pathlib import Path

import cv2
import numpy as np

import model as M
import segment
from utils import caption, read, save_gif, save_results

WORDS = "باب كتاب قلم بيت شمس قمر نهر جبل مصر علم درس طالب معلم مدرسه وقت صباح مساء لغه عرب سوق طريق سياره قطار مطار ماء خبز ملح سكر ليمون عسل حليب لحم سمك ولد بنت اخ صديق حب سلام صوت ضوء ظل غيم مطر ثلج ذهب فضه خشب زيت ورد ثوب حصان قطه كلب اسد فيل".replace("ء", "").split()


def load(split):
    d = Path("data") / split
    if not d.exists():
        raise SystemExit("Run python fetch_data.py first")
    X, y = [], []
    for p in sorted(d.iterdir(), key=lambda p: int(re.findall(r"\d+", p.name)[0])):
        X.append(cv2.imread(str(p), 0)); y.append(int(re.findall(r"\d+", p.name)[1]) - 1)
    return X, np.array(y)


def write_word(word, X, by, rng):
    """Compose a handwritten line from test-set letters, right to left, on lined grey paper."""
    tiles, x = [], 0
    for ch in word:
        t = X[rng.choice(by[M.LETTERS.index(ch)])]
        xs = np.nonzero((t > 60).any(0))[0]
        t = t[:, xs[0]:xs[-1] + 1]
        tiles.append(t)
    w = sum(t.shape[1] for t in tiles) + 7 * (len(tiles) + 1)
    ink = np.zeros((48, w), np.float32)
    x = w - 7
    for t in tiles:
        y = 8 + int(rng.integers(-3, 4))
        ink[y:y + 32, x - t.shape[1]:x] = np.maximum(ink[y:y + 32, x - t.shape[1]:x], t)
        x -= t.shape[1] + 7
    ink = cv2.resize(ink, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    paper = np.linspace(rng.uniform(200, 245), rng.uniform(170, 245), ink.shape[1])[None]
    return np.clip(paper - ink.clip(0, 255) / 255 * 160 + rng.normal(0, 5, ink.shape), 0, 255).astype(np.uint8)


def read_line(m, grey, lexicon=None):
    boxes, ink = segment.letters(grey)
    if not boxes:
        return "", "", [], ink
    soft = cv2.bitwise_and(255 - grey if np.median(grey) > 127 else grey, ink)
    soft = cv2.normalize(soft, None, 0, 255, cv2.NORM_MINMAX)
    p = M.prob(m, [M.centre(soft, b) for b in boxes])
    raw = "".join(M.LETTERS[i] for i in p.argmax(1))
    best = raw
    if lexicon:  # most probable dictionary word of the same length
        same = [w for w in lexicon if len(w) == len(boxes)]
        if same:
            best = max(same, key=lambda w: sum(np.log(p[i, M.LETTERS.index(c)] + 1e-6) for i, c in enumerate(w)))
    return raw, best, boxes, ink


def train():
    Xa, ya = load("train")
    Xb, yb = load("test")
    A, B = [M.centre(x) for x in Xa], [M.centre(x) for x in Xb]
    base = M.knn(np.stack(list(map(M.hog, A))), ya, np.stack(list(map(M.hog, B))))
    print(f"HOG + kNN: {100 * (base == yb).mean():.1f} %", flush=True)
    m = M.train(A, ya)
    M.save(m)
    p = M.prob(m, B).argmax(1)
    cm = np.zeros((28, 28), int)
    np.add.at(cm, (yb, p), 1)
    off = cm - np.diag(np.diag(cm))
    i, j = np.unravel_index(off.argmax(), off.shape)
    by = [np.where(yb == c)[0] for c in range(28)]
    rng = np.random.default_rng(0)
    n, seg, raw_ok, lex_ok = 400, 0, 0, 0
    for _ in range(n):
        w = WORDS[rng.integers(len(WORDS))]
        raw, lex, boxes, _ = read_line(m, write_word(w, Xb, by, rng), WORDS)
        seg += len(boxes) == len(w); raw_ok += raw == w; lex_ok += lex == w
    save_results({"classes": 28, "train_letters": len(ya), "test_letters": len(yb), "hog_knn_accuracy_pct": round(100 * float((base == yb).mean()), 1), "cnn_accuracy_pct": round(100 * float((p == yb).mean()), 1),
                  "most_confused_pair": f"{M.LETTERS[i]} read as {M.LETTERS[j]} ({off[i, j]} of {cm[i].sum()})", "word_lines": n, "segmentation_right_pct": round(100 * seg / n, 1),
                  "word_accuracy_pct": round(100 * raw_ok / n, 1), "word_accuracy_with_dictionary_pct": round(100 * lex_ok / n, 1)})


def demo():
    from PIL import Image, ImageDraw, ImageFont, features
    m = M.load()
    Xb, yb = load("test")
    by = [np.where(yb == c)[0] for c in range(28)]
    rng, fr = np.random.default_rng(3), []
    font = ImageFont.truetype("DejaVuSans.ttf", 40)
    for w in ("كتاب", "شمس", "طريق", "مدرسه", "صباح", "قلم"):
        g = write_word(w, Xb, by, rng)
        raw, lex, boxes, ink = read_line(m, g, WORDS)
        a = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        for b in boxes:
            cv2.rectangle(a, (b[0] - 3, b[1] - 3), (b[2] + 3, b[3] + 3), (60, 170, 60), 2)
        im = Image.new("RGB", (640, 270), "white")
        a = cv2.resize(a, None, fx=min(1.2, 600 / a.shape[1]), fy=min(1.2, 600 / a.shape[1]))
        im.paste(Image.fromarray(a[:, :, ::-1]), ((640 - a.shape[1]) // 2, 8))
        d = ImageDraw.Draw(im)
        kw = {"direction": "rtl"} if features.check("raqm") else {}
        for x, t, s in ((20, "Letters read", " ".join(raw)), (340, "Word", lex)):
            d.text((x, 190), t, font=ImageFont.truetype("DejaVuSans.ttf", 16), fill=(110, 110, 110))
            d.text((x, 212), s, font=font, fill=(30, 110, 50) if (lex if t == "Word" else raw) == w else (190, 40, 40), **kw)
        fr.append(caption(np.array(im)[:, :, ::-1].copy(), "Segment, classify each letter, look up the word"))
    save_gif(fr, ms=1600, width=640)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "read", "demo"])
    ap.add_argument("photo", nargs="?")
    a = ap.parse_args()
    if a.cmd == "read":
        raw, _, _, _ = read_line(M.load(), cv2.cvtColor(read(a.photo), cv2.COLOR_BGR2GRAY))
        print(raw)
    else:
        train() if a.cmd == "train" else demo()
