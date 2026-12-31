"""Render the README hero card from saved benchmark results."""

import csv
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
S = 2
W, H = 1200, 500
FONT_CANDIDATES = [os.environ.get("HERO_FONT", "")]
BG = "#0B1220"
PANEL = "#131E31"
BORDER = "#25344C"
TRACK = "#223049"
WHITE = "#F4F7FB"
MUTED = "#AAB8CC"
TEAL = "#3DDCB4"
BLUE = "#7AA2FF"
CORAL = "#FF9B7A"


def load(repo, name):
    with open(ROOT / "results" / name, newline="") as f:
        return list(csv.DictReader(f))


def one(rows, **kw):
    found = [r for r in rows if all(str(r[k]) == str(v) for k, v in kw.items())]
    assert len(found) == 1, (kw, len(found))
    return found[0]


def pct(v: float, digits: int | None = None) -> str:
    if digits is None:
        return f"{v:.1f}".removesuffix(".0") + "%"
    return f"{v:.{digits}f}%"


_fonts = {}


def font(size, weight=400):
    key = (size, weight)
    if key not in _fonts:
        from matplotlib import font_manager

        inter = [
            entry.fname
            for entry in font_manager.fontManager.ttflist
            if entry.name == "Inter"
            and "VariableFont" in entry.fname
            and "Italic" not in entry.fname
        ]
        candidates = (
            FONT_CANDIDATES
            + inter
            + [
                font_manager.findfont(
                    font_manager.FontProperties(
                        family="DejaVu Sans", weight="bold" if weight >= 600 else "normal"
                    )
                )
            ]
        )
        selected = next(p for p in candidates if p and Path(p).is_file())
        f = ImageFont.truetype(selected, round(size * S))
        try:
            axes = f.get_variation_axes()
        except OSError:
            axes = []  # Static fonts have no variation axes.
        vals = []
        for a in axes:
            name = a["name"].decode() if isinstance(a["name"], bytes) else a["name"]
            vals.append(weight if "Weight" in name else min(max(size, a["minimum"]), a["maximum"]))
        if axes:
            f.set_variation_by_axes(vals)
        _fonts[key] = f
    return _fonts[key]


class Card:
    def __init__(self, idx, repo, title, takeaway, chart_title, legend):
        self.repo = repo
        self.im = Image.new("RGB", (W * S, H * S), BG)
        self.d = ImageDraw.Draw(self.im)
        self.texts = []
        self.rect((36, 30, 64, 34), TEAL, 2)
        self.text(74, 32, f"LOCAL AI ENGINEERING   /   {idx:02d}", 13, TEAL, 700, "lm")
        badge = "CPU-ONLY BENCHMARK"
        bw = self.width(badge, 12, 700) + 30
        self.rect((1164 - bw, 19, 1164, 45), PANEL, 13, BORDER)
        self.text(1164 - bw / 2, 32, badge, 12, MUTED, 700, "mm")
        self.text(36, 77, title, 46, WHITE, 750, "lm", limit=1128)
        self.text(36, 124, takeaway, 21, MUTED, 400, "lm", limit=1128)
        self.rect((36, 158, 382, 472), PANEL, 16, BORDER)
        self.rect((398, 158, 1164, 472), PANEL, 16, BORDER)
        self.text(422, 184, chart_title, 18, WHITE, 650, "lm", limit=718)
        x = 422
        if legend:
            for label, color in legend:
                self.rect((x, 207, x + 11, 218), color, 3)
                self.text(x + 18, 213, label, 14, MUTED, 500, "lm")
                x += 18 + self.width(label, 14, 500) + 24
        self.legend = bool(legend)

    def width(self, s, size, weight=400):
        return self.d.textlength(s, font=font(size, weight)) / S

    def text(self, x, y, s, size=16, color=WHITE, weight=400, anchor="lm", limit=None):
        if limit is not None and self.width(s, size, weight) > limit:
            print(
                f"WARNING {self.repo}: text too wide ({self.width(s, size, weight):.1f}>{limit}): {s}"
            )
        self.d.text((x * S, y * S), s, font=font(size, weight), fill=color, anchor=anchor)

    def rect(self, box, fill, r=0, outline=None):
        b = tuple(round(v * S) for v in box)
        if r:
            self.d.rounded_rectangle(
                b, radius=round(r * S), fill=fill, outline=outline, width=S if outline else 1
            )
        else:
            self.d.rectangle(b, fill=fill, outline=outline)

    def line(self, box, fill=BORDER, width=1):
        self.d.line(tuple(round(v * S) for v in box), fill=fill, width=round(width * S))

    def stats(self, a, b):
        for i, (value, label, sub, color) in enumerate([a, b]):
            y = 158 + i * 157
            self.text(58, y + 48, value, 50, color, 750, "lm", limit=302)
            self.text(58, y + 96, label, 18, WHITE, 600, "lm", limit=302)
            self.text(58, y + 123, sub, 14, MUTED, 400, "lm", limit=302)
        self.line((58, 315, 360, 315))

    def bar(self, x, y, w, h, value, maximum, color):
        self.rect((x, y - h / 2, x + w, y + h / 2), TRACK, h / 2 if h >= 4 else 0)
        if value > 0:
            self.rect((x, y - h / 2, x + max(w * value / maximum, h), y + h / 2), color, h / 2)
        # A zero value is shown as an empty track and labeled 0%.

    def save(self, alt):
        out = ROOT / "docs" / "assets" / "hero.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        mask = Image.new("L", self.im.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle(
            (0, 0, W * S - 1, H * S - 1), radius=22 * S, fill=255
        )
        im = self.im.convert("RGBA")
        im.putalpha(mask)
        im.save(out, optimize=True)
        if out.stat().st_size >= 500_000:
            im = im.resize((W, H), Image.Resampling.LANCZOS)
            im.save(out, optimize=True)
        print(self.repo, im.size, out.stat().st_size)


def main() -> None:
    """Generate the hero image without running or loading a model."""
    rows = load("small-model-finetune", "summary.csv")
    arms = [
        ("base_zero", "0.5B", "zero-shot"),
        ("base_few", "0.5B", "two-shot"),
        ("lora", "0.5B LoRA", "fine-tuned"),
        ("qwen7b_zero", "Qwen2.5 7B", "zero-shot"),
        ("qwen7b_few", "Qwen2.5 7B", "two-shot"),
    ]

    def value(arm: str, split: str) -> float:
        return float(one(rows, arm=arm, split=split)["exact_match"]) * 100

    c = Card(
        9,
        "small-model-finetune",
        "Small-Model Fine-Tuning",
        "LoRA excelled on familiar wording, but its accuracy collapsed on unseen phrasing.",
        "Strict exact match on synthetic messages (24 per split)",
        [("Familiar wording", BLUE), ("Unseen wording", TEAL)],
    )
    c.stats(
        (
            pct(value("lora", "test")),
            "LoRA on familiar wording",
            "Best of five arms on the regular test set",
            TEAL,
        ),
        (
            pct(value("lora", "test_shifted")),
            "LoRA on unseen wording",
            f"7B with two examples: {pct(value('qwen7b_few', 'test_shifted'))}",
            CORAL,
        ),
    )
    # Five groups need tighter spacing so adjacent labels and bars do not collide.
    top, bottom = 232, 462
    step = (bottom - top) / len(arms)
    for i, (arm, label, sub) in enumerate(arms):
        cy = top + step * (i + 0.5)
        c.text(422, cy - 9, label, 16, WHITE, 600, "lm", limit=155)
        c.text(422, cy + 10, sub, 12, MUTED, 400, "lm", limit=155)
        for j, (split, color) in enumerate((("test", BLUE), ("test_shifted", TEAL))):
            v = value(arm, split)
            by = cy + (j - 0.5) * 17
            c.bar(578, by, 490, 12, v, 100, color)
            c.text(1140, by, pct(v), 13, WHITE, 650, "rm")
    c.save("Small-model fine-tuning results")


if __name__ == "__main__":
    main()
