"""Plotting helpers for PyTorch Episode 14 (text to numbers: tokens and embeddings).

Every function here only draws. act() and the reveal helpers log the time of each big moment to
Videos/clip_marks/ep14.csv.
"""
import os
import textwrap
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import display

GOLD, GREY, INK, PALE = "#f2b705", "#8a919c", "#16181d", "#c9d6e8"
DARK, NEON, HOT, SKY = "#0f1115", "#39d98a", "#ff5a5a", "#6cb6ff"
DIM, VIOLET = "#2a2f38", "#b48cff"
plt.rcParams["font.family"] = ["DejaVu Sans", "Nirmala UI", "Microsoft YaHei", "Malgun Gothic"]

_MARKS = Path.home() / "Videos" / "clip_marks" / "ep14.csv"
_QUIET = os.environ.get("OS_QUIET") == "1"  # test runs: no marks, no pauses


def _mark(moment):
    """Notes the clock time of a big moment (one line in a CSV file)."""
    if _QUIET:
        return
    try:
        _MARKS.parent.mkdir(parents=True, exist_ok=True)
        new = not _MARKS.exists()
        with open(_MARKS, "a", encoding="utf-8") as f:
            if new:
                f.write("time,moment\n")
            f.write(f"{datetime.now().isoformat(timespec='seconds')},{moment}\n")
    except OSError:
        pass


def _pause(seconds):
    if not _QUIET:
        time.sleep(seconds)


def _frames(n):
    return 1 if _QUIET else n


def _show(fig, handle=None):
    """Shows a figure, or replaces the one already on screen (handle)."""
    if handle is None:
        handle = display(fig, display_id=True)
    else:
        handle.update(fig)
    plt.close(fig)
    return handle


def _ease(t):
    return 1 - (1 - t) ** 3


def _dark(ax):
    ax.set_facecolor(DARK)
    ax.tick_params(colors=PALE, labelsize=12)
    for side in ax.spines.values():
        side.set_visible(False)


def _card(width, height):
    fig = plt.figure(figsize=(width, height), facecolor=DARK)
    fig.add_axes([0, 0, 1, 1]).axis("off")
    return fig


def _shown(piece):
    """A token as it is drawn: spaces as a middle dot, so a leading space is visible."""
    return piece.replace(" ", "·").replace("\n", "\\n").replace("\t", "\\t") or "∅"


# ---------------------------------------------------------------- acts and reveals

def act(number, title, line=""):
    """A full-width card that opens an act."""
    _mark(f"ACT {number} · {title}")
    fig = _card(16, 4.2)
    fig.text(0.5, 0.70, f"ACT {number}", ha="center", color=GOLD, fontsize=30, fontweight="bold")
    fig.text(0.5, 0.40, title.upper(), ha="center", color="white", fontsize=44, fontweight="bold")
    if line:
        fig.text(0.5, 0.14, line, ha="center", color=PALE, fontsize=19)
    _show(fig)


def reveal(label, value, note="", start=0, colour=NEON):
    """One big count, counting up in the middle of a dark card."""
    _mark(f"REVEAL · {label}")
    handle = None
    n = _frames(30)
    for i in range(1, n + 1):
        v = start + (value - start) * _ease(i / n)
        fig = _card(16, 5.6)
        fig.text(0.5, 0.80, label, ha="center", color=PALE, fontsize=24)
        fig.text(0.5, 0.36, f"{int(round(v)):,}", ha="center", va="center", color=colour, fontsize=120,
                 fontweight="bold")
        if note and i == n:
            fig.text(0.5, 0.07, note, ha="center", color="white", fontsize=19)
        handle = _show(fig, handle)
        _pause(0.045)


def reveal_board(rows, title, unit=""):
    """Bars that grow together: rows = [(name, count, colour), ...]."""
    _mark(f"REVEAL · {title}")
    top = max(max(v for _, v, _ in rows), 1)
    handle = None
    n = _frames(30)
    for i in range(1, n + 1):
        t = _ease(i / n)
        fig, ax = plt.subplots(figsize=(16, 1.6 + 0.95 * len(rows)), facecolor=DARK)
        ax.set_facecolor(DARK)
        for k, (name, value, colour) in enumerate(rows):
            ax.barh(k, value / top * t, color=colour, height=0.62)
            ax.text(value / top * t + 0.008, k, f"{int(round(value * t)):,}{unit}", va="center", color="white",
                    fontsize=24, fontweight="bold")
            ax.text(-0.01, k, name, va="center", ha="right", color="white", fontsize=18)
        ax.set_xlim(0, 1.25)
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.axis("off")
        ax.set_title(title, color=PALE, fontsize=22, pad=14)
        fig.subplots_adjust(left=0.30, right=0.97, top=0.86, bottom=0.04)
        handle = _show(fig, handle)
        _pause(0.045)


# ---------------------------------------------------------------- Act 0 and Act 1: text to tokens

def photo_numbers(photo, row=12, cols=(8, 16)):
    """The photo, and one strip of it as the numbers the network really sees."""
    _mark("PHOTO = NUMBERS")
    grey = photo.detach().float().reshape(28, 28).numpy()
    fig = plt.figure(figsize=(16, 6.2), facecolor=DARK)
    ax = fig.add_axes([0.03, 0.08, 0.30, 0.84])
    ax.imshow(grey, cmap="gray", vmin=0, vmax=255)
    ax.add_patch(plt.Rectangle((cols[0] - 0.5, row - 0.5), cols[1] - cols[0], 1, fill=False, ec=GOLD, lw=3))
    ax.set_xticks([])
    ax.set_yticks([])
    strip = fig.add_axes([0.38, 0.30, 0.60, 0.30])
    values = grey[row, cols[0]:cols[1]]
    strip.imshow(values[None], cmap="gray", vmin=0, vmax=255, aspect="auto")
    for k, v in enumerate(values):
        strip.text(k, 0, f"{int(v)}", ha="center", va="center", fontsize=22, fontweight="bold",
                   color=GOLD if v < 128 else INK)
    strip.set_xticks([])
    strip.set_yticks([])
    fig.text(0.68, 0.78, f"a photo is already numbers: 28 × 28 = {28 * 28} of them", ha="center",
             color="white", fontsize=22)
    fig.text(0.68, 0.16, f"row {row}, pixels {cols[0]} to {cols[1] - 1}  ·  0 = black, 255 = white",
             ha="center", color=PALE, fontsize=16)
    _show(fig)


def char_codes(text, stoi, title="Every character gets a number"):
    """One box per character: the character on top, its number below."""
    _mark(f"CHAR CODES · {text}")
    n = len(text)
    fig = _card(16, 4.2)
    fig.text(0.5, 0.86, title, ha="center", color=PALE, fontsize=22)
    w = min(0.09, 0.92 / n)
    left = 0.5 - w * n / 2
    for k, c in enumerate(text):
        x = left + w * (k + 0.5)
        fig.add_artist(plt.Rectangle((x - w * 0.45, 0.42), w * 0.9, 0.30, transform=fig.transFigure,
                                         fc=DIM, ec=GREY, lw=1.5))
        fig.text(x, 0.57, _shown(c), ha="center", va="center", color="white", fontsize=34, fontweight="bold")
        fig.text(x, 0.28, str(stoi[c]), ha="center", va="center", color=GOLD, fontsize=26, fontweight="bold")
    fig.text(0.5, 0.08, "the number is only a seat number: it says nothing about the letter",
             ha="center", color=PALE, fontsize=17)
    _show(fig)


def cut_sizes(rows, title):
    """rows = [(name, vocabulary size, tokens per message)]: two bar charts side by side."""
    _mark(f"CUTS · {title}")
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 1.9 + 0.9 * len(rows)), facecolor=DARK)
    colours = [SKY, GOLD, NEON, VIOLET, HOT]
    for ax, col, label in ((a, 1, "different tokens (vocabulary)"), (b, 2, "tokens in one message")):
        _dark(ax)
        values = [r[col] for r in rows]
        ax.barh(range(len(rows)), values, color=colours[:len(rows)], height=0.6)
        for k, v in enumerate(values):
            ax.text(v, k, f"  {v:,.0f}", va="center", color="white", fontsize=18, fontweight="bold")
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], color="white", fontsize=16)
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.set_xlim(0, max(values) * 1.35)
        ax.set_xticks([])
        ax.set_title(label, color=PALE, fontsize=18)
    fig.suptitle(title, color="white", fontsize=22)
    fig.tight_layout()
    _show(fig)


def zipf(top, label=8):
    """Word counts from most to least used, on log scales; the first few words named."""
    _mark("ZIPF")
    counts = [c for _, c in top]
    fig, ax = plt.subplots(figsize=(14, 6.4), facecolor=DARK)
    _dark(ax)
    ranks = np.arange(1, len(counts) + 1)
    ax.loglog(ranks, counts, color=NEON, lw=3)
    named = [(r + 1, w, c) for r, (w, c) in enumerate(top[:60]) if w.isalpha()][:label]
    for j, (r, w, c) in enumerate(named):
        ax.annotate(w, (r, c), xytext=(r * 1.05, c * (2.6 if j % 2 else 0.38)), color=GOLD, fontsize=15,
                    ha="center", arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.8})
    once = int(np.argmax(np.array(counts) == 1)) + 1
    ax.axvspan(once, len(counts), color=HOT, alpha=0.18)
    ax.text(np.sqrt(once * len(counts)), max(counts) / 3, "seen\nonce", color=HOT, fontsize=18, ha="center")
    ax.set_xlabel("word rank (1 = most used)", color=PALE, fontsize=14)
    ax.set_ylabel("times in the practice book", color=PALE, fontsize=14)
    ax.set_title("A few words are everywhere; most words are rare", color="white", fontsize=20)
    ax.grid(color=DIM, lw=1, which="both")
    fig.tight_layout()
    _show(fig)


def chips(rows, title):
    """rows = [(label, [piece, piece, ...]), ...]: every piece drawn as a coloured chip."""
    _mark(f"CHIPS · {title}")
    colours = [SKY, GOLD, NEON, VIOLET, HOT, "#4fd1c5"]
    lines = []
    for label, pieces in rows:
        line, width = [], 0
        for p in pieces:
            w = 0.35 + 0.24 * len(_shown(p))
            if width + w > 13.4 and line:
                lines.append((label, line))
                label, line, width = "", [], 0
            line.append((p, w))
            width += w + 0.12
        lines.append((label, line))
    fig = plt.figure(figsize=(16, 1.4 + 0.9 * len(lines)), facecolor=DARK)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, 16)
    ax.set_ylim(len(lines) + 0.9, -0.2)
    ax.text(8, 0.25, title, ha="center", va="center", color=PALE, fontsize=20)
    k = 0
    for y, (label, line) in enumerate(lines, start=1):
        ax.text(2.3, y, label, ha="right", va="center", color="white", fontsize=16)
        x = 2.5
        for p, w in line:
            ax.add_patch(plt.Rectangle((x, y - 0.32), w, 0.64, color=colours[k % len(colours)], alpha=0.85))
            ax.text(x + w / 2, y, _shown(p), ha="center", va="center", color=INK, fontsize=17,
                    fontweight="bold")
            x += w + 0.12
            k += 1
    _show(fig)


def token_tax(counts, names=("English", "Hinglish", "Hindi")):
    """counts = [[english, hinglish, hindi], ...], one row per message: grouped bars, then the totals."""
    _mark("TOKEN TAX")
    counts = np.array(counts)
    colours = [SKY, GOLD, HOT]
    handle = None
    n = _frames(30)
    for i in range(1, n + 1):
        t = _ease(i / n)
        fig, (a, b) = plt.subplots(1, 2, figsize=(16, 6.4), facecolor=DARK,
                                   gridspec_kw={"width_ratios": [2.2, 1]})
        _dark(a)
        _dark(b)
        x = np.arange(len(counts))
        for k, (name, colour) in enumerate(zip(names, colours)):
            a.bar(x + (k - 1) * 0.27, counts[:, k] * t, width=0.25, color=colour, label=name)
            for xx, v in zip(x, counts[:, k]):
                a.text(xx + (k - 1) * 0.27, v * t + 0.4, f"{int(round(v * t))}", ha="center", color="white",
                       fontsize=13, fontweight="bold")
        a.set_xticks(x, [f"message {k + 1}" for k in x], color="white", fontsize=14)
        a.set_ylim(0, counts.max() * 1.25)
        a.set_yticks([])
        a.legend(facecolor=DARK, edgecolor=GREY, labelcolor="white", fontsize=14, loc="upper right")
        a.set_title("the same message, three ways: Qwen 3.5's tokens", color="white", fontsize=18)
        totals = counts.sum(axis=0)
        b.bar(range(3), totals * t, color=colours, width=0.6)
        for k, v in enumerate(totals):
            b.text(k, v * t + 1, f"{int(round(v * t))}", ha="center", color="white", fontsize=24,
                   fontweight="bold")
        b.set_xticks(range(3), names, color="white", fontsize=15)
        b.set_ylim(0, totals.max() * 1.25)
        b.set_yticks([])
        b.set_title("all five together", color="white", fontsize=18)
        fig.tight_layout()
        handle = _show(fig, handle)
        _pause(0.045)


# ---------------------------------------------------------------- Act 2: tokens to vectors

def one_hot(matrix, names):
    """A one-hot matrix: one row per token, one column per vocabulary entry; the single 1 marked."""
    _mark("ONE-HOT")
    m = matrix.detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(16, 1.8 + 0.8 * len(names)), facecolor=DARK)
    _dark(ax)
    ax.imshow(m, cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    for r, c in zip(*np.nonzero(m)):
        ax.axvline(c, ymin=1 - (r + 1) / len(names), ymax=1 - r / len(names), color=GOLD, lw=4)
        ax.text(c, r, f"  1 at column {c:,}", color=GOLD, va="center", fontsize=14, fontweight="bold")
    ax.set_yticks(range(len(names)), names, color="white", fontsize=16)
    ax.set_xticks([0, m.shape[1] - 1], ["0", f"{m.shape[1] - 1:,}"], color=PALE)
    ax.set_title(f"{len(names)} tokens × {m.shape[1]:,} columns: {int(m.sum())} ones, "
                 f"{int(m.size - m.sum()):,} zeros", color="white", fontsize=19)
    fig.tight_layout()
    _show(fig)


def word_map(model, vocab, show, title="Where the model put each word (2 numbers per word)"):
    """The 2-number table as a map: every word a grey dot; chosen words named, red if they push
    towards spam, blue if towards normal; the line where the two answers tie."""
    _mark("WORD MAP")
    xy = model.table.weight.detach().cpu().numpy()
    w = model.out.weight.detach().cpu().numpy()
    b = model.out.bias.detach().cpu().numpy()
    d, d0 = w[1] - w[0], b[1] - b[0]
    fig, ax = plt.subplots(figsize=(14, 9), facecolor=DARK)
    _dark(ax)
    ax.scatter(xy[2:, 0], xy[2:, 1], s=6, color=GREY, alpha=0.35)
    pts = np.array([xy[vocab[s]] for s in show])
    lo, hi = pts.min(axis=0) - 0.8, pts.max(axis=0) + 0.8
    for s, (x, y) in zip(show, pts):
        spam = (d @ np.array([x, y]) + d0) > 0
        ax.scatter([x], [y], s=70, color=HOT if spam else SKY, zorder=3)
        ax.text(x, y + 0.12, s, color=HOT if spam else SKY, fontsize=17, fontweight="bold", ha="center")
    xs = np.linspace(lo[0], hi[0], 50)
    if abs(d[1]) > 1e-6:
        ax.plot(xs, -(d[0] * xs + d0) / d[1], color=GOLD, lw=2, ls="--", label="spam = normal")
        ax.legend(facecolor=DARK, edgecolor=GREY, labelcolor="white", fontsize=14, loc="lower right")
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xlabel("number 1", color=PALE, fontsize=14)
    ax.set_ylabel("number 2", color=PALE, fontsize=14)
    ax.set_title(title, color="white", fontsize=20)
    ax.grid(color=DIM, lw=1)
    fig.tight_layout()
    _show(fig)


def neighbours(rows, title):
    """rows = [(word, [neighbour, ...]), ...]: a table card."""
    _mark(f"NEIGHBOURS · {title}")
    height = 1.6 + 0.85 * len(rows)
    fig = _card(16, height)
    fig.text(0.5, 1 - 0.6 / height, title, ha="center", color=PALE, fontsize=21)
    for k, (word, near) in enumerate(rows):
        y = 1 - (1.45 + 0.85 * k) / height
        fig.text(0.18, y, _shown(word), ha="right", va="center", color=GOLD, fontsize=22, fontweight="bold")
        fig.text(0.20, y, "→   " + "   ".join(_shown(n) for n in near), va="center", color="white",
                 fontsize=19)
    _show(fig)


def padding_trap(models, X, texts, k):
    """Message k's spam chance in the padded batch and alone, for every model. models = {name: model}."""
    _mark("PADDING TRAP")
    names = list(models)
    rows = []
    for name in names:
        m = models[name]
        m.eval()
        with torch.no_grad():
            p = torch.softmax(m(X[k:k + 1]), 1)[0, 1].item()
            q = torch.softmax(m(X[k][X[k] != 0][None]), 1)[0, 1].item()
        rows.append((name, p, q))
    fig, ax = plt.subplots(figsize=(16, 2.8 + 1.3 * len(rows)), facecolor=DARK)
    _dark(ax)
    for j, (name, p, q) in enumerate(rows):
        ax.barh(j - 0.18, p, height=0.34, color=SKY)
        ax.barh(j + 0.18, q, height=0.34, color=HOT)
        ax.text(p + 0.01, j - 0.18, f"in the padded batch: {p:.1%}", va="center", color="white", fontsize=16)
        ax.text(q + 0.01, j + 0.18, f"alone: {q:.1%}", va="center", color="white", fontsize=16)
    ax.axvline(0.5, color=GOLD, ls="--", lw=2)
    ax.text(0.5, -0.75, "spam above 50%", color=GOLD, fontsize=13, ha="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color="white", fontsize=16)
    ax.set_xlim(0, 1.45)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylim(len(rows) - 0.4, -0.9)
    ax.set_title("The same message, with and without its padding\n" + textwrap.shorten(texts[k], 100),
                 color="white", fontsize=17)
    fig.tight_layout()
    _show(fig)


def shuffled(pairs, title="Same words, new order"):
    """pairs = [(text, spam chance), ...]: one line each."""
    _mark("SHUFFLE")
    height = 1.8 + 1.0 * len(pairs)
    fig = _card(16, height)
    fig.text(0.5, 1 - 0.65 / height, title, ha="center", color=PALE, fontsize=22)
    for k, (text, p) in enumerate(pairs):
        y = 1 - (1.6 + 1.0 * k) / height
        fig.text(0.05, y, textwrap.shorten(text, 62), va="center", color="white", fontsize=19,
                 family="monospace")
        fig.text(0.95, y, f"spam {p:.1%}", va="center", ha="right", color=HOT if p > 0.5 else SKY,
                 fontsize=22, fontweight="bold")
    _show(fig)


def pipeline(steps, title="Text → numbers: the whole road"):
    """steps = [(stage name, what it holds as text), ...] left to right."""
    _mark("PIPELINE")
    fig = _card(16, 5.4)
    fig.text(0.5, 0.90, title, ha="center", color=GOLD, fontsize=26, fontweight="bold")
    n = len(steps)
    w = 0.92 / n
    for k, (stage, value) in enumerate(steps):
        x = 0.04 + w * k
        fig.add_artist(plt.Rectangle((x, 0.18), w * 0.88, 0.56, transform=fig.transFigure, fc=DIM,
                                         ec=GREY, lw=1.5))
        fig.text(x + w * 0.44, 0.66, stage, ha="center", color=GOLD, fontsize=17, fontweight="bold")
        fig.text(x + w * 0.44, 0.44, "\n".join(textwrap.wrap(value, 16)[:5]), ha="center", va="center",
                 color="white", fontsize=14, family="monospace")
        if k < n - 1:
            fig.text(x + w * 0.94, 0.46, "→", ha="center", va="center", color=GOLD, fontsize=26)
    _show(fig)


def checklist(items, title="Text to numbers · the checklist"):
    """The closing card: one line per rule."""
    _mark("CHECKLIST")
    height = 2.0 + 0.9 * len(items)
    fig = _card(16, height)
    fig.text(0.5, 1 - 0.8 / height, title.upper(), ha="center", color=GOLD, fontsize=28, fontweight="bold")
    for k, item in enumerate(items):
        y = 1 - (1.75 + 0.9 * k) / height
        fig.text(0.06, y, f"{k + 1}", color=GOLD, fontsize=26, fontweight="bold", va="center")
        fig.text(0.10, y, item, color="white", fontsize=20, va="center", family="monospace")
    _show(fig)
