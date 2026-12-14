"""Text helpers: fuzzy lyrics matching and normalisation of song titles/artists."""
from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

CHUNK_WORDS = 6
# partial_ratio of a short random chunk against a long text is not zero; values below this are treated as noise
NOISE_FLOOR = 55.0
MATCH_CHUNK = 70.0  # a chunk counts as "found in the lyrics" at this partial_ratio


def norm_text(s: str) -> str:
    """Lowercase, drop punctuation/accents, collapse whitespace (keeps any script)."""
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"[\W_]+", " ", s).strip()


def lyrics_match(transcript: str, page_text: str, max_excerpt: int = 400) -> tuple[float, str]:
    """How much of the transcript is found in the page text, 0..1, plus the best-matching excerpt of the page.

    The transcript is cut into ~6-word chunks, each chunk is fuzzy-located in the page (robust to ASR errors and
    repeated choruses). The first and last chunk are ignored when there are enough chunks (cut mid-phrase).
    The mean chunk score is rescaled so that random text gives ~0."""
    t_words = norm_text(transcript).split()
    page = norm_text(page_text)
    if len(t_words) < 4 or len(page) < 40:
        return 0.0, ""
    chunks = [" ".join(t_words[i:i + CHUNK_WORDS]) for i in range(0, len(t_words), CHUNK_WORDS)]
    if len(chunks) > 1 and len(chunks[-1].split()) < CHUNK_WORDS // 2:
        chunks.pop()  # tiny tail chunk
    if len(chunks) >= 4:
        chunks = chunks[1:-1]
    scores: list[float] = []
    lo, hi = len(page), 0
    for ch in chunks:
        al = fuzz.partial_ratio_alignment(ch, page)
        if al is None:
            scores.append(0.0)
            continue
        scores.append(al.score)
        if al.score >= MATCH_CHUNK:
            lo, hi = min(lo, al.dest_start), max(hi, al.dest_end)
    mean = sum(scores) / len(scores)
    score = max(0.0, (mean - NOISE_FLOOR) / (100.0 - NOISE_FLOOR))
    excerpt = ""
    if hi > lo:
        a, b = max(0, lo - 20), min(len(page), hi + 20)
        if b - a > max_excerpt:  # matches are spread out: keep the beginning of the matched region
            b = a + max_excerpt
        excerpt = page[a:b]
    return min(1.0, score), excerpt


# ---------------------------------------------------------------- candidate identity

_PAREN = re.compile(r"[\(\[].*?[\)\]]")
_NOISE_WORDS = re.compile(r"\b(remaster(ed)?|remix|live|acoustic|version|edit|deluxe|explicit|feat|ft|featuring)\b")
_SUFFIX = re.compile(r"\s[-–—]\s.*(remaster|live|version|edit|mix)", re.I)
_ARTICLES = re.compile(r"^(the|a|an)\s+")


def norm_title(title: str) -> str:
    t = _PAREN.sub(" ", title)
    t = _SUFFIX.sub("", t)
    t = norm_text(t)
    t = _NOISE_WORDS.sub(" ", t)
    t = re.sub(r"\b(19|20)\d\d\b", " ", t)
    return re.sub(r"\s+", " ", _ARTICLES.sub("", t.strip())).strip()


def norm_artist(artist: str) -> str:
    a = _PAREN.sub(" ", artist.lower())
    a = re.split(r"\s(?:feat\.?|ft\.?|featuring|with|&|and|x)\s|,|;|/", a)[0]
    a = norm_text(a)
    return _ARTICLES.sub("", a).strip()


def same_song(t1: str, a1: str, t2: str, a2: str) -> bool:
    """Fuzzy identity of two (title, artist) pairs. An empty artist on either side matches any artist."""
    nt1, nt2 = norm_title(t1), norm_title(t2)
    if not nt1 or not nt2:
        return False
    if not (nt1 == nt2 or fuzz.ratio(nt1, nt2) >= 88):
        return False
    na1, na2 = norm_artist(a1), norm_artist(a2)
    if not na1 or not na2:
        return True
    return na1 == na2 or na1 in na2 or na2 in na1 or fuzz.ratio(na1, na2) >= 80
