"""Heuristic checks shared by the summaries: which language an output is in, and whether a translation copied."""
import difflib
import re

HI = set('hai hain hein hoon hun tha thi nahi nahin kya ke ki ka ko mein se bhi aur tho toh yeh ye woh wo yaar yar acha accha kuch bahut bohot haan kar karna karte raha rahi hota hoti dekha dekh liye bare baare kaise kyun'.split())
# Unambiguous high-frequency function words; share of Spanish among hits decides the language.
EN = set('the and is are was to of you it that this for with but my your just have what be they we he she '
         'so not can will about all at from like get when how'.split())
ES = set('el la los las que de y en es por con para una pero muy mi tu su lo del al se esta está como más '
         'yo ya también porque cuando hoy todo bien nada nos les le'.split())


def hinglish(text):
    """Share of romanized-Hindi function words; >= 0.10 counts as Hinglish."""
    words = re.findall(r"[a-z]+", text.lower())
    return sum(w in HI for w in words) / max(len(words), 1)


def devanagari(text):
    return sum('ऀ' <= c <= 'ॿ' for c in text) > len(text) / 4


def spanish_share(text):
    words = re.findall(r"[a-záéíóúñü']+", text.lower())
    en, es = sum(w in EN for w in words), sum(w in ES for w in words)
    return es / (en + es) if en + es else None


def spaeng_lang(text):
    s = spanish_share(text)
    return 'none' if s is None else 'en' if s < .15 else 'es' if s > .85 else 'cs'


def sim(a, b):
    """Character similarity; >= 0.5 means a 'translation' is a near-copy of its source."""
    return difflib.SequenceMatcher(None, a, b).ratio()


def mono_lang(text):
    """Language of a FLORES-style monolingual output: hi-deva, en, es, cs (mixed) or none."""
    return 'hi-deva' if devanagari(text) else spaeng_lang(text)


def human_texts(r):
    """{condition: (text, language)} for the human texts stored in a result record of any dataset."""
    if 'src_cs' in r:
        return {'human_cs': (r['src_cs'], 'cs')}
    if r.get('dataset') == 'flores':
        return {'human_en': (r['src_en'], 'en'), 'human_es': (r['src_es'], 'es'), 'human_hi': (r['src_hi'], 'hi-deva')}
    return {'human_en': (r['src_en'], 'en'), 'human_hi': (r['src_hi'], 'hinglish')}
