"""Text normalisation for business names and addresses.

Design goals: country-agnostic (works for unseen countries such as France),
script-agnostic (Devanagari/Telugu/etc. are romanised with anyascii), and
robust to the synthetic noise in the data: OCR digit/letter swaps, junk
prefixes, bracketed descriptors, legal-suffix swaps, abbreviations, component
re-ordering, leading zeros, "null" placeholders and ordinal spellings.
"""
import re
from anyascii import anyascii

# ----------------------------------------------------------------------------
# Name vocabularies
# ----------------------------------------------------------------------------
# canonical form for legal / corporate designators (all are dropped from the
# "core" name but kept in the full normalised name)
LEGAL_CANON = {
    'pvt': 'private', 'pvtltd': 'private limited', 'private': 'private',
    'ltd': 'limited', 'limited': 'limited', 'ltda': 'limited',
    'llc': 'llc', 'l.l.c': 'llc', 'inc': 'inc', 'incorporated': 'inc',
    'corp': 'corporation', 'corporation': 'corporation',
    'co': 'company', 'company': 'company', 'cie': 'company', 'compagnie': 'company',
    'pc': 'pc', 'p.c': 'pc', 'pllc': 'pllc', 'llp': 'llp', 'lp': 'lp', 'plc': 'plc',
    'opc': 'opc', 'ltdco': 'limited company',
    'sarl': 'sarl', 'sas': 'sas', 'sasu': 'sasu', 'eurl': 'eurl', 'sa': 'sa',
    'sci': 'sci', 'snc': 'snc', 'scop': 'scop', 'selarl': 'selarl', 'gmbh': 'gmbh',
}
LEGAL_WORDS = set(LEGAL_CANON.values()) | set(LEGAL_CANON.keys())
TITLE_WORDS = {'mr', 'mrs', 'ms', 'dr', 'm/s', 'ms.', 'shri', 'smt', 'sri'}
# common descriptor words that the generator appends as noise; they are kept in
# the full name but down-weighted via IDF in the core-token features
DOMAIN_SUFFIX = re.compile(r'(?:^www\.)|(?:\.(?:com|net|org|in|co\.in|co|biz|info|fr|us|io)$)')

OCR_MAP = str.maketrans({'0': 'o', '1': 'l', '3': 'e', '4': 'a', '5': 's', '7': 't', '8': 'b', '9': 'g', '@': 'a', '$': 's'})
ORDINAL_TOKEN = re.compile(r'^\d+(st|nd|rd|th)$')
NON_ALNUM = re.compile(r'[^a-z0-9& ]+')
MULTISPACE = re.compile(r'\s+')


def _fix_ocr_token(tok):
    """Fix digit-for-letter substitutions inside alphabetic words (5hivam -> shivam)."""
    if tok.isalpha() or tok.isdigit() or ORDINAL_TOKEN.match(tok):
        return tok
    letters = sum(c.isalpha() for c in tok)
    digits = sum(c.isdigit() for c in tok)
    if letters >= 2 and digits <= 2 and letters > digits:
        return tok.translate(OCR_MAP)
    return tok


TRANSLIT = {}


def set_translit(table):
    """Install the transliteration table learned from training pairs."""
    TRANSLIT.clear()
    TRANSLIT.update(table)


def to_ascii(s):
    if not s or s != s:  # None / NaN
        return ''
    return anyascii(str(s))


def norm_name(raw):
    """Return (full_normalised_name, core_name_without_legal_or_titles)."""
    s = to_ascii(raw).lower()
    s = s.replace('&', ' and ').replace('+', ' and ')
    # domain-style names: dreamimpexprivate.com -> dreamimpexprivate
    s = ' '.join(DOMAIN_SUFFIX.sub('', t) for t in s.split())
    s = s.replace('p.c.', 'pc').replace('l.l.c.', 'llc').replace('s.a.s.', 'sas').replace('s.a.r.l.', 'sarl')
    s = NON_ALNUM.sub(' ', s)
    # drop phone/registration-like numbers appended to names ("... - 2619418299")
    toks = [_fix_ocr_token(TRANSLIT.get(t, t)) for t in s.split() if not (t.isdigit() and len(t) >= 6)]
    full, core = [], []
    for t in toks:
        c = LEGAL_CANON.get(t, t)
        full.extend(c.split())
        if t in LEGAL_WORDS or t in TITLE_WORDS or t == 'and':
            continue
        core.append(t)
    # collapse immediate repeats ("private private", "shivam shivam")
    def dedup(ts):
        out = []
        for t in ts:
            if not out or out[-1] != t:
                out.append(t)
        return out
    full, core = dedup(full), dedup(core)
    if not core:
        core = full
    return ' '.join(full), ' '.join(core)


# ----------------------------------------------------------------------------
# Address vocabularies
# ----------------------------------------------------------------------------
ADDR_CANON = {
    # US street types
    'street': 'st', 'str': 'st', 'road': 'rd', 'drive': 'dr', 'avenue': 'ave', 'av': 'ave',
    'lane': 'ln', 'place': 'pl', 'court': 'ct', 'circle': 'cir', 'boulevard': 'blvd', 'bd': 'blvd',
    'highway': 'hwy', 'parkway': 'pkwy', 'terrace': 'ter', 'trail': 'trl', 'square': 'sq',
    'suite': 'ste', 'apartment': 'apt', 'building': 'bldg', 'floor': 'fl', 'mount': 'mt',
    'north': 'n', 'south': 's', 'east': 'e', 'west': 'w',
    'northeast': 'ne', 'northwest': 'nw', 'southeast': 'se', 'southwest': 'sw',
    # French
    'rue': 'rue', 'r': 'rue', 'allee': 'all', 'impasse': 'imp', 'chemin': 'ch', 'route': 'rte',
    'saint': 'st', 'sainte': 'ste', 'chem': 'ch', 'che': 'ch', 'faubourg': 'fbg', 'fg': 'fbg',
    'ave': 'ave', 'blvd': 'blvd', 'boul': 'blvd', 'pl': 'pl', 'plc': 'pl', 'rte': 'rte', 'imp': 'imp', 'cours': 'crs', 'quai': 'qu', 'residence': 'res',
    # Indian
    'nagar': 'ngr', 'colony': 'col', 'sector': 'sec', 'marg': 'rd',
}
ORDINAL_WORDS = {'first': '1', 'second': '2', 'third': '3', 'fourth': '4', 'fifth': '5', 'sixth': '6',
                 'seventh': '7', 'eighth': '8', 'ninth': '9', 'tenth': '10', 'eleventh': '11',
                 'twelfth': '12'}
# house-number labels and filler that carry no identity information
ADDR_DROP = {'null', 'none', 'nan', 'no', 'num', 'number', 'door', 'dno', 'd', 'h', 'hno', 'house',
             'flat', 'plot', 'kh', 'khasra', 'unit', 'bis', 'ter', 'eme', 'etage', 'near', 'opp',
             'opposite', 'behind', 'the', 'of', 'de', 'du', 'des', 'la', 'le', 'les', 'et', 'n', 'o'}
US_STATES = {
    'alabama': 'al', 'alaska': 'ak', 'arizona': 'az', 'arkansas': 'ar', 'california': 'ca', 'colorado': 'co',
    'connecticut': 'ct', 'delaware': 'de', 'florida': 'fl', 'georgia': 'ga', 'hawaii': 'hi', 'idaho': 'id',
    'illinois': 'il', 'indiana': 'in', 'iowa': 'ia', 'kansas': 'ks', 'kentucky': 'ky', 'louisiana': 'la',
    'maine': 'me', 'maryland': 'md', 'massachusetts': 'ma', 'michigan': 'mi', 'minnesota': 'mn',
    'mississippi': 'ms', 'missouri': 'mo', 'montana': 'mt', 'nebraska': 'ne', 'nevada': 'nv',
    'new hampshire': 'nh', 'new jersey': 'nj', 'new mexico': 'nm', 'new york': 'ny', 'north carolina': 'nc',
    'north dakota': 'nd', 'ohio': 'oh', 'oklahoma': 'ok', 'oregon': 'or', 'pennsylvania': 'pa',
    'rhode island': 'ri', 'south carolina': 'sc', 'south dakota': 'sd', 'tennessee': 'tn', 'texas': 'tx',
    'utah': 'ut', 'vermont': 'vt', 'virginia': 'va', 'washington': 'wa', 'west virginia': 'wv',
    'wisconsin': 'wi', 'wyoming': 'wy', 'district of columbia': 'dc',
}
STATE_RE = re.compile(r'\b(' + '|'.join(sorted(US_STATES, key=len, reverse=True)) + r')\b')
NUM_RE = re.compile(r'\d+')
ORD_WORD_RE = None  # set below
ORD_SUFFIX = re.compile(r'\b(\d+)(st|nd|rd|th)\b')


ORD_WORD_RE = re.compile(r'\b(' + '|'.join(ORDINAL_WORDS) + r')\b')


def norm_address(raw, country=''):
    """Return (normalised_address_string, sorted tuple of numbers without leading zeros)."""
    s = to_ascii(raw).lower()
    if not s.strip():
        return '', ()
    s = s.replace('n°', ' ').replace('#', ' ')
    s = ORD_WORD_RE.sub(lambda m: ORDINAL_WORDS[m.group(1)], s)  # sixth -> 6
    s = ORD_SUFFIX.sub(r'\1', s)                      # 6th/6rd -> 6
    if country == 'US':
        s = STATE_RE.sub(lambda m: US_STATES[m.group(1)], s)  # texas -> tx
    nums = tuple(sorted({str(int(n)) for n in NUM_RE.findall(s) if len(n) <= 9}))
    s = re.sub(r'[^a-z0-9 ]+', ' ', s)
    out = []
    for t in s.split():
        if t.isdigit():
            out.append(str(int(t)))
            continue
        t = ORDINAL_WORDS.get(t, t)
        t = ADDR_CANON.get(t, t)
        if t in ADDR_DROP:
            continue
        out.append(t)
    return ' '.join(out), nums


def norm_record(name, addr, country):
    full, core = norm_name(name)
    a, nums = norm_address(addr, country)
    return full, core, a, nums
