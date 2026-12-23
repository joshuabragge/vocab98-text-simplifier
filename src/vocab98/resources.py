"""Shared data for the lab: spaCy, frequencies, inflection table, thesaurus."""

from __future__ import annotations

import collections
import difflib
import gzip
import json
import math
import pathlib
import re
import sqlite3
from dataclasses import dataclass, field

from vocab98 import paths

DATA = paths.DATA
ABSENT_ZIPF = 2.0  # frequency-pack manifest's absentZipf

# OpenThesaurus annotations that rule a candidate out: register, region,
# domain, or figurative use. "Hauptform" (main form) is fine.
BAD_TAGS = {
    "ugs.", "derb", "vulg.", "veraltet", "veraltend", "fachspr.", "selten", "schweiz.",
    "österr.", "regional", "lat.", "engl.", "fig.", "geh.", "scherzh.", "abwertend",
    "Jargon", "norddeutsch", "süddeutsch", "bayr.", "Amtsdeutsch", "historisch",
    "ironisch", "variabel", "poetisch", "franz.", "ital.", "griechisch", "Neologismus",
    "mediensprachlich", "militärisch", "bildungssprachlich", "Anglizismus", "landschaftlich",
    "zynisch", "Slang", "salopp", "altertümlich", "derb, abwertend",
}
# Valency notes: the candidate needs a reflexive or an object the
# original may not have. Only allowed if the original carries the same note.
VALENCY_TAGS = {"sich", "etwas", "jemandem", "jemanden", "jemandes", "mit", "für", "an", "auf",
                "über", "von", "zu", "in", "um", "gegen", "aus", "bei", "nach", "vor"}

# Compound modifiers that carry a contrast: dropping them changes the
# referent (Ostteil vs Westteil), so compound → head never drops them.
CONTRAST_MODIFIERS = {
    "ost", "west", "nord", "süd", "innen", "außen", "ober", "unter", "vorder", "hinter",
    "links", "rechts", "alt", "neu", "groß", "klein", "erst", "letzt", "ein", "aus",
    "nordost", "nordwest", "südost", "südwest", "mittel", "zentral",
}

_EN_SUFFIXES = ("ations", "ation", "ings", "ing", "ies", "ied", "ed", "es", "ly", "s")


def en_stem(word: str, fixed: bool = False) -> str:
    """Crude English stem, enough to match "contested" with "contest".

    `fixed` (`Params.en_stem_fix`, statistics plan WP1): the legacy stem
    keeps a base form's final e but cuts it with the suffix (merge / merg-ed,
    increase / increas-ed) and keeps a doubled consonant (stop / stopp-ed),
    so the two never match. Fixed: also drop a final e and undouble a final
    consonant pair, on every word alike (as `cognates.skeleton` does).
    """
    w = word.lower()
    for suf in ("ies", "ied"):  # denied → deny, studies → study
        if w.endswith(suf) and len(w) > 4:
            w = w[:-3] + "y"
            break
    else:
        for suf in _EN_SUFFIXES:
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                w = w[: -len(suf)]
                break
    if not fixed:
        return w
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeiouy":
        w = w[:-1]
    return w


SEPARABLE_PREFIXES = sorted([
    "zurück", "zusammen", "vorbei", "weiter", "voran", "heraus", "herein", "hinaus",
    "hinein", "herum", "statt", "teil", "fest", "fort", "dar", "los", "weg", "her",
    "hin", "mit", "nach", "vor", "zu", "an", "auf", "aus", "ab", "bei", "ein",
], key=len, reverse=True)


def separable_prefix(verb: str) -> str | None:
    """Return the particle if `verb` looks like a separable verb we can split.

    Heuristic: a known particle followed by a verb we've seen on its own.
    Callers confirm the remainder exists in the inflection table.
    """
    for p in SEPARABLE_PREFIXES:
        if verb.startswith(p) and len(verb) - len(p) >= 4:
            return p
    return None


@dataclass
class Synonym:
    word: str
    tags: frozenset[str]


@dataclass
class Resources:
    nlp: object
    pack: dict[str, float]
    forms: dict[str, tuple[str, int]]
    gender: dict[str, str]
    lemma_zipf: dict[str, float]
    by_lemma_tag: dict[tuple[str, str], dict[str, tuple[str, int]]]
    attested: set[str]
    synsets: list[list[Synonym]]
    syn_index: dict[str, list[int]] = field(default_factory=dict)
    dictionary: dict[str, list[str]] = field(default_factory=dict)  # WikDict de → en
    bigram_db: object = None
    # Odenet (Open German WordNet, CC BY-SA 4.0): noun lemma → synsets, synset → hypernyms, members
    wn_synsets: dict[str, list[str]] = field(default_factory=dict)
    wn_hyper: dict[str, list[str]] = field(default_factory=dict)
    wn_members: dict[str, list[str]] = field(default_factory=dict)
    ngram: object = None
    participle_index: dict[str, str] = field(default_factory=dict)  # gemacht → machen
    general_zipf: dict[str, float] = field(default_factory=dict)    # lemma → Zipf, web + mixed corpora

    def zipf_general(self, lemma: str) -> float:
        return self.general_zipf.get(lemma.lower(), 0.0)

    def is_attested(self, lemma: str) -> bool:
        return lemma in self.lemma_zipf or lemma.lower() in self.pack

    def repair_lemma(self, lemma: str, text: str) -> str:
        """spaCy truncates some compound lemmas (Transportkonzerns →
        Transportkonzer, Auslandsaktivitäten → Auslandsaktivitäte). If the
        lemma is attested nowhere, try the surface form minus a case or
        plural ending and take the first one that is attested."""
        if self.is_attested(lemma) or not text[:1].isalpha():
            return lemma
        for end in ("", "s", "es", "n", "en", "e", "er", "ern"):
            if end and not text.endswith(end):
                continue
            cand = text[: len(text) - len(end)] if end else text
            if len(cand) >= 3 and self.is_attested(cand):
                return cand
        return lemma

    def hypernyms(self, lemma: str, max_depth: int = 2) -> list[tuple[str, int]]:
        """Broader nouns for `lemma` (Varroamilbe → Milbe → Parasit), nearest
        first, single words only. Every sense of the lemma contributes, so
        the context checks must catch a broader term of the wrong sense."""
        out: dict[str, int] = {}
        frontier = list(self.wn_synsets.get(lemma, []))
        for depth in range(1, max_depth + 1):
            nxt = []
            for sid in frontier:
                for h in self.wn_hyper.get(sid, []):
                    nxt.append(h)
                    for w in self.wn_members.get(h, []):
                        if w != lemma and " " not in w and "-" not in w and w[:1].isupper():
                            out.setdefault(w, depth)
            frontier = nxt
        return sorted(out.items(), key=lambda kv: (kv[1], kv[0]))

    # -- bilingual dictionary ------------------------------------------------
    def glosses(self, lemma: str) -> list[str]:
        return self.dictionary.get(lemma) or self.dictionary.get(lemma.lower()) or []

    def short_glosses(self, lemma: str, max_words: int = 3) -> list[str]:
        """Lowercased glosses of at most max_words words, for meaning matching
        (long explanatory glosses embed poorly)."""
        out = []
        for g in self.glosses(lemma):
            g = re.sub(r"\bsth\.?|\bsb\.?|\bsomething\b|\bsomeone\b", "", g.lower()).strip(" ,;")
            if g and len(g.split()) <= max_words and g not in out:
                out.append(g)
        return out

    def gloss_stems(self, lemma: str, fixed_stem: bool = False) -> set[str]:
        """Content-word stems of every English gloss (phrases split)."""
        out = set()
        for g in self.glosses(lemma):
            for w in re.findall(r"[a-z]+", g.lower()):
                if len(w) > 2 and w not in ("sth", "the", "and", "one", "someone", "something"):
                    out.add(en_stem(w, fixed_stem))
        return out

    # (suffix, how to rebuild the base): the base must be a real word and
    # pass `ok` (e.g. "the reader knows it"). Order matters: longest first.
    _FAMILY_SUFFIXES = (
        # present participles, incl. nominalised: reisend, Reisende(r) ← reisen
        ("ender", ["en"]), ("ende", ["en"]), ("end", ["en"]),
        ("igkeit", ["", "ig"]), ("keit", [""]), ("heit", [""]), ("ung", ["en", "n"]),
        ("schaft", [""]), ("lich", ["", "en"]), ("bar", ["en", "n"]), ("los", ["", "s"]),
        ("haft", [""]), ("sam", ["", "en"]), ("nis", ["en", ""]), ("in", [""]),
    )
    _FAMILY_PREFIXES = ("un", "miss")

    def family_base(self, lemma: str, ok, depth: int = 2) -> str | None:
        """A known base word this one is transparently built from:
        Unabhängigkeit → (un) Abhängigkeit → abhängig; Teilung → teilen;
        machbar → machen; Lehrerin → Lehrer; unklar → klar.

        Only productive, mostly transparent affixes. Deceptive cases exist
        (unheimlich), so this is a reported rule, off by default.
        """
        if depth == 0 or len(lemma) < 6:
            return None
        low = lemma.lower()
        cands = []
        # past participles used as adjectives: verursacht, errichtet ← the verb
        verb = self.participle_index.get(low)
        if verb:
            cands.append(verb)
        for pre in self._FAMILY_PREFIXES:
            if low.startswith(pre) and len(low) - len(pre) >= 4:
                rest = lemma[len(pre):]
                cands += [rest, rest[:1].upper() + rest[1:], rest[:1].lower() + rest[1:]]
        for suf, endings in self._FAMILY_SUFFIXES:
            if low.endswith(suf) and len(low) - len(suf) >= 3:
                stem = low[: -len(suf)]
                for e in endings:
                    b = stem + e
                    cands += [b, b[:1].upper() + b[1:]]
        for b in dict.fromkeys(cands):
            if b.lower() == low or b not in self.lemma_zipf:
                continue
            if ok(b):
                return b
            deeper = self.family_base(b, ok, depth - 1)
            if deeper:
                return deeper
        return None

    def is_cognate(self, lemma: str, min_ratio: float = 0.8) -> bool:
        """An English gloss spelled almost like the German word
        (Infrastruktur/infrastructure, Innovation/innovation)."""
        low = lemma.lower()
        if len(low) < 5:
            return False
        for g in self.glosses(lemma):
            g = g.lower().strip()
            if " " in g:
                continue
            if difflib.SequenceMatcher(None, low, g).ratio() >= min_ratio:
                return True
        return False

    # -- collocations -----------------------------------------------------------
    def bigram(self, a: str, b: str) -> int:
        if self.bigram_db is None:
            return -1
        row = self.bigram_db.execute(
            "SELECT n FROM bigram WHERE a = ? AND b = ?", (a.lower(), b.lower())).fetchone()
        return row[0] if row else 0

    # -- frequency -------------------------------------------------------
    def zipf_form(self, form: str) -> float:
        return self.pack.get(form.lower(), ABSENT_ZIPF)

    def zipf_lemma(self, lemma: str) -> float:
        z = self.lemma_zipf.get(lemma)
        if z is None:
            z = self.pack.get(lemma.lower(), ABSENT_ZIPF)
        return z

    # -- spelling --------------------------------------------------------
    def modern(self, word: str) -> str:
        """Map pre-1996 / 19th-century spellings onto a form the pack knows.

        Only if the original is absent and the variant is present, so modern
        text is untouched: daß→dass, mußte→musste, Thür→Tür.
        """
        low = word.lower()
        if low in self.pack:
            return word
        for a, b in (("ß", "ss"), ("th", "t"), ("Th", "T"), ("ie", "i")):
            if a in word:
                v = word.replace(a, b)
                if v.lower() in self.pack:
                    return v
        return word

    # -- thesaurus -------------------------------------------------------
    def compound_head(self, lemma: str, ok) -> str | None:
        """Longest noun at the end of a compound that satisfies `ok`.

        A German compound takes its gender from its head, so swapping
        Personennahverkehr for Nahverkehr (or Verkehr) never breaks agreement.
        Only used for meaning: a compound is never *counted* known via its
        parts (formula doc §12.11, Laufer's deceptive transparency).
        """
        low = lemma.lower()
        for cut in range(3, len(low) - 3):
            head = low[cut:]
            cand = head[:1].upper() + head[1:]
            if (cand, "NN") in self.by_lemma_tag and ok(cand) and self._is_modifier(low[:cut]):
                if self._is_contrast(low[:cut]):
                    return None  # Ostteil → Teil would lose the referent
                return cand
        return None

    def compound_heads_all(self, lemma: str) -> list[str]:
        """Every valid head of a compound, longest first
        (Kernkraftwerk → Kraftwerk, Werk)."""
        low, out = lemma.lower(), []
        for cut in range(3, len(low) - 3):
            cand = low[cut:][:1].upper() + low[cut + 1:]
            if (cand, "NN") in self.by_lemma_tag and self._is_modifier(low[:cut]):
                out.append(cand)
        return out

    @staticmethod
    def _is_contrast(prefix: str) -> bool:
        variants = [prefix] + [prefix[: -len(x)] for x in ("es", "en", "er", "s", "n", "e")
                               if prefix.endswith(x)]
        return any(v in CONTRAST_MODIFIERS for v in variants)

    # Prepositions and verb particles are prefixes, not compound parts:
    # Vor|stand, Aus|bau, An|teil, Unter|halt are not "a kind of Stand".
    NOT_MODIFIERS = {
        "vor", "an", "aus", "ab", "auf", "bei", "ein", "mit", "nach", "zu", "über", "unter", "um",
        "durch", "gegen", "hinter", "neben", "zwischen", "wider", "ent", "ver", "zer", "miss",
        "her", "hin", "zurück", "voraus", "vorbei", "weg", "fort", "los", "dar",
    }

    def stem_zipf(self, stem: str) -> float:
        """How common `stem` is as a noun, adjective or verb stem in the
        inflection table (not as a name: "Tran" the surname made
        Tran|sport look like a compound)."""
        if not hasattr(self, "_stem_cache"):
            self._stem_cache = {}
            self._morph_tokens = 4_441_485  # morph-de.json.gz "tokens"
        if stem in self._stem_cache:
            return self._stem_cache[stem]
        n = 0
        keys = [(stem.capitalize(), "NN"), (stem.capitalize() + "e", "NN"),  # Grenz|anlage ← Grenze
                (stem, "ADJA"), (stem, "ADJD"), (stem + "en", "VVINF"), (stem + "n", "VVINF")]
        for k in keys:
            n += sum(c for _, c in self.by_lemma_tag.get(k, {}).values())
        z = math.log10(n / self._morph_tokens * 1e9) if n else 0.0
        self._stem_cache[stem] = z
        return z

    def _is_modifier(self, prefix: str, depth: int = 2) -> bool:
        """The part before the head must be a word too, after dropping a
        linking element (Schiene-n-, Arbeit-s-). Rejects Tran|sport and
        other accidental splits (a Zipf floor keeps out rare look-alikes),
        prepositions (Vor|stand), and accepts a modifier that is itself a
        compound (Eisenbahninfrastruktur|unternehmen)."""
        if prefix in self.NOT_MODIFIERS:
            return False
        # a stripped linking element must leave a real stem (Schiene|n, not Tra|n)
        variants = [prefix] + [prefix[: -len(x)] for x in ("es", "en", "er", "s", "n", "e")
                               if prefix.endswith(x) and len(prefix) - len(x) >= 4]
        for v in variants:
            if len(v) < 3 or v in self.NOT_MODIFIERS:
                continue
            if self.stem_zipf(v) >= 3.0:
                return True
        if depth > 0:
            for v in variants:
                for cut in range(3, len(v) - 2):
                    head = v[cut:]
                    if (head.capitalize(), "NN") in self.by_lemma_tag and self._is_modifier(v[:cut], depth - 1):
                        return True
        return False

    def synonyms(self, lemma: str) -> list[Synonym]:
        seen: dict[str, Synonym] = {}
        for sid in self.syn_index.get(lemma, []):
            synset = self.synsets[sid]
            own = next((s for s in synset if s.word == lemma), None)
            own_val = (own.tags & VALENCY_TAGS) if own else frozenset()
            for s in synset:
                if s.word == lemma or " " in s.word or "-" in s.word:
                    continue
                if s.tags & BAD_TAGS:
                    continue
                if (s.tags & VALENCY_TAGS) != own_val:
                    continue
                # Anything else is a usage note ("es gibt / es gab ...",
                # "Unkraut", "Gefahr, Risiko"): only right in that context.
                if s.tags - {"Hauptform"} - VALENCY_TAGS:
                    continue
                seen.setdefault(s.word, s)
        return list(seen.values())


def _load_thesaurus(path: pathlib.Path) -> tuple[list[list[Synonym]], dict[str, list[int]]]:
    synsets: list[list[Synonym]] = []
    index: dict[str, list[int]] = collections.defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        synset = []
        for term in line.split(";"):
            tags = set()
            for group in re.findall(r"\(([^)]*)\)", term):
                tags.update(t.strip() for t in group.split(","))
            word = re.sub(r"\([^)]*\)", "", term).strip()
            if word:
                synset.append(Synonym(word, frozenset(tags)))
        sid = len(synsets)
        synsets.append(synset)
        for s in synset:
            index[s.word].append(sid)
    return synsets, dict(index)


def load(nlp_model: str = "de_core_news_lg") -> Resources:
    import spacy

    nlp = spacy.load(nlp_model)
    pack: dict[str, float] = {}
    with gzip.open(DATA / "packs" / "freq-de.tsv.gz", "rt", encoding="utf-8") as f:
        for line in f:
            key, q = line.rstrip("\n").split("\t")
            pack[key] = int(q) * 0.04
    with gzip.open(DATA / "morph-de.json.gz", "rt", encoding="utf-8") as f:
        morph = json.load(f)
    forms = {k: (v[0], v[1]) for k, v in morph["forms"].items()}
    by_lemma_tag: dict[tuple[str, str], dict[str, tuple[str, int]]] = collections.defaultdict(dict)
    attested: set[str] = set(pack)
    for key, (form, n) in forms.items():
        lemma, tag, feats = key.split("|", 2)
        by_lemma_tag[(lemma, tag)][feats] = (form, n)
        attested.add(form.lower())
    synsets, index = _load_thesaurus(DATA / "raw" / "openthesaurus" / "openthesaurus.txt")
    dictionary = _load_wikdict(DATA / "raw" / "wikdict" / "de-en.sqlite3")
    wn = _load_odenet(DATA / "raw" / "odenet" / "deWordNet.xml")
    from vocab98.ngram import NgramModel
    ngram = NgramModel.load(DATA / "ngram-de") if (DATA / "ngram-de" / "meta.json").exists() else None
    bigram_path = DATA / "bigrams-de.sqlite"
    bigram_db = (sqlite3.connect(f"file:{bigram_path}?mode=ro", uri=True, check_same_thread=False)
                 if bigram_path.exists() else None)
    return Resources(
        nlp=nlp,
        pack=pack,
        forms=forms,
        gender=morph["gender"],
        lemma_zipf=morph["lemma_zipf"],
        by_lemma_tag=dict(by_lemma_tag),
        attested=attested,
        synsets=synsets,
        syn_index=index,
        dictionary=dictionary,
        bigram_db=bigram_db,
        wn_synsets=wn[0], wn_hyper=wn[1], wn_members=wn[2],
        ngram=ngram,
        participle_index={form.lower(): lemma for (lemma, tag), table in by_lemma_tag.items()
                          if tag == "VVPP" for form, _ in table.values()},
        general_zipf=_load_general(DATA / "general-zipf.json.gz"),
    )


def _load_general(path: pathlib.Path) -> dict[str, float]:
    if not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)["zipf"]


def _load_odenet(path: pathlib.Path):
    """Nouns only: lemma → synsets, synset → hypernym synsets, synset → lemmas."""
    if not path.exists():
        return {}, {}, {}
    import xml.etree.ElementTree as ET

    synsets: dict[str, list[str]] = collections.defaultdict(list)
    members: dict[str, list[str]] = collections.defaultdict(list)
    hyper: dict[str, list[str]] = collections.defaultdict(list)
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag == "LexicalEntry":
            lem = el.find("Lemma")
            if lem is not None and lem.get("partOfSpeech") == "n":
                w = lem.get("writtenForm")
                for s in el.findall("Sense"):
                    synsets[w].append(s.get("synset"))
                    members[s.get("synset")].append(w)
            el.clear()
        elif el.tag == "Synset":
            if el.get("partOfSpeech") == "n":
                for r in el.findall("SynsetRelation"):
                    if r.get("relType") == "hypernym":
                        hyper[el.get("id")].append(r.get("target"))
            el.clear()
    return dict(synsets), dict(hyper), dict(members)


def _load_wikdict(path: pathlib.Path) -> dict[str, list[str]]:
    """WikDict de-en (CC BY-SA): German headword → English translations."""
    if not path.exists():
        return {}
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    out: dict[str, list[str]] = collections.defaultdict(list)
    for word, trans in db.execute("SELECT written_rep, trans_list FROM simple_translation"):
        for t in trans.split(" | "):
            t = re.sub(r"\([^)]*\)", "", t).strip()
            if t:
                out[word].append(t)
    return dict(out)
