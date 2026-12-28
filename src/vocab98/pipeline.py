"""Phase 1 of the simplify lab: statistics and cheap checks only.

① analyse → ② score → ③ protect → ④ substitute / delete per lemma →
⑤ cheap checks → ⑦ re-score, stop at target → ⑧ edit plan + report.
No LLM (⑥ is phase 2). Design and results: docs/design.md
"""

from __future__ import annotations

import collections
import math
import re
from dataclasses import asdict, dataclass

from vocab98.readers import Reader
from vocab98.resources import Resources, en_stem, separable_prefix

FUNCTION_POS = {"DET", "ADP", "PRON", "CCONJ", "SCONJ", "AUX", "PART"}
EXCLUDED_ENTS = {"PER", "LOC", "ORG"}


@dataclass
class Params:
    target: float = 0.98
    floor: float = 0.88
    count_function_words: bool = True
    # ③ protect: which unknown words to keep (the 2% learning budget)
    protect: bool = True
    # "value" (default, 2026-12-13): keep the most learnable words, by
    # learning_value(), up to the budget. "legacy": only words with Zipf ≥
    # protect_min_zipf that repeat ≥ protect_min_repeats times.
    protect_mode: str = "value"
    protect_min_value: float = 4.0  # never spend the budget on a word below this (a rare one-off)
    protect_min_zipf: float = 4.0
    protect_min_repeats: int = 3
    # ④ order: "value" edits the least learnable words first and, near the
    # target, prefers the edit that lands closest to it; "count" (legacy)
    # edits the words most frequent in the text first.
    edit_order: str = "value"
    # learning_value() weights [invented, spec §16]
    value_w_freq: float = 1.0        # × Zipf (mean of news and general German)
    value_w_repeat: float = 0.5      # × occurrences in the text, capped:
    value_repeat_cap: int = 4        #   3–4 encounters is when a word sticks (Pellicer-Sánchez 2016)
    value_in_progress: float = 1.0   # already saved in LingQ below the known cut-off
    value_rare_penalty: float = 2.0  # Zipf < term_max_zipf: a one-off technical word
    gloss_first_n: int = 2
    # ④ substitute / delete
    substitute: bool = True
    delete: bool = True
    keep_meaning_adverbs: bool = True   # never delete time/logic/frequency/negation adverbs (§25)
    # §34: more deletions that drop a fact or break the German, from reading
    # the 28 deletions of 2026-12-23 (10 wrong): never delete an adverbial
    # adjective (ADJD: no ADJD deletions at all; they say how or how surely,
    # hilflos, offenbar), a directional adverb (von der Höhe herab), a
    # duration (jahrzehntelang), the focus of "was für ein" (was für einen
    # anstrengenden Beruf!), or the head of an extended attribute the parser
    # split off (im Vergleich zu seinem Umfang kläglich dünnen Beine); and run
    # the agreement check on deletions (Auswahl geeigneter Stämme).
    # Default on (2026-12-23, §34): six texts, maintainer, 10 → 4 wrong
    # deletions, no good one lost, −0.15 pts mean.
    delete_guards: bool = True
    max_candidates: int = 10
    # Experiment: more candidate sources (vocab98.sources), "+"-joined names.
    # Their words rank below thesaurus synonyms and pass the same gates, plus
    # the agreement check. Empty = off.
    extra_sources: str = ""
    # Experiments, all off by default.
    span_ignore_fillers: bool = False   # WP1: an inserted article or "also" isn't a mismatch
    candidate_order: str = "frequency"  # "ngram": rank candidates by how well they read in the slot
    collocation_measure: str = "count"  # "pmi": reject a swap whose word pair is much weaker (smoothed PMI)
    collocation_pmi_drop: float = 3.0   # [invented]
    sense_vectors: bool = False         # WP1/4: corpus vectors may pass a swap the gloss check rejects
    sense_min_sim: float = 0.45         # [invented]
    clause_trim: bool = False           # WP7: cut clauses with unknown words, up to trim_max_words
    acceptance_model: str = ""          # WP3: JSON weights; replaces the dictionary, span, n-gram and collocation gates
    # D2: a synonym the reader is learning (LingQ 3–4 under the known
    # cut-off) ranks after known ones. It adds an encounter, not coverage.
    learning_swaps: bool = False
    # -- frequency swaps: interim stand-in for the comprehension formula --
    # Off by default. When no synonym is known (or learning), allow an
    # unknown synonym that is clearly more common than the original: both
    # words are unknown, but the reader is likelier to half-know the common
    # one and will meet it again. It doesn't move the 0/1 coverage score, so
    # it is reported separately (edits kind "frequency"). Same checks as any
    # swap. When the formula lands, understand_score() is the one function
    # to replace; see its docstring.
    # §21: Apple's on-device model proposes replacement words (base forms);
    # they go through the same checks as thesaurus synonyms. Needs a
    # Proposer passed to run().
    llm_candidates: bool = False
    # §30: a model chooses among the vetted swap candidates for each word, in
    # its sentence (or says none fits); needs a Chooser passed to run().
    llm_choose: bool = False
    # deterministic subject–verb / noun-phrase agreement check (agreement.py)
    # on every swap; always on for model-proposed words
    agreement_check: bool = False
    frequency_swaps: bool = False
    frequency_min_gain: float = 0.5   # Zipf points over the original (≈ 3× as frequent)
    frequency_min_zipf: float = 4.0   # the replacement itself must be common (≈ top 6,000 lemmas)
    allow_partial: bool = True
    w_vec: float = 2.0
    # ⑤ checks
    chrf_min: float = 55.0
    cos_min: float = 0.85
    chrf_min_delete: float = 45.0
    cos_min_delete: float = 0.80
    # cosine of only the English words a swap changed; sentence scores
    # dilute a one-word swap (calibrated by hand on 11 pairs, 2026-12-13)
    span_cos_min: float = 0.50
    compound_heads: bool = True
    # B: swap a noun for a broader one the reader knows (Odenet hypernyms,
    # up to hypernym_depth levels). Loses detail on purpose, so the word-level
    # meaning check uses its own, lower threshold. Off: on the six texts 6 of
    # 7 accepted swaps were wrong (Fleiß → Spaß, Widerstand → Krieg), spec §13.
    hypernyms: bool = False
    hypernym_depth: int = 2
    hypernym_span_min: float = 0.35
    # a compound → head swap may drop up to this many English words (and add none)
    head_max_dropped_words: int = 2
    # False = accept every swap that inflects: the ceiling for statistics alone
    checks: bool = True
    para_cos_flag: float = 0.90
    # ⑦ stop
    max_changed_share: float = 0.15
    # -- fixes from the 2026-12-13 review (spec §9) --
    quote_max_tokens: int = 6        # never edit inside a quotation this short (a term, a title)
    dict_check: bool = True          # a synonym must share an English gloss with the original's sense
    # "exact" (default): glosses must share a word. "embedding": they may
    # match by meaning (increase ~ raise). Hand-calibrated on 24 pairs, 0.6
    # looked clean, but on the six texts (2026-12-13) it added +0.0–0.4
    # points and 4 wrong of 11 new swaps (Rad → Fahrrad, wesentliche →
    # wichtige Mengen, Strom erzeugen → schaffen, Unabhängigkeit → Freiheit),
    # with good and bad scores overlapping (0.61–0.79). Kept as an option;
    # context errors are the phase 2 fit check's job.
    dict_match: str = "exact"
    dict_sim_min: float = 0.60
    collocation_check: bool = True   # reject if the original word pair is attested and the new one isn't
    # A: trigram language model (Stupid Backoff over ~5M Leipzig sentences).
    # Reject a swap whose changed words + the two after them read much worse
    # than the original: mean log score difference below ngram_min_delta.
    ngram_check: bool = True
    ngram_min_delta: float = -1.0    # SLOR-normalised; calibrated on 49 reviewed swaps, spec §13
    collocation_min_orig: int = 2
    # Statistics plan WP1: the English stem used to find the edited word's
    # chunk (span_near) and its sense (_dict_reason) matches merge/merged,
    # increase/increased, stop/stopped. Off = the legacy stem, which doesn't
    # (on by default since 2026-12-25, design §33).
    en_stem_fix: bool = True
    # Statistics plan WP0: run every gate on every attempt and log each
    # verdict in Attempt.gates. Decisions don't change (the first failing
    # gate in the usual order still decides); it costs one LanguageTool call
    # per attempt instead of per attempt that passed the cheaper gates.
    log_all_gates: bool = False
    candidate_policy: str = "best-first"  # or "consistent" (R1: one synonym per lemma, everywhere)
    # -- what the percentage counts ("core coverage") --
    # Defaults chosen by the maintainer, 2026-12-13 (spec §14). Each is a switch;
    # every report also shows full coverage, with none of these applied.
    # Set aside, like names and numbers:
    exclude_terms: bool = True       # rare words (Zipf < term_max_zipf) of the term_pos kinds
    term_max_zipf: float = 3.0
    term_pos: tuple = ("NOUN", "ADJ", "ADV")  # not verbs: a verb carries what happens
    exclude_acronyms: bool = True    # DDR, SED, BMV
    terms_need_known_head: bool = True  # a rare compound is set aside only if its head is known
    # Counted as known:
    cognates_known: bool = True      # Infrastruktur, Innovation: a WikDict gloss spelled alike
    # How a cognate is recognised (cognates.py, §25). "normalised" compares
    # spellings after mapping German conventions onto English ones (k/z→c,
    # ph→f, -ieren→-ate …: Konflikt, Fotografie, spinnen); "raw" is §14's
    # plain spelling ratio. cognate_context: the sentence's machine
    # translation must use the cognate (drops false friends: Wende ≠ Wend,
    # EEG-Novelle ≠ novella, Konzern ≠ concern). Legacy: LEGACY_COGNATES.
    cognate_match: str = "normalised"
    cognate_min_ratio: float = 0.8
    cognate_min_len: int = 3         # under 5 letters the normalised spelling must match exactly
    cognate_context: bool = True
    # A synonym the reader doesn't know but that is a cognate (Konflikt for
    # Auseinandersetzung) may be swapped in, ranked below known synonyms;
    # with cognate_context the edited sentence's translation must use it.
    # "nouns" (default): 3 of 3 accepted noun swaps good (Abbildung →
    # Illustration, Senkung → Reduktion); verbs, adjectives and adverbs went
    # to register-marked Latinate doublets (aufrecht → vertikal, untersuchen
    # → inspizieren), 0 of 5 good. "all" or "off" (§29).
    cognate_swaps: str = "nouns"
    word_families_known: bool = True  # Unabhängigkeit ← abhängig, Reisende ← reisen
    floor_needs_general: bool = True  # the floor uses min(news, general German) frequency
    known_zipf_floor: float = 5.0    # roughly the top 900 forms; 0 = off. The maintainer's own list
                                     # has 76–96% of saved words this common at level 3+;
                                     # a stand-in for the comprehension formula's ability term
    gloss_once_nouns: bool = True    # a repeated unknown noun is glossed at its first
                                     # occurrence; later occurrences count as covered
    # -- compression (extractive), optional --
    # Off by default: it breaks stories. When on, it always runs *before*
    # replacement (maintainer, 2026-12-13): fewer edits, less risk to accuracy.
    # Meant for news and Wikipedia; whether to use it is the caller's choice.
    compress: bool = False
    # §31: after the edits, drop the fewest, least important sentences needed
    # for the target, within caps (§26: +0.9 to +2.5 points at 15%). Off by
    # default; the caller decides, never for stories.
    trim_to_target: bool = False
    trim_max_words: float = 0.15
    trim_max_importance: float = 0.15
    # Only verbless, list-like sentences (board-member lines, enumerations):
    # unrestricted trimming cut plot (Rumpelstilzchen) and key facts (DB's
    # founding as a stock company), §31.
    trim_only_lists: bool = True
    compress_keep: float = 0.70      # share of counted tokens kept
    compress_beta: float = 1.0       # how hard unknown words push a sentence out
    compress_position_bonus: float = 1.0  # first sentence of a paragraph: importance × (1 + bonus)
    compress_mmr: float = 0.5        # redundancy penalty (MMR)
    compress_cost_r: float = 0.5     # gain / length^r (cost-scaled greedy)
    drop_parentheticals: bool = True


@dataclass
class Tok:
    idx: int
    para: int
    sent: int
    text: str
    ws: str
    lemma: str
    key: str
    pos: str
    tag: str
    morph: str
    dep: str
    counted: bool
    sent_start: bool
    particle: int | None = None
    particle_of: int | None = None
    delete_span: list[int] | None = None
    quoted: bool = False
    is_term: bool = False
    is_acronym: bool = False
    term_head: str | None = None     # a rare compound's head noun (Schienengüterverkehr → Verkehr)
    counted_full: bool = False       # counted before any set-aside rule (full coverage)
    cognate: bool = False
    cognate_gloss: str | None = None     # the English word it resembles
    cognate_unconfirmed: bool = False    # a spelling match the sentence's translation didn't use
    family_base: str | None = None   # a known base word (word families), set per reader in Doc


@dataclass
class Edit:
    kind: str  # synonym | delete
    key: str
    new: str | None
    sent: int
    changes: dict[int, str]
    before: str
    after: str
    en_before: str = ""
    en_after: str = ""
    chrf: float = 0.0
    cos: float = 0.0


@dataclass
class Attempt:
    kind: str
    key: str
    new: str | None
    before: str
    after: str
    en_before: str
    en_after: str
    chrf: float
    cos: float
    grammar_new: list[str]
    accepted: bool
    reason: str
    span_removed: str = ""
    span_added: str = ""
    span_cos: float | None = None
    dict_sim: float | None = None    # meaning match of the glosses (None: exact match or no check)
    dict_pair: str = ""              # the two glosses that matched best
    ngram_delta: float | None = None  # LM: edited minus original, mean log score (negative = reads worse)
    gates: dict | None = None        # log_all_gates: every gate's verdict (True = pass, None = not applicable)


# -- ① analyse -------------------------------------------------------------

def analyse(res: Resources, paragraphs: list[str], params: Params, docs: list | None = None,
            cognate_verdicts: dict | None = None, cognate_pending: list | None = None) -> list[Tok]:
    """`docs`: spaCy docs already parsed for these paragraphs (e.g. a batch
    from nlp.pipe), to skip parsing them again. `cognate_verdicts` (lemma →
    (confirmed, gloss)) reuses in-context cognate decisions, e.g. a
    sentence's own for its paraphrases. `cognate_pending`: collect the
    cognate checks that still need a translation there instead of
    translating now (resolve_cognates() finishes them, batched)."""
    toks: list[Tok] = []
    sent_id = -1
    sent_texts: dict[int, str] = {}
    for p_i, para in enumerate(paragraphs):
        doc = docs[p_i] if docs is not None else res.nlp(para)
        base = len(toks)
        for sent in doc.sents:
            sent_id += 1
            sent_texts[sent_id] = sent.text
            for t in sent:
                lemma = res.repair_lemma(res.modern(t.lemma_), t.text)
                if t.pos_ in ("ADJ", "ADV") and lemma[:1].isupper():
                    # sentence-initial "Öffentlicher" keeps its capital and ending in spaCy
                    low = lemma[:1].lower() + lemma[1:]
                    lemma = next((low[: len(low) - len(e)] for e in ("", "er", "es", "en", "em", "e")
                                  if low.endswith(e) and low[: len(low) - len(e)] in res.lemma_zipf), low)
                if t.tag_ == "VVIZU":  # spaCy keeps "zu": abzuriegeln → abriegeln
                    low = t.text.lower()
                    p = separable_prefix(low)
                    if p and low[len(p):].startswith("zu"):
                        lemma = p + low[len(p) + 2:]
                counted = (
                    t.is_alpha
                    and t.pos_ not in ("PROPN", "X")
                    and t.ent_type_ not in EXCLUDED_ENTS
                    and not t.like_num
                    and (params.count_function_words or t.pos_ not in FUNCTION_POS)
                )
                toks.append(Tok(
                    idx=base + t.i, para=p_i, sent=sent_id, text=t.text, ws=t.whitespace_,
                    lemma=lemma, key=lemma, pos=t.pos_, tag=t.tag_, morph=str(t.morph),
                    dep=t.dep_, counted=counted, sent_start=(t.i == sent.start),
                ))
        # separable verbs: the particle (dep svp) joins its verb into one unit
        for t in doc:
            if t.dep_ == "svp" and t.head.pos_ in ("VERB", "AUX") and t.head.i != t.i:
                verb, part = toks[base + t.head.i], toks[base + t.i]
                unit = part.text.lower() + verb.lemma
                verb.key = part.key = unit
                verb.particle, part.particle_of = part.idx, verb.idx
        # deletable optional modifiers
        for t in doc:
            span = _deletable(t, res, params.keep_meaning_adverbs, params.delete_guards)
            if span:
                toks[base + t.i].delete_span = [base + i for i in span]
        # short quotations are terms or titles („antifaschistischer Schutzwall“)
        for m in re.finditer(r"„[^“”\"]*[“”\"]|»[^«]*«|«[^»]*»|\"[^\"]*\"", para):
            inside = [t for t in doc if m.start() < t.idx < m.end() - 1]
            if len([t for t in inside if t.is_alpha]) <= params.quote_max_tokens:
                for t in inside:
                    toks[base + t.i].quoted = True
    # a term quoted once is a term everywhere („Schutzwall“ unquoted later)
    quoted_keys = {t.key for t in toks if t.quoted and t.text.isalpha()}
    for t in toks:
        if t.key in quoted_keys:
            t.quoted = True
    for t in toks:
        t.counted_full = t.counted
        if t.counted and t.text.isupper() and len(t.text) >= 2:
            t.is_acronym = True
            if params.exclude_acronyms:
                t.counted = False
        if t.counted and t.pos in params.term_pos and res.zipf_lemma(t.key) < params.term_max_zipf:
            t.is_term = True
            if t.pos == "NOUN":
                t.term_head = res.compound_head(t.key, lambda h: True)
            if params.exclude_terms:
                t.counted = False
    _mark_cognates(res, toks, sent_texts, params, cognate_verdicts, cognate_pending)
    return toks


# The §14 rule, for comparisons: plain spelling ratio, 5+ letters, no context.
LEGACY_COGNATES = {"cognate_match": "raw", "cognate_min_len": 5, "cognate_context": False}
# Everything as when the frozen regression baselines were made (before §16
# and §25), for comparisons and the regression tests.
LEGACY = {"edit_order": "count", "protect_mode": "legacy", "keep_meaning_adverbs": False, "cognate_swaps": "off",
          "delete_guards": False, "en_stem_fix": False,
          **LEGACY_COGNATES}


def _mark_cognates(res: Resources, toks: list[Tok], sent_texts: dict[int, str], params: Params,
                   verdicts: dict | None = None, defer: list | None = None) -> None:
    from vocab98 import cognates

    pending: list[tuple[Tok, list[str], str]] = []
    for t in toks:
        if not t.counted_full:
            continue
        glosses = cognates.matching_glosses(res.glosses(t.key), t.key, params.cognate_match,
                                            params.cognate_min_ratio, params.cognate_min_len)
        if not glosses:
            continue
        if not params.cognate_context:
            t.cognate, t.cognate_gloss = True, glosses[0]
        elif verdicts is not None and t.key in verdicts:
            ok, gloss = verdicts[t.key]
            t.cognate, t.cognate_unconfirmed, t.cognate_gloss = ok, not ok, gloss
        else:
            pending.append((t, glosses, sent_texts[t.sent]))
    if defer is not None:
        defer.extend(pending)
    else:
        resolve_cognates(pending)


def resolve_cognates(pending: list) -> None:
    """Translate the sentences of pending cognate checks in one batch and
    mark each word confirmed (its sentence's translation uses the English
    word) or unconfirmed."""
    if not pending:
        return
    from vocab98 import cognates

    sents = sorted({s for _, _, s in pending})
    english = dict(zip(sents, cognates.translate(sents)))
    for t, glosses, sent in pending:
        hit = [g for g in glosses if cognates.used_in(english[sent], [g])]
        if hit:
            t.cognate, t.cognate_unconfirmed, t.cognate_gloss = True, False, hit[0]
        else:
            t.cognate, t.cognate_unconfirmed, t.cognate_gloss = False, True, glosses[0]


def cognate_verdicts(toks: list[Tok]) -> dict:
    """lemma → (confirmed, gloss) for the cognate decisions in `toks`."""
    return {t.key: (t.cognate, t.cognate_gloss) for t in toks if t.cognate or t.cognate_unconfirmed}


# Adjectives that say *which* thing is meant, not what it's like: deleting
# them changes the facts (stellvertretende Vorsitzende → Vorsitzende,
# dem belgischen Eisenbahnnetz → dem Eisenbahnnetz). Spec §15.
RESTRICTIVE_SUFFIXES = ("isch", "al", "ell", "är", "iv", "eigen")  # not "ar": wunderbar; bundeseigen
RESTRICTIVE_WORDS = {
    "stellvertretend", "ehemalig", "sogenannt", "früher", "damalig", "derzeitig", "jetzig",
    "heutig", "bisherig", "künftig", "zukünftig", "erst", "letzt", "einzig", "gesamt",
    "gemeinsam", "eigen", "privat", "staatlich", "öffentlich", "kombiniert", "amtierend",
    "geschäftsführend", "kommissarisch", "designiert", "voraussichtlich", "jeweilig",
}


# Adjectives that carry a quantity or duration: deleting them drops a fact
# (Gregor's "fünfjährigen Dienstes" → "Dienstes", gold set sw-00, §32).
QUANTITY_SUFFIXES = ("jährig", "tägig", "wöchig", "monatig", "stündig", "minütig", "sekündig",
                     "prozentig", "stellig", "köpfig", "teilig", "fach", "malig")
# §34 (delete_guards): durations, "for decades" (jahrzehntelang, tagelang)
DURATION_SUFFIXES = ("jahrelang", "zehntelang", "hundertelang", "tagelang", "wochenlang", "monatelang",
                     "stundenlang", "minutenlang", "sekundenlang", "nächtelang", "lebenslang")
# §34 (delete_guards): directional adverbs complete a phrase (von der Höhe
# herab, die Treppe hinauf); deleting them changes the motion or the sense
DIRECTIONAL_ADVERBS = {"empor", "entlang", "fort", "weg", "zurück", "vorbei", "abwärts", "aufwärts"}


def _directional(lemma: str) -> bool:
    low = lemma.lower()
    return low in DIRECTIONAL_ADVERBS or (low[:3] in ("her", "hin") and len(low) > 4
                                          and low[3:] in ("ab", "unter", "auf", "aus", "ein", "über", "an",
                                                          "um", "bei", "nieder", "vor", "zu", "durch", "weg"))


def _guarded(t) -> bool:
    """§34: deletions that drop a fact or break the German (delete_guards)."""
    sent = t.sent
    low = t.text.lower()
    if t.tag_ == "ADJD" and t.dep_ == "mo":
        return True   # manner: "flimmerten ihm hilflos vor den Augen"
    if t.tag_ == "ADV" and _directional(t.lemma_):
        return True
    if t.tag_ in ("ADJA", "ADJD", "ADV") and (low.endswith(DURATION_SUFFIXES)
                                               or t.lemma_.lower().endswith(DURATION_SUFFIXES)):
        return True
    if t.tag_ == "ADJA" and t.head.i > t.i:
        # an extended attribute the parser split off: a noun between the head
        # noun's leftmost dependent and the adjective (Seine vielen, im
        # Vergleich zu seinem Umfang kläglich dünnen Beine). Plain word order
        # (weil die Regierung neue Steuern plant) has none.
        first = min([k.i for k in t.head.children if k.i < t.i] + [t.i])
        if any(t.doc[j].pos_ in ("NOUN", "PROPN") for j in range(first + 1, t.i)):
            return True
        # the focus of an exclamation: was für (ein) … (was für einen anstrengenden Beruf!)
        j = t.i - 1
        while j > sent.start and t.doc[j].tag_ in ("ART", "ADV", "ADJD", "ADJA"):
            j -= 1
        if j > sent.start and t.doc[j].lower_ == "für" and t.doc[j - 1].lower_ == "was":
            return True
    return False


def _restrictive(t, res) -> bool:
    # spaCy doesn't always reduce an adjective (bundeseigener stays
    # bundeseigener), so check the form minus its ending too
    low = t.text.lower()
    stems = {t.lemma_.lower(), low} | {low[: -len(e)] for e in ("er", "es", "en", "em", "e")
                                       if low.endswith(e) and len(low) - len(e) >= 3}
    if any(s in RESTRICTIVE_WORDS or s.endswith(RESTRICTIVE_SUFFIXES) for s in stems):
        return True
    if any(s.endswith(QUANTITY_SUFFIXES) for s in stems):
        return True
    # a fixed term: this adjective + noun pair recurs in the corpus (kombinierter Verkehr)
    if t.tag_ == "ADJA" and t.head.pos_ in ("NOUN", "PROPN") and res is not None:
        return res.bigram(t.text, t.head.text) >= 3
    return False


# Adverbs that carry time, sequence, logic, frequency, approximation or
# negation: deleting them changes what the sentence says (neun Jahre vorher
# → neun Jahre; insofern … als → … als; die langfristig … ablösen sollte).
# Degree and emphasis adverbs (durchaus, sehr, besonders) stay deletable.
# Spec §25; keep_meaning_adverbs=false restores the earlier behaviour.
MEANING_ADVERBS = {
    # time and sequence
    "vorher", "zuvor", "nachher", "danach", "davor", "damals", "bereits", "schon", "noch", "erst",
    "wieder", "abermals", "erneut", "nochmals", "wiederum", "bisher", "bislang", "inzwischen", "mittlerweile", "später", "früher", "zunächst",
    "zuerst", "zuletzt", "schließlich", "endlich", "seitdem", "seither", "fortan", "künftig",
    "zukünftig", "jetzt", "nun", "gleichzeitig", "sofort", "bald", "kürzlich", "vorübergehend",
    "dauerhaft", "langfristig", "kurzfristig", "mittelfristig", "immer", "nie", "niemals", "stets",
    # frequency
    "oft", "häufig", "selten", "manchmal", "meist", "meistens", "gelegentlich",
    # logic and connection
    "insofern", "insoweit", "deshalb", "daher", "darum", "deswegen", "dennoch", "trotzdem", "jedoch",
    "allerdings", "also", "nämlich", "sonst", "außerdem", "zudem", "ebenfalls", "auch", "ebenso",
    "hingegen", "dagegen", "stattdessen", "umgekehrt", "folglich", "somit", "überdies", "ferner",
    "darüber hinaus",
    # scope, negation, approximation
    "nur", "sogar", "nicht", "kaum", "fast", "beinahe", "etwa", "rund", "ungefähr", "circa",
    "mindestens", "höchstens", "allein", "lediglich", "ausschließlich", "überwiegend", "teilweise",
}


# Interchangeable members of MEANING_ADVERBS: a paraphrase may swap within a group.
MEANING_ADVERB_GROUPS = [
    {"vorher", "zuvor", "davor", "früher"}, {"danach", "nachher", "später"},
    {"wieder", "abermals", "erneut", "nochmals", "wiederum"}, {"bisher", "bislang"}, {"inzwischen", "mittlerweile"}, {"zunächst", "zuerst"},
    {"seitdem", "seither", "fortan", "von da an", "ab da", "ab dann"}, {"oft", "häufig"},
    {"meist", "meistens", "in der regel"}, {"nie", "niemals"}, {"immer", "stets"},
    {"künftig", "zukünftig", "in zukunft"}, {"langfristig", "auf lange sicht", "auf dauer"},
    {"kurzfristig", "auf kurze sicht"}, {"gleichzeitig", "zugleich", "zur gleichen zeit"},
    {"deshalb", "daher", "darum", "deswegen", "folglich", "somit"},
    {"also", "d. h.", "d.h.", "das heißt"}, {"jedoch", "allerdings"}, {"außerdem", "zudem", "überdies", "ferner", "darüber hinaus"},
    {"ebenfalls", "auch", "ebenso"}, {"hingegen", "dagegen"},
    {"nur", "lediglich", "allein", "ausschließlich"}, {"teilweise", "zum teil"},
    {"fast", "beinahe"}, {"etwa", "rund", "ungefähr", "circa", "ca."}, {"nicht", "kein"},
]


def lost_meaning_adverbs(res: Resources, before: str, after: str) -> list[str]:
    """MEANING_ADVERBS in `before` that `after` lost, with no word of the same
    group in their place: the round trip's version of the deletion guard
    (a paraphrase dropped *fortan*, §25)."""
    def lemmas(text):
        # separable verb particles aren't adverbs: "kam … wieder" → "kehrte … zurück"
        # keeps the meaning (gold set sw-02, §32)
        toks = [t for t in res.nlp(text) if t.dep_ != "svp"]
        return [t.lemma_.lower() for t in toks] + [t.text.lower() for t in toks]
    old, new, after_low = lemmas(before), set(lemmas(after)), " ".join(after.lower().split())
    lost = []
    for w in dict.fromkeys(old):
        if w not in MEANING_ADVERBS and w not in ("kein", "ca."):
            continue
        group = next((g for g in MEANING_ADVERB_GROUPS if w in g), {w})
        if not (group & new) and not any(" " in g and g in after_low for g in group):
            lost.append(w)
    return lost


def _deletable(t, res=None, keep_meaning_adverbs: bool = False, guards: bool = False) -> list[int] | None:
    sent = t.sent
    if guards and _guarded(t):
        return None
    prev = t.doc[t.i - 1] if t.i > sent.start else None
    nxt = t.doc[t.i + 1] if t.i + 1 < sent.end else None
    if t.dep_ in ("cj", "cd") or any(c.dep_ in ("cj", "cd") for c in t.children):
        return None
    lists = (",", "und", "oder", "sowie")
    if (prev is not None and prev.text in lists) or (nxt is not None and nxt.text in lists):
        return None  # coordination or a list: deleting one member breaks it
    if t.tag_ == "ADJA" and t.text[:1].isupper() and t.i > sent.start:
        return None  # a capitalised "adjective" mid-sentence is a noun (Flüchtende)
    if t.tag_ in ("ADJA", "ADJD") and _restrictive(t, res):
        return None
    if t.tag_ == "ADJA" and t.dep_ == "nk" and t.head.pos_ in ("NOUN", "PROPN"):
        kids = list(t.children)
        if any(k.pos_ != "ADV" or list(k.children) for k in kids):
            return None
        span = sorted([t.i] + [k.i for k in kids])
        if span != list(range(span[0], span[-1] + 1)):
            return None
        return span
    if keep_meaning_adverbs and t.tag_ in ("ADJD", "ADV") and t.lemma_.lower() in MEANING_ADVERBS:
        return None
    if t.tag_ in ("ADJD", "ADV") and t.dep_ == "mo" and t.head.pos_ in ("VERB", "AUX"):
        # clause-initial (the Vorfeld): deleting it breaks verb-second order
        if prev is None or prev.is_punct or list(t.children):
            return None
        return [t.i]
    return None


# -- ② score ---------------------------------------------------------------

class Doc:
    def __init__(self, res: Resources, toks: list[Tok], reader: Reader, params: Params):
        self.res, self.toks, self.reader, self.params = res, toks, reader, params
        self.repl: dict[int, str] = {}  # token → new text ("" = deleted)
        self.known_now: dict[int, bool] = {}
        self.edits: list[Edit] = []
        self.by_sent: dict[int, list[Tok]] = collections.defaultdict(list)
        for t in toks:
            self.by_sent[t.sent].append(t)
        known_fn = lambda w: reader.knows(w, w)
        # a rare compound is only set aside if the reader knows its head
        # (Schienengüterverkehr with Verkehr known); otherwise it counts
        if params.exclude_terms and params.terms_need_known_head:
            for t in toks:
                if t.is_term and t.term_head and not reader.knows(t.term_head, t.term_head):
                    t.counted = True
        for t in toks:
            if t.counted_full and t.pos in ("NOUN", "ADJ", "ADV", "VERB") and not reader.knows(t.key, t.text):
                t.family_base = res.family_base(t.key, known_fn)
        # plain: the reader's vocabulary only (full coverage); base: plus the rules
        self.plain_known = {t.idx: reader.knows(t.key, res.modern(t.text)) for t in toks}
        floor = params.known_zipf_floor
        self.base_known = {t.idx: self.plain_known[t.idx]
                           or (params.cognates_known and t.cognate)
                           or (params.word_families_known and t.family_base is not None)
                           or (floor > 0 and self._common(t, floor))
                           for t in toks}
        self.dropped_sents: set[int] = set()   # compression
        self.dropped_toks: set[int] = set()    # parentheticals

    def compound_siblings(self) -> dict[str, set[str]]:
        """Every noun that ends a compound in this text → the distinct words
        in the text built on it, the bare noun included (Energie →
        {Windenergie, Sonnenenergie, Kernenergie, Energie})."""
        if not hasattr(self, "_siblings"):
            nouns = {t.key for t in self.toks if t.pos == "NOUN"}
            sib: dict[str, set[str]] = collections.defaultdict(set)
            for key in nouns:
                for h in self.res.compound_heads_all(key):
                    sib[h].add(key)
            for h in list(sib):
                if h in nouns:
                    sib[h].add(h)
            self._siblings = dict(sib)
        return self._siblings

    def _common(self, t: Tok, floor: float) -> bool:
        """Common in news *and* in general German (web, mixed): newsy words
        (vorsitzend, Konzern) don't pass on news frequency alone."""
        z = self.res.zipf_lemma(t.key)
        if self.params.floor_needs_general and self.res.general_zipf:
            z = min(z, self.res.zipf_general(t.key))
        return z >= floor

    def known(self, t: Tok) -> bool:
        return self.known_now.get(t.idx, self.base_known[t.idx])

    def alive(self, t: Tok) -> bool:
        return (self.repl.get(t.idx) != "" and t.sent not in self.dropped_sents
                and t.idx not in self.dropped_toks)

    def counted(self) -> list[Tok]:
        return [t for t in self.toks if t.counted and self.alive(t)]

    def coverage(self, toks: list[Tok] | None = None, glossed: set[str] = frozenset()) -> float:
        toks = self.counted() if toks is None else [t for t in toks if t.counted and self.alive(t)]
        if not toks:
            return 1.0
        covered, seen = 0, set()
        for t in toks:  # text order: a noun's first occurrence carries its gloss
            if self.known(t) or t.key in glossed:
                covered += 1
            elif self.params.gloss_once_nouns and t.pos == "NOUN":
                covered += t.key in seen
                seen.add(t.key)
        return covered / len(toks)

    def coverage_full(self) -> float:
        """Full coverage: every word that isn't a name or a number, known only
        if the reader's vocabulary says so (or an edit made it known). None of
        the set-aside or counted-as-known rules, no gloss-once."""
        toks = [t for t in self.toks if t.counted_full and self.alive(t)]
        if not toks:
            return 1.0
        return sum(1 for t in toks if self.known_now.get(t.idx, self.plain_known[t.idx])) / len(toks)

    def auto_glossed_nouns(self) -> list[str]:
        """Unknown nouns that occur 2+ times: glossed once under gloss_once_nouns."""
        if not self.params.gloss_once_nouns:
            return []
        c = collections.Counter(t.key for t in self.counted() if not self.known(t) and t.pos == "NOUN")
        return sorted(k for k, n in c.items() if n >= 2)

    def changed_share(self) -> float:
        kept = [t for t in self.toks if t.counted and t.sent not in self.dropped_sents
                and t.idx not in self.dropped_toks]
        return len([t for t in kept if t.idx in self.repl]) / max(len(kept), 1)

    def render_sent(self, sent: int, extra: dict[int, str] | None = None, original: bool = False) -> str:
        repl = {} if original else {**self.repl, **(extra or {})}
        out = []
        for t in self.by_sent[sent]:
            if t.idx in self.dropped_toks and not original:
                continue
            if t.idx in repl:
                if repl[t.idx] == "":
                    continue
                out.append(repl[t.idx] + t.ws)
            else:
                out.append(t.text + t.ws)
        s = "".join(out)
        s = re.sub(r"\s+([,.;:!?])", r"\1", s)
        s = re.sub(r"\(\s*\)", "", s)
        s = re.sub(r"  +", " ", s).strip()
        if s and s[0].islower() and self.by_sent[sent][0].text[:1].isupper():
            s = s[0].upper() + s[1:]
        return s

    def render_para(self, para: int, original: bool = False) -> str:
        sents = sorted({t.sent for t in self.toks if t.para == para})
        if not original:
            sents = [s for s in sents if s not in self.dropped_sents]
        return " ".join(self.render_sent(s, original=original) for s in sents)


# -- ④ candidates and inflection ---------------------------------------------

def _feats(morph: str) -> dict[str, str]:
    return dict(kv.split("=", 1) for kv in morph.split("|") if "=" in kv)


def _family(tag: str) -> str | None:
    if tag.startswith("NN"):
        return "NN"
    if tag.startswith("VV"):
        return "VV"
    if tag in ("ADJA", "ADJD"):
        return "ADJ"
    if tag == "ADV":
        return "ADV"
    return None


def _has_family(res: Resources, word: str, fam: str) -> bool:
    tags = {"NN": ("NN",), "VV": ("VVFIN", "VVINF", "VVPP", "VVIZU"),
            "ADJ": ("ADJA", "ADJD"), "ADV": ("ADV", "ADJD")}[fam]
    return any((word, tg) in res.by_lemma_tag for tg in tags)


# A verb's bare stem is rarely a synonym: the prefix carries the meaning
# (beitragen → tragen, zurücklegen → legen, erbringen → bringen).
VERB_PREFIXES = ("zurück", "zusammen", "durch", "unter", "über", "nach", "miss", "ent", "zer", "ver",
                 "auf", "aus", "bei", "ein", "mit", "vor", "weg", "her", "hin", "ab", "an", "be",
                 "er", "ge", "zu", "um")


def bare_stem_of(key: str, cand: str) -> bool:
    return (len(key) > len(cand) and key.endswith(cand)
            and key[: len(key) - len(cand)].lower() in VERB_PREFIXES)


PREPOSITIONS = {
    "vor", "nach", "bei", "mit", "zu", "an", "auf", "aus", "über", "unter", "um", "durch",
    "gegen", "ohne", "für", "seit", "bis", "ab", "hinter", "neben", "zwischen", "während",
    "wegen", "trotz", "in", "von", "außer", "gegenüber", "entlang", "innerhalb", "außerhalb",
}


def _in_list(d: Doc, t: Tok) -> bool:
    """A coordinated item (Windenergie, Sonnenenergie und Wasserkraft)."""
    if t.dep in ("cj", "cd"):
        return True
    sent = d.by_sent[t.sent]
    i = sent.index(t)
    near = {x.text for x in sent[max(0, i - 1): i + 2] if x is not t}
    return bool(near & {",", "und", "oder", "sowie", "bzw."})


def understand_score(d: Doc, w: str) -> tuple[float, str]:
    """How likely the reader is to understand `w`, as a ranking score, and
    the kind of swap it would be.

    Interim stand-in for the comprehension formula: a tier from the reader's
    vocabulary (known 10, learning 5, unknown 0) plus the word's Zipf
    frequency, so known words always outrank learning ones, which outrank
    unknown ones, and frequency breaks ties within a tier.

    To plug in a comprehension model (Lichtung's, or any other): return
    1 − p_unknown(w), with p_unknown from LingQ level,
    Zipf and the fitted ability θ, and gate frequency swaps on a minimum
    drop in p_unknown instead of frequency_min_gain. Doc.known() and the
    stop rule (expected coverage) change with it; nothing else does.
    """
    known = d.reader.knows(w, w)
    if known:
        return 10.0 + d.res.zipf_lemma(w), "synonym"
    if d.reader.is_learning(w, w):
        return 5.0 + d.res.zipf_lemma(w), "learning"
    return d.res.zipf_lemma(w), "frequency"


def _cognate_glosses(d: Doc, w: str) -> list[str]:
    from vocab98 import cognates

    p = d.params
    return cognates.matching_glosses(d.res.glosses(w), w, p.cognate_match, p.cognate_min_ratio, p.cognate_min_len)


def _vector_sim(res: Resources, a: str, b: str) -> float:
    if res.nlp is None:
        return 0.0
    va, vb = res.nlp.vocab[a], res.nlp.vocab[b]
    return float(va.similarity(vb)) if (va.has_vector and vb.has_vector) else 0.0


def candidates(d: Doc, t: Tok) -> tuple[list[tuple[str, float, bool, str]], str]:
    """Ranked (word, score, known, kind) and a reason if empty.

    kind: "synonym" (known), "learning", "frequency" (unknown but clearly
    more common, only with frequency_swaps) or "head" (compound → head).
    """
    res, p = d.res, d.params
    fam = _family(t.tag)
    if fam is None:
        return [], "pos"
    syns = res.synonyms(t.key)
    out = []
    if fam == "NN" and p.compound_heads and not _in_list(d, t):
        head = res.compound_head(t.key, lambda h: d.reader.knows(h, h))
        # the modifier is what tells this compound apart from its siblings in
        # the text (Wind-/Sonnen-/Bioenergie): cutting it erases the difference
        if head and len(d.compound_siblings().get(head, ())) < 2:
            out.append((head, 10.0 + res.zipf_lemma(head), True, "head"))
    if fam == "NN" and p.hypernyms:
        for h, depth in res.hypernyms(t.key, p.hypernym_depth):
            if d.reader.knows(h, h):
                # nearest broader term first; synonyms (score 10 + Zipf + sim) still rank above
                out.append((h, 9.0 + res.zipf_lemma(h) / 2 - depth, True, "hypernym"))
    proposer = getattr(d, "proposer", None)
    if p.llm_candidates and proposer is not None:
        sent = d.render_sent(t.sent)
        known_syn = {s.word for s in syns}
        for w in proposer.propose(t.key, t.text, t.pos, sent):
            if w in known_syn or not _has_family(res, w, fam):
                continue
            if fam == "VV" and bare_stem_of(t.key, w):
                continue
            score, kind = understand_score(d, w)
            if kind != "synonym":
                continue   # only words the reader knows: they're what raises coverage
            out.append((w, score - 0.5 + p.w_vec * _vector_sim(res, t.key, w), True, "llm"))
    if p.extra_sources:
        from vocab98 import sources

        have = {s.word for s in syns} | {c[0] for c in out}
        for name in p.extra_sources.split("+"):
            for rank, w in enumerate(sources.get(name)(d, t)):
                if (w in have or w == t.key or w.lower() in PREPOSITIONS or not _has_family(res, w, fam)
                        or w[:1].isupper() != (fam == "NN") or (fam == "VV" and bare_stem_of(t.key, w))):
                    continue
                if not d.reader.knows(w, w):
                    continue   # only words the reader knows raise coverage
                have.add(w)
                score = understand_score(d, w)[0] - 0.5 - 0.01 * rank + p.w_vec * _vector_sim(res, t.key, w)
                out.append((w, score, True, name))
    if not syns and not out:
        return [], "no_synonyms"
    any_family = False
    base_z = res.zipf_lemma(t.key)
    for s in syns:
        w = s.word
        if w.lower() in PREPOSITIONS:
            continue  # vorher → vor: an adverb's "synonym" that breaks the sentence
        if fam == "NN" and not w[:1].isupper():
            continue
        if fam != "NN" and not w[:1].islower():
            continue
        if not _has_family(res, w, fam):
            continue
        any_family = True
        score, kind = understand_score(d, w)
        z = res.zipf_lemma(w)
        if (p.cognates_known and kind in ("learning", "frequency")
                and (p.cognate_swaps == "all" or (p.cognate_swaps == "nouns" and fam == "NN"))
                and _cognate_glosses(d, w)):
            score, kind = 8.0 + z, "cognate"
        if kind == "learning" and not p.learning_swaps:
            continue
        if kind == "frequency" and not (p.frequency_swaps and z >= base_z + p.frequency_min_gain
                                        and z >= p.frequency_min_zipf):
            continue
        out.append((w, score + p.w_vec * _vector_sim(res, t.key, w), kind in ("synonym", "cognate"), kind))
    out = list({c[0]: c for c in reversed(out)}.values())
    out.sort(key=lambda x: (-x[1], x[0]))
    if not out:
        return [], "no_known_synonym" if any_family else "no_synonym_same_pos"
    return out[: p.max_candidates], ""


def _lookup(res: Resources, lemma: str, tag: str, feats: dict[str, str], keys: tuple[str, ...]) -> str | None:
    table = res.by_lemma_tag.get((lemma, tag))
    if not table:
        return None
    best, best_n = None, 0
    for f, (form, n) in table.items():
        ff = _feats(f)
        if all(ff.get(k) == feats.get(k) for k in keys) and n > best_n:
            best, best_n = form, n
    return best


VERB_KEYS = ("VerbForm", "Tense", "Mood", "Person", "Number")


def inflect(d: Doc, t: Tok, w: str) -> tuple[dict[int, str] | None, str]:
    """Changes {token: text} putting `w` in t's slot, or (None, reason)."""
    res = d.res
    feats = _feats(t.morph)
    fam = _family(t.tag)

    if fam == "NN":
        g0 = res.gender.get(t.lemma) or feats.get("Gender")
        g1 = res.gender.get(w)
        if not g0 or not g1 or g0 != g1:
            return None, "gender"
        form = _lookup(res, w, "NN", feats, ("Case", "Number"))
        if form is None and feats.get("Number") == "Sing" and feats.get("Case") != "Gen":
            form = w
        return ({t.idx: form}, "") if form else (None, "no_form")

    if fam == "ADJ":
        low, lem = t.text.lower(), t.lemma.lower()
        if low.startswith(lem):
            form = w + t.text[len(lem):]
            if form.lower() in res.attested:
                return {t.idx: _case(t, form)}, ""
        form = _lookup(res, w, t.tag, feats, tuple(feats))
        return ({t.idx: _case(t, form)}, "") if form else (None, "no_form")

    if fam == "ADV":
        return {t.idx: _case(t, w)}, ""

    # verbs
    if t.tag in ("VVPP", "VVINF") and t.text.lower() == t.lemma.lower():
        # erhalten, bekommen, vergessen: infinitive and participle look alike,
        # so spaCy's tag is a guess (erhalten → gewahrt, 2026-12-13 review)
        participles = {f.lower() for f, _ in res.by_lemma_tag.get((t.lemma, "VVPP"), {}).values()}
        if t.text.lower() in participles:
            return None, "ambiguous_form"
    if t.tag == "VVPP" and _has_sein_aux(d, t):
        return None, "aux_sein"
    p_new = separable_prefix(w)
    if p_new and not _has_family(res, w[len(p_new):], "VV"):
        p_new = None
    if t.tag == "VVIZU":
        form = (p_new + "zu" + w[len(p_new):]) if p_new else ("zu " + w)
        return {t.idx: form}, ""
    if t.particle is not None:  # split separable verb in the original
        base = w[len(p_new):] if p_new else w
        form = _lookup(res, base, t.tag, feats, VERB_KEYS)
        if form is None:
            return None, "no_form"
        return {t.idx: _case(t, form), t.particle: p_new or ""}, ""
    if p_new and t.tag == "VVFIN":
        return None, "separable"  # would need a particle at the clause end
    if t.tag == "VVINF":
        return {t.idx: w}, ""
    form = _lookup(res, w, t.tag, feats, VERB_KEYS)
    return ({t.idx: _case(t, form)}, "") if form else (None, "no_form")


def _case(t: Tok, form: str) -> str:
    if t.sent_start and t.pos != "NOUN" and form:
        return form[0].upper() + form[1:]
    return form


def _has_sein_aux(d: Doc, t: Tok) -> bool:
    lemmas = {x.lemma for x in d.by_sent[t.sent]}
    return "sein" in lemmas and "werden" not in lemmas and any(
        x.lemma == "sein" and x.pos == "AUX" for x in d.by_sent[t.sent])


# -- ⑤ checks ---------------------------------------------------------------

SOURCE_KINDS = ("odenet", "invdict", "morph", "compound", "pivot", "distrib", "ngramfill")
SWAP_KINDS = ("synonym", "learning", "frequency", "llm", "cognate", *SOURCE_KINDS)

def check(d: Doc, checker, kind: str, key: str, new: str | None,
          per_sent: dict[int, dict[int, str]], log: list[Attempt]) -> list[Edit] | None:
    """Run the cheap checks on every affected sentence; all must pass."""
    from vocab98.checks import new_grammar_errors

    p = d.params
    lenient = kind in ("delete", "head", "hypernym")
    chrf_min = p.chrf_min_delete if lenient else p.chrf_min
    cos_min = p.cos_min_delete if lenient else p.cos_min
    befores, currents, afters, sents = [], [], [], []
    for s, ch in per_sent.items():
        befores.append(d.render_sent(s, original=True))
        currents.append(d.render_sent(s))
        afters.append(d.render_sent(s, extra=ch))
        sents.append(s)
    # sentence level: against the original (cumulative drift)
    scores = checker.meaning(befores, afters)
    en_b = checker.mt.translate(befores)
    en_c = checker.mt.translate(currents)
    en_a = checker.mt.translate(afters)
    edits, ok_all = [], True
    swap = kind in SWAP_KINDS
    orig_stems = d.res.gloss_stems(key, p.en_stem_fix) if swap else set()
    for i, s in enumerate(sents):
        c, cos = scores[i]
        rem, add, sc = ("", "", None)
        if swap:
            # word level: only the chunk that holds the edited word
            fillers = frozenset()
            if p.span_ignore_fillers:
                fillers = frozenset({"the", "a", "an"} | ({"also"} if "also" in d.res.glosses(key) else set()))
            rem, add, sc = checker.span_near(en_c[i], en_a[i], orig_stems, p.en_stem_fix, fillers)
        elif kind == "head":
            rem, add, sc = checker.span(en_c[i], en_a[i])
            if not add and 0 < len(rem.split()) <= p.head_max_dropped_words:
                sc = 1.0  # the expected loss: a dropped compound modifier
        elif kind == "hypernym":
            rem, add, sc = checker.span(en_c[i], en_a[i])
            if not add and 0 < len(rem.split()) <= p.head_max_dropped_words:
                sc = 1.0  # "varroa mite" → "mite": a dropped modifier
        reason, gram = "", []
        dinfo: dict = {}
        lm = None
        if d.res.ngram is not None and kind != "delete":
            from vocab98.ngram import words as _words
            lm = d.res.ngram.compare(_words(currents[i]), _words(afters[i]))
        gates = None
        if not p.checks:
            pass
        elif p.log_all_gates:
            gates = _all_gates(d, checker, kind, key, new, s, per_sent[s], befores[i], afters[i],
                               en_c[i], en_a[i], c, cos, chrf_min, cos_min, rem, add, sc, lm)
            # the same order and switches as the chain below: the first
            # enabled gate that fails decides
            first = len(GATE_ORDER)
            for n, g in enumerate(GATE_ORDER):
                if gates.get(g) is False and _gate_enabled(p, g, kind):
                    reason, first = (gates["dict_reason"] if g == "dict_sense" else g), n
                    break
            if swap and p.dict_check and first >= GATE_ORDER.index("dict_sense"):
                dinfo.update(gates["dict_info"])   # what the chain would have logged
            if reason == "grammar":
                gram = gates["grammar_errors"]
            elif reason == "agreement":
                gram = gates["agreement_errors"]
            gates = {k: v for k, v in gates.items()
                     if k not in ("grammar_errors", "agreement_errors", "dict_reason", "dict_info")}
        elif p.acceptance_model and swap:
            from vocab98 import acceptance

            if c < chrf_min or cos < cos_min:
                reason = "meaning"
            elif not acceptance.accepts(p.acceptance_model, d.res, {
                    "kind": kind, "key": key, "new": new, "chrf": c, "cos": cos, "span_cos": sc,
                    "ngram_delta": lm, "dict_ok": not _dict_reason(d, key, new, en_c[i], rem, add, checker, {}),
                    "collocation_ok": not _collocation_fails(d, s, per_sent[s], key)}):
                reason = "model"
            elif (gram := new_grammar_errors(befores[i], afters[i])):
                reason = "grammar"
            elif kind in SOURCE_KINDS or p.agreement_check:
                from vocab98.agreement import new_agreement_errors
                agr = new_agreement_errors(d.res.nlp, befores[i], afters[i])
                if agr:
                    gram, reason = agr, "agreement"
        elif c < chrf_min or cos < cos_min:
            reason = "meaning"
        elif kind == "cognate" and p.cognate_context and not _cognate_confirmed(d, new, en_a[i]):
            reason = "cognate_unconfirmed"
        elif swap and p.dict_check and (r := _dict_reason(d, key, new, en_c[i], rem, add, checker, dinfo)):
            reason = r
        elif sc is not None and sc < (p.hypernym_span_min if kind == "hypernym" else p.span_cos_min):
            reason = "meaning_span"
        elif p.ngram_check and lm is not None and lm < p.ngram_min_delta:
            reason = "ngram"
        elif swap and p.collocation_check and _collocation_fails(d, s, per_sent[s], key):
            reason = "collocation"
        else:
            # LanguageTool is the slow check: only for edits that kept their meaning
            gram = new_grammar_errors(befores[i], afters[i])
            if gram:
                reason = "grammar"
            elif kind == "llm" or kind in SOURCE_KINDS or p.agreement_check or (kind == "delete" and p.delete_guards):
                from vocab98.agreement import new_agreement_errors
                agr = new_agreement_errors(d.res.nlp, befores[i], afters[i])
                if agr:
                    gram, reason = agr, "agreement"
        log.append(Attempt(kind, key, new, befores[i], afters[i], en_b[i], en_a[i],
                           round(c, 1), round(cos, 3), gram, not reason, reason,
                           rem, add, None if sc is None else round(sc, 3),
                           dinfo.get("sim"), dinfo.get("pair", ""),
                           None if lm is None else round(lm, 3), gates))
        if reason:
            ok_all = False
            continue
        edits.append(Edit(kind, key, new, s, per_sent[s], befores[i], afters[i],
                          en_b[i], en_a[i], round(c, 1), round(cos, 3)))
    return edits if ok_all else (edits or None)


# WP0: the gates in the order check() applies them
GATE_ORDER = ("meaning", "cognate_unconfirmed", "dict_sense", "meaning_span", "ngram",
              "collocation", "grammar", "agreement")


def _gate_enabled(p: Params, gate: str, kind: str) -> bool:
    """Would check() apply this gate (its switch is on), for this kind?"""
    return {"meaning": True, "cognate_unconfirmed": p.cognate_context, "dict_sense": p.dict_check,
            "meaning_span": True, "ngram": p.ngram_check, "collocation": p.collocation_check,
            "grammar": True,
            "agreement": kind == "llm" or kind in SOURCE_KINDS or p.agreement_check or (kind == "delete" and p.delete_guards)}[gate]


def _all_gates(d: Doc, checker, kind: str, key: str, new: str | None, s: int, changes: dict[int, str],
               before: str, after: str, en_current: str, en_after: str, c: float, cos: float,
               chrf_min: float, cos_min: float, rem: str, add: str, sc: float | None,
               lm: float | None) -> dict:
    """Every gate's verdict for one sentence, whatever its switch says
    (True = pass, False = fail, None = doesn't apply to this kind). Same
    tests and thresholds as check()'s chain; nothing here decides."""
    from vocab98.agreement import new_agreement_errors
    from vocab98.checks import new_grammar_errors

    p = d.params
    swap = kind in SWAP_KINDS
    g: dict = {"meaning": not (c < chrf_min or cos < cos_min)}
    g["cognate_unconfirmed"] = _cognate_confirmed(d, new, en_after) if kind == "cognate" else None
    info: dict = {}
    r = _dict_reason(d, key, new, en_current, rem, add, checker, info) if swap else ""
    g["dict_sense"], g["dict_reason"], g["dict_info"] = (not r) if swap else None, r, info
    span_min = p.hypernym_span_min if kind == "hypernym" else p.span_cos_min
    g["meaning_span"] = None if sc is None else not (sc < span_min)
    g["ngram"] = None if lm is None else not (lm < p.ngram_min_delta)
    g["collocation"] = (not _collocation_fails(d, s, changes, key)) if swap else None
    gram = new_grammar_errors(before, after)
    g["grammar"], g["grammar_errors"] = not gram, gram
    agr = new_agreement_errors(d.res.nlp, before, after) if not gram else []
    g["agreement"], g["agreement_errors"] = (not agr) if not gram else None, agr
    return g


def _dict_reason(d: Doc, key: str, new: str | None, en_current: str, rem: str, add: str,
                 checker=None, info: dict | None = None) -> str:
    """The synonym must be able to mean what the original means *here*.

    1. Sense in this sentence: the original's WikDict glosses that occur in
       the current English ("increase" in "…to increase the share…"). If
       none occurs, all its glosses stand in.
    2. Exact shortcut: the candidate shares a gloss word with that sense.
    3. Otherwise (dict_match="embedding") compare the glosses by meaning:
       the best cosine over all (sense gloss, candidate gloss) pairs, with
       the sentence model the meaning check already runs, cached per gloss.
       One shared sense is enough. Antonyms embed close ("allow"/"prohibit"
       0.68), but candidates come from OpenThesaurus synonym sets, which
       never pair opposites.

    Without dictionary entries for both words, identical English proves
    nothing: the translator repairs wrong words from context (Zusammenbruch
    → Einbruch and Zahl → Nummer both came back unchanged).
    """
    res, p = d.res, d.params
    info = {} if info is None else info
    go, gn = res.short_glosses(key), res.short_glosses(new or "")
    if go and gn:
        fx = p.en_stem_fix
        en = {en_stem(w, fx) for w in re.findall(r"[a-z]+", en_current.lower())}
        stems = lambda g: {en_stem(w, fx) for w in re.findall(r"[a-z]+", g) if len(w) > 2}
        sense = [g for g in go if stems(g) & en] or go
        if set().union(*map(stems, sense)) & set().union(*map(stems, gn)):
            return ""
        if p.dict_match == "embedding" and checker is not None:
            sim, a, b = checker.emb.best_match(sense, gn)
            info.update(sim=round(sim, 3), pair=f"{a} ~ {b}")
            if sim >= p.dict_sim_min:
                return ""
        if p.sense_vectors:
            from vocab98.sources.corpus import similarity

            sim = similarity(res, key, new or "")
            info.update(sim=round(sim, 3), pair="vectors")
            if sim >= p.sense_min_sim:
                return ""
        return "dict_sense"
    if not rem and not add:
        return "no_evidence"
    return ""


def _collocation_fails(d: Doc, s: int, changes: dict[int, str], key: str) -> bool:
    """Reject when the original's word pair is attested in the corpus and
    the new one never is (wachsenden Druck → wachsenden Stress)."""
    res, p = d.res, d.params
    if res.bigram_db is None:
        return False
    sent = [t for t in d.by_sent[s] if d.alive(t) or t.idx in changes]
    main = next((t for t in sent if t.idx in changes and t.key == key and t.particle_of is None), None)
    if main is None or not changes.get(main.idx):
        return False
    pos = sent.index(main)
    cur = lambda t: d.repl.get(t.idx, t.text)
    old, new = cur(main), changes[main.idx]
    left = sent[pos - 1] if pos > 0 else None
    right = sent[pos + 1] if pos + 1 < len(sent) else None
    pairs = []
    if left is not None and cur(left).isalpha():
        pairs.append(((cur(left), old), (cur(left), new.split()[0])))
    if right is not None and right.idx not in changes and cur(right).isalpha():
        pairs.append(((old, cur(right)), (new.split()[-1], cur(right))))
    if p.collocation_measure == "pmi":
        return any(res.bigram(a0, b0) >= p.collocation_min_orig
                   and _pmi(res, a0, b0) - _pmi(res, a1, b1) > p.collocation_pmi_drop
                   for (a0, b0), (a1, b1) in pairs)
    for (a0, b0), (a1, b1) in pairs:
        if res.bigram(a0, b0) >= p.collocation_min_orig and res.bigram(a1, b1) == 0:
            return True
    return False


def _pmi(res: Resources, a: str, b: str) -> float:
    """Pointwise mutual information of a word pair, add-half smoothed."""
    lm = res.ngram
    ca, cb = (lm.count((lm.ids([w.lower()])[0],)) for w in (a, b))
    return math.log((max(res.bigram(a, b), 0) + 0.5) * lm.total / ((ca + 0.5) * (cb + 0.5)))


def _rank_by_ngram(d: Doc, occs: list[Tok], cands: list) -> list:
    """Best-reading candidate first (mean LM change over the occurrences it fits)."""
    from vocab98.ngram import words

    def delta(c) -> float:
        out = []
        for t in occs:
            ch, _ = inflect(d, t, c[0])
            if ch is None:
                continue
            x = d.res.ngram.compare(words(d.render_sent(t.sent)), words(d.render_sent(t.sent, extra=ch)))
            out.append(x or 0.0)
        return sum(out) / len(out) if out else float("-inf")

    return sorted(cands, key=lambda c: (-delta(c), -c[1], c[0]))


def _cognate_confirmed(d: Doc, new: str | None, english: str) -> bool:
    """The edited sentence's translation uses the English word the cognate
    resembles (§25's in-context rule, applied to a swap)."""
    from vocab98 import cognates

    return bool(new) and cognates.used_in(english, _cognate_glosses(d, new.split()[0]))


def apply(d: Doc, edits: list[Edit], known: bool) -> None:
    for e in edits:
        for i, txt in e.changes.items():
            d.repl[i] = txt
            if txt:
                d.known_now[i] = known
        d.edits.append(e)


# -- the loop ---------------------------------------------------------------

@dataclass
class Result:
    metrics: dict
    edits: list[dict]
    attempts: list[dict]
    outcomes: dict[str, str]
    paragraphs_before: list[str]
    paragraphs_after: list[str]
    protected: list[str]
    glossed: list[str]


def glosses_to_target(d: Doc, start: set[str] = frozenset(), exclude: set[str] = frozenset()) -> list[str]:
    """Glosses (most frequent word first) until coverage reaches the target.
    `exclude`: words deliberately left unknown (the learning budget); they
    are glossed for learning, not counted toward the target."""
    glossed = set(start)
    order = collections.Counter(t.key for t in d.counted()
                                if not d.known(t) and t.key not in glossed and t.key not in exclude)
    out = list(start)
    for key, _ in sorted(order.items(), key=lambda kv: (-kv[1], kv[0])):
        if d.coverage(glossed=glossed) >= d.params.target:
            break
        glossed.add(key)
        out.append(key)
    return out


def learning_value(d: Doc, key: str, count: int) -> float:
    """How much an unknown word is worth leaving in for the reader to learn.

    Common in German (pays off in every later text) + repeated here (the
    text itself teaches it) + already being learned in LingQ − rare one-off.
    Interim weights; the comprehension formula's frontier term (θ) is the
    natural replacement for the frequency part.
    """
    p, res = d.params, d.res
    z, g = res.zipf_lemma(key), res.zipf_general(key)
    zf = (z + g) / 2 if g else z
    v = p.value_w_freq * zf + p.value_w_repeat * min(count, p.value_repeat_cap)
    if d.reader.in_progress(key, key):
        v += p.value_in_progress
    if zf < p.term_max_zipf:
        v -= p.value_rare_penalty
    return v


def uncovered_counts(d: Doc) -> collections.Counter:
    """Unknown tokens per lemma that nothing covers yet (a repeated noun
    counts once under gloss-once: its later occurrences are covered)."""
    out, seen = collections.Counter(), set()
    for t in d.counted():
        if d.known(t):
            continue
        if d.params.gloss_once_nouns and t.pos == "NOUN":
            if t.key in seen:
                continue
            seen.add(t.key)
        out[t.key] += 1
    return out


def pick_next(order: list[str], gain: dict[str, int], need: float) -> int:
    """Index in `order` (lowest value first) of the next word to edit.

    Normally the first. Near the target, if the first word's gain would
    overshoot it, take the word with the smallest gain that still reaches
    it (ties: lower value, i.e. earlier in `order`)."""
    if not order or gain.get(order[0], 0) <= need:
        return 0
    reach = [(gain[k], i) for i, k in enumerate(order) if gain.get(k, 0) >= need]
    return min(reach)[1] if reach else 0


def choose_protected(d: Doc) -> list[str]:
    p = d.params
    if not p.protect:
        return []
    if p.protect_mode == "value":
        n = len(d.counted())
        budget = int((1 - p.target) * n)
        unc = uncovered_counts(d)
        totals = collections.Counter(t.key for t in d.counted() if not d.known(t))
        cands = sorted((k for k in unc if learning_value(d, k, totals[k]) >= p.protect_min_value),
                       key=lambda k: (-learning_value(d, k, totals[k]), k))
        chosen, used = [], 0
        for k in cands:
            if used + unc[k] <= budget:
                chosen.append(k)
                used += unc[k]
        return chosen
    n = len(d.counted())
    budget = int((1 - p.target) * n)
    counts = collections.Counter(t.key for t in d.counted() if not d.known(t))
    cands = [k for k, c in counts.items()
             if c >= p.protect_min_repeats and d.res.zipf_lemma(k) >= p.protect_min_zipf]
    cands.sort(key=lambda k: (-counts[k], -d.res.zipf_lemma(k), k))
    chosen, used = [], 0
    for k in cands:
        if used + counts[k] <= budget:
            chosen.append(k)
            used += counts[k]
    return chosen


def syntax_metrics(d: Doc) -> dict:
    lengths = [sum(1 for t in ts if t.counted) for ts in d.by_sent.values()]
    return {"sentences": len(lengths),
            "mean_sentence_len": round(sum(lengths) / max(len(lengths), 1), 1),
            "long_sentences_gt25": sum(1 for n in lengths if n > 25)}


def _replace_loop(d: Doc, checker, protected: list[str], log: list[Attempt],
                  outcomes: dict[str, str]) -> None:
    params = d.params
    counts = collections.Counter(
        t.key for t in d.counted() if not d.known(t) and t.key not in protected)
    if params.edit_order == "value":
        order = sorted(counts, key=lambda k: (learning_value(d, k, counts[k]), -counts[k], k))
    else:
        order = sorted(counts, key=lambda k: (-counts[k], k))
    while order:
        if d.coverage() >= params.target:
            break
        if params.edit_order == "value":
            n = len(d.counted())
            need = params.target * n - d.coverage() * n   # tokens still to cover
            key = order.pop(pick_next(order, uncovered_counts(d), need))
        else:
            key = order.pop(0)
        if d.changed_share() >= params.max_changed_share:
            outcomes[key] = "budget"
            continue
        live = [t for t in d.counted() if t.key == key and t.particle_of is None
                and not d.known(t) and t.idx not in d.repl]
        occs = [t for t in live if not t.quoted]
        if not occs:
            if live:
                outcomes[key] = "quoted"
            continue
        outcome, done = _substitute(d, checker, key, occs, log) if params.substitute else ("off", set())
        if params.delete:
            deleted = 0
            for t in occs:
                if t.idx in done or not t.delete_span:
                    continue
                ch = {i: "" for i in t.delete_span}
                edits = check(d, checker, "delete", key, None, {t.sent: ch}, log)
                if edits:
                    apply(d, edits, known=True)
                    done.add(t.idx)
                    deleted += 1
            if deleted:
                complete = all(t.idx in done for t in occs)
                if outcome in ("synonym", "partial"):
                    outcome = "synonym+deleted" if complete else "partial"
                else:
                    outcome = "deleted" if complete else "partial"
        outcomes[key] = outcome
    _recheck_sentences(d, checker, log)


def _value_metrics(d: Doc, protected: list[str], n_total: collections.Counter) -> dict:
    """Is the 2% left unknown made of words worth learning? Token-weighted
    mean learning value of what's still uncovered vs of what was edited."""
    unc = uncovered_counts(d)
    edited = collections.Counter(e.key for e in d.edits)
    def mean(c: collections.Counter) -> float | None:
        tot = sum(c.values())
        return round(sum(learning_value(d, k, n_total[k]) * n for k, n in c.items()) / tot, 3) if tot else None
    kept = sorted(unc, key=lambda k: -learning_value(d, k, n_total[k]))
    return {
        "value_left_unknown": mean(unc),
        "value_edited": mean(edited),
        "protected_words": protected,
        "left_unknown_top": [{"word": k, "value": round(learning_value(d, k, n_total[k]), 2),
                              "tokens": unc[k]} for k in kept[:10]],
    }


def _mean_zipf_gain(d: Doc) -> float | None:
    gains = [d.res.zipf_lemma(e.new) - d.res.zipf_lemma(e.key) for e in d.edits if e.kind == "frequency"]
    return round(sum(gains) / len(gains), 2) if gains else None


def preteach(d: Doc, ks: tuple[int, ...] = (5, 10, 20)) -> dict:
    """D: which words to learn before reading, and what that buys.

    Learning a word covers all its still-uncovered occurrences (the gloss-
    once rule already covers a repeated noun after its first time), so the
    best k words are simply the k with the most uncovered tokens.
    """
    toks = d.counted()
    uncovered, seen = collections.Counter(), set()
    for t in toks:
        if d.known(t):
            continue
        if d.params.gloss_once_nouns and t.pos == "NOUN":
            if t.key in seen:
                continue
            seen.add(t.key)
        uncovered[t.key] += 1
    order = sorted(uncovered, key=lambda k: (-uncovered[k], -d.res.zipf_lemma(k), k))
    return {
        "coverage_if_learned": {str(k): round(d.coverage(glossed=set(order[:k])), 4) for k in ks},
        "top": [{"word": k, "uncovered": uncovered[k], "zipf": round(d.res.zipf_lemma(k), 2),
                 "en": d.res.glosses(k)[:2]} for k in order[:10]],
        "uncovered_counts": dict(uncovered),
        "tokens": len(toks),
    }


def noun_diagnostics(d: Doc) -> dict:
    """What the unknown words left are, and what the percentage would be if
    each cheap noun rule were on (spec §9 follow-up, 2026-12-13)."""
    res, reader = d.res, d.reader
    toks = d.counted()
    n = max(len(toks), 1)
    unk = [t for t in toks if not d.known(t)]
    known = n - len(unk)

    def transparent(t: Tok) -> bool:
        if t.pos != "NOUN":
            return False
        head = res.compound_head(t.key, lambda h: reader.knows(h, h))
        if not head:
            return False
        mod = t.key[: len(t.key) - len(head)].lower()
        variants = [mod] + [mod[: -len(x)] for x in ("es", "en", "er", "s", "n", "e") if mod.endswith(x)]
        return any(len(v) >= 3 and reader.knows(v, v) for v in variants)

    seen: set[str] = set()
    repeats = 0
    for t in unk:
        if t.pos == "NOUN":
            if t.key in seen:
                repeats += 1
            seen.add(t.key)
    terms_all = [t for t in toks if t.is_term]
    fam = sum(1 for t in unk if t.family_base)
    cog = sum(1 for t in unk if t.cognate)
    trans = sum(1 for t in unk if transparent(t))
    return {
        "unknown_tokens": len(unk),
        "unknown_nouns": sum(1 for t in unk if t.pos == "NOUN"),
        "unknown_terms": sum(1 for t in unk if t.is_term),
        "unknown_cognates": cog,
        "unknown_transparent_compounds": trans,
        "unknown_noun_repeats": repeats,
        "unknown_word_family": fam,
        "word_family_examples": sorted({f"{t.key}←{t.family_base}" for t in unk if t.family_base})[:12],
        "coverage_if_word_families_known": round((known + fam) / n, 4),
        "coverage_if_cognates_known": round((known + cog) / n, 4),
        "cognate_examples": sorted({f"{t.key}~{t.cognate_gloss}" for t in unk if t.cognate})[:20],
        "cognates_unconfirmed": sorted({f"{t.key}~{t.cognate_gloss}" for t in unk if t.cognate_unconfirmed})[:20],
        "coverage_if_terms_excluded": round(
            (known - sum(1 for t in terms_all if d.known(t))) / max(n - len(terms_all), 1), 4),
        "coverage_if_transparent_compounds_known": round((known + trans) / n, 4),
        "coverage_if_nouns_glossed_once": round((known + repeats) / n, 4),
    }


def run(res: Resources, checker, paragraphs: list[str], reader: Reader,
        params: Params, proposer=None, chooser=None) -> Result:
    from vocab98.compress import compress, content_retained  # noqa: F401

    toks = analyse(res, paragraphs, params)
    d = Doc(res, toks, reader, params)
    d.proposer = proposer
    d.chooser = chooser
    n_counted = len(d.counted())
    cov0 = d.coverage()
    full0 = d.coverage_full()
    gloss_only = glosses_to_target(d)
    log: list[Attempt] = []
    outcomes: dict[str, str] = {}
    comp: dict = {}
    stages: dict[str, float] = {}

    if params.compress:
        comp = compress(d)
        comp.update(content_retained(d))
        stages["coverage_after_compress"] = round(d.coverage(), 4)
    protected = choose_protected(d)
    if params.substitute or params.delete:
        _replace_loop(d, checker, protected, log, outcomes)
    if params.clause_trim:
        from vocab98 import clauses

        clauses.cut(d, [res.nlp(p) for p in paragraphs])
    trim: dict = {}
    if params.trim_to_target:
        from vocab98.compress import trim_to_target
        trim = trim_to_target(d)
        trim["trimmed_text"] = [d.render_sent(s, original=True) for s in trim.get("trimmed", [])]

    kept = {k for k in protected if any(t.key == k for t in d.counted())}
    target_glosses = glosses_to_target(d, exclude=kept)
    glossed = target_glosses + sorted(kept)   # every word glossed: to reach the target + to learn
    paras_before = [d.render_para(i, original=True) for i in range(len(paragraphs))]
    paras_after = [d.render_para(i) for i in range(len(paragraphs))]
    para_scores = []
    for i, (b, a) in enumerate(zip(paras_before, paras_after)):
        if b != a and a:
            c, cos = checker.meaning([b], [a])[0]
            para_scores.append({"para": i, "chrf": round(c, 1), "cos": round(cos, 3),
                                "flag": cos < params.para_cos_flag})
    unknown_per_sent = collections.Counter(
        t.sent for t in d.counted() if not d.known(t))
    kinds = collections.Counter(e.kind for e in d.edits)
    metrics = {
        "mode": "compress+replace" if params.compress else "replace",
        "auto_glossed_nouns": len(d.auto_glossed_nouns()),
        "frequency_swap_zipf_gain": _mean_zipf_gain(d),
        **_value_metrics(d, protected, n_total=collections.Counter(
            t.key for t in toks if t.counted and not d.base_known[t.idx])),
        "reader": reader.name,
        "tokens_counted": n_counted,
        "tokens_after": len(d.counted()),
        "coverage_before": round(cov0, 4),
        "coverage_full_before": round(full0, 4),
        **stages,
        "coverage_after": round(d.coverage(), 4),
        "coverage_full_after": round(d.coverage_full(), 4),
        "coverage_after_with_glosses": round(d.coverage(glossed=set(glossed)), 4),
        "below_floor": cov0 < params.floor,
        "reached_target_text_only": d.coverage() >= params.target,
        "glosses_needed_gloss_only": len(gloss_only),
        "glosses_needed_after": len(target_glosses),   # to reach the target, budget words aside
        "learning_glosses": len(kept),                 # the kept (budget) words, glossed to learn
        "protected_tokens": sum(uncovered_counts(d)[k] for k in kept),
        "protected_lemmas": len(protected),
        "edits": dict(kinds),
        "changed_share": round(d.changed_share(), 4),
        "compression": comp,
        "trim": {k: v for k, v in trim.items() if k != "trimmed"},
        "sentences_over_1_unknown": sum(1 for n in unknown_per_sent.values() if n > 1),
        "attempts": len(log),
        "attempt_reasons": dict(collections.Counter(a.reason or "accepted" for a in log)),
        "lemma_outcomes": dict(collections.Counter(outcomes.values())),
        "nouns": noun_diagnostics(d),
        "preteach": preteach(d),
        "paragraph_meaning": para_scores,
        **syntax_metrics(d),
    }
    return Result(metrics, [asdict(e) for e in d.edits], [_attempt_dict(a) for a in log], outcomes,
                  paras_before, paras_after, protected, glossed)


def _attempt_dict(a: Attempt) -> dict:
    out = asdict(a)
    if out["gates"] is None:   # log_all_gates off: the attempt log is exactly as before WP0
        del out["gates"]
    return out


def _substitute(d: Doc, checker, key: str, occs: list[Tok], log: list[Attempt]) -> tuple[str, set[int]]:
    cands, why = candidates(d, occs[0])
    if not cands:
        return why, set()
    chooser = getattr(d, "chooser", None)
    if d.params.llm_choose and chooser is not None:
        swaps = [c for c in cands if c[3] in SWAP_KINDS]
        if swaps:
            pick = chooser.choose(d.render_sent(occs[0].sent), occs[0].text, [c[0] for c in swaps])
            cands = [c for c in cands if c not in swaps or c[0] == pick]
            if not cands:
                return "llm_none", set()
    if d.params.candidate_order == "ngram" and d.res.ngram is not None:
        cands = _rank_by_ngram(d, occs, cands)
    best: tuple[str, bool, list[Edit]] | None = None
    reasons = collections.Counter()
    for w, _, known, kind in cands:
        per_sent: dict[int, dict[int, str]] = collections.defaultdict(dict)
        failed = False
        for t in occs:
            ch, reason = inflect(d, t, w)
            if ch is None:
                reasons[reason] += 1
                failed = True
                continue
            per_sent[t.sent].update(ch)
        if not per_sent:
            continue
        n_before = len(log)
        edits = check(d, checker, kind, key, w, dict(per_sent), log)
        for a in log[n_before:]:
            if a.reason:
                reasons[a.reason] += 1
        if edits and not failed and len(edits) == len(per_sent):
            apply(d, edits, known=known)
            return ("synonym" if kind == "head" else kind), {i for e in edits for i in e.changes}
        if edits and d.params.candidate_policy == "best-first":
            # the best synonym where it works; the rest go to deletion or a
            # gloss, not to a weaker synonym that passes everywhere (komplett
            # failed once, so "consistent" settled for gesamt throughout)
            apply(d, edits, known=known)
            return "partial", {i for e in edits for i in e.changes}
        if edits and (best is None or len(edits) > len(best[2])):
            best = (w, known, edits)
    if best and d.params.allow_partial:
        apply(d, best[2], known=best[1])
        return "partial", {i for e in best[2] for i in e.changes}
    return (reasons.most_common(1)[0][0] if reasons else "rejected"), set()


def _recheck_sentences(d: Doc, checker, log: list[Attempt]) -> None:
    """R3: a sentence with edits from 2+ lemmas must still pass as a whole."""
    from vocab98.checks import new_grammar_errors

    if not d.params.checks:
        return
    by_sent = collections.defaultdict(list)
    for e in d.edits:
        by_sent[e.sent].append(e)
    for s, es in by_sent.items():
        if len({e.key for e in es}) < 2:
            continue
        while es:
            before = d.render_sent(s, original=True)
            after = d.render_sent(s)
            c, cos = checker.meaning([before], [after])[0]
            if not new_grammar_errors(before, after) and c >= d.params.chrf_min_delete and cos >= d.params.cos_min_delete:
                break
            last = es.pop()
            for i in last.changes:
                d.repl.pop(i, None)
                d.known_now.pop(i, None)
            d.edits.remove(last)
            log.append(Attempt("revert", last.key, last.new, before, after, "", "",
                               round(c, 1), round(cos, 3), [], False, "sentence_recheck"))
