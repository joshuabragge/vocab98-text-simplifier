"""Experimental candidate sources (statistics plan WP2, WP4, WP5).

A source is `fn(d: pipeline.Doc, t: pipeline.Tok) -> list[str]`: German lemmas,
best first, that might replace `t` in its sentence. `pipeline.candidates()`
filters them (part of speech, capitalisation, reader knows it) and every one
goes through the normal gates. Same input, same output.
"""

from __future__ import annotations

import importlib

WHERE = {"odenet": "dictionary", "invdict": "dictionary", "morph": "dictionary", "compound": "dictionary",
         "pivot": "pivot", "distrib": "corpus", "ngramfill": "corpus"}


def get(name: str):
    return getattr(importlib.import_module(f"vocab98.sources.{WHERE[name]}"), name)
