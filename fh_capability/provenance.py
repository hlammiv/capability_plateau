"""Provenance tags for model inputs (pattern from FNAL_Resource_Estimation estimates/common.py).

Every number that enters a Fermi-Hubbard capability estimate and is not computed here should be a
Tagged value, so the paper text can say where it came from.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Any


class Provenance(str, Enum):
    PAPER = "paper"        # fixed by the capability-plateau draft (file:section)
    CITED = "cited"        # a published source gives the value
    ASSUMED = "assumed"    # a working assumption of this pipeline, with a reason
    FREE = "free"          # deliberately left as a free parameter for now


@dataclass(frozen=True)
class Tagged:
    value: Any
    prov: Provenance
    src: str = ""
    note: str = ""

    def __float__(self):
        return float(self.value)


def Paper(value, src, note=""):
    return Tagged(value, Provenance.PAPER, src, note)


def Cited(value, src, note=""):
    return Tagged(value, Provenance.CITED, src, note)


def Assumed(value, note="", src=""):
    return Tagged(value, Provenance.ASSUMED, src, note)


def Free(value, note=""):
    return Tagged(value, Provenance.FREE, "", note)
