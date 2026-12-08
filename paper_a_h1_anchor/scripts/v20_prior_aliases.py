"""Resolve registered lineages through explicit identifiers and unambiguous aliases."""
from collections import defaultdict
import gzip
from pathlib import Path
import re

import pandas as pd

from v20_common import BASE

SOURCE = BASE / "vc_build_v1/function/sources"
DEPMAP = Path("/mnt/S1/sdata/pubdata/DepMap/25Q3/Model.csv")
ROSTER = SOURCE / "cross_holdout_roster.tsv"
LIMORE = BASE / "vc_build_v1/function/limore-v1/cell_registry.tsv"
CELLOSAURUS = SOURCE / "Cellosaurus-57.0.txt.gz"
ID_SOURCES = (DEPMAP, ROSTER, LIMORE, CELLOSAURUS)
ACCESSION = re.compile(r"CVCL_[A-Z0-9]{4}", re.I)
MODEL = re.compile(r"ACH-\d{6}", re.I)


def names(value):
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def cellosaurus_entries():
    with gzip.open(CELLOSAURUS, "rt") as stream:
        entry = defaultdict(list)
        for line in stream:
            tag = line[:2]
            if tag == "//":
                if entry["AC"]:
                    yield entry
                entry = defaultdict(list)
            elif tag in {"ID", "AC", "AS", "SY", "OI", "HI", "CA"}:
                entry[tag].append(line[5:].strip())


class AliasIndex:
    def __init__(self):
        self.parent = {}
        self.by_name = defaultdict(set)
        self.ids = defaultdict(set)
        self.sources = defaultdict(set)
        for entry in cellosaurus_entries():
            accession = entry["AC"][0].upper()
            self.root(accession)
            for tag in ("AS", "OI"):
                for value in entry[tag]:
                    for related in ACCESSION.findall(value):
                        self.join(accession, related.upper())
            parents = {a.upper() for text in entry["HI"] for a in ACCESSION.findall(text)}
            if len(parents) == 1 and not any("hybrid" in kind.lower() for kind in entry["CA"]):
                self.join(accession, parents.pop())
            for name in (*entry["ID"], *(name for sy in entry["SY"] for name in sy.split(";"))):
                self.by_name[names(name)].add(accession)
        for row in pd.read_csv(DEPMAP, dtype=str).fillna("").itertuples(index=False):
            evidence = {row.ModelID} | set(ACCESSION.findall(row.RRID.upper()))
            if row.PatientID:
                evidence.add(f"DepMap-patient:{row.PatientID}")
            for n in (row.CellLineName, row.StrippedCellLineName, row.CCLEName):
                hits = self.name_match(n)
                if hits and (not row.RRID or self.root(next(iter(hits))) in {self.root(a) for a in evidence}):
                    evidence.update(hits)
            for alias in MODEL.findall(row.ModelIDAlias):
                evidence.add(alias.upper())
            self.register([row.ModelID, row.PatientID, *MODEL.findall(row.ModelIDAlias)], evidence, "DepMap")
        roster = pd.read_csv(ROSTER, sep="\t", dtype=str).fillna("")
        for row in roster.itertuples(index=False):
            keys = (row.cell_id, row.cell_group)
            evidence = set(ACCESSION.findall(f"{row.cellosaurus_id} {row.accessions_audited}".upper()))
            evidence.update(MODEL.findall(row.related_depmap_models.upper()))
            self.register(keys, evidence, "cross_holdout_roster")
        limore = pd.read_csv(LIMORE, sep="\t", dtype=str).fillna("")
        for row in limore.itertuples(index=False):
            keys = (row.model_id, row.family_id)
            evidence = set(ACCESSION.findall(f"{row.cellosaurus_id} {row.root_ancestor} {row.same_individual}".upper()))
            evidence.update(MODEL.findall(row.depmap_model_id.upper()))
            if row.depmap_patient_id:
                evidence.add(f"DepMap-patient:{row.depmap_patient_id}")
            self.register(keys, evidence, "LIMORE_registry")

    def root(self, item):
        parent = self.parent.setdefault(item, item)
        if parent != item:
            self.parent[item] = self.root(parent)
        return self.parent[item]

    def join(self, a, b):
        a, b = sorted((self.root(a), self.root(b)))
        self.parent[b] = a

    def name_match(self, value):
        hits = self.by_name.get(names(value), set())
        return hits if len({self.root(a) for a in hits}) == 1 else set()

    def register(self, keys, evidence, source):
        if not evidence:
            return
        ordered = sorted(evidence)
        for item in ordered:
            self.join(ordered[0], item)
        for key in keys:
            if key:
                self.ids[key].add(ordered[0])
                self.sources[key].add(source)

    def resolve(self, identity):
        keys = set(self.ids.get(identity, ()))
        sources = set(self.sources.get(identity, ()))
        for match in ACCESSION.findall(identity.upper()):
            if match in self.parent:
                keys.add(match)
                sources.add("Cellosaurus_accession")
        for match in MODEL.findall(identity.upper()):
            if match in self.parent:
                keys.add(match)
                sources.add("DepMap")
        if not keys and not identity.startswith(("FAM_", "PDO", "LICOB", "HCCO")):
            resolved = self.name_match(identity)
            if resolved:
                keys.update(resolved)
                sources.add("Cellosaurus_ID_SY")
        return {self.root(k) for k in keys}, sources

    def compare(self, prior, evaluated):
        p = {i: self.resolve(i) for i in prior}
        e = {i: self.resolve(i) for i in evaluated}
        exact = sorted(set(p) & set(e))
        target = defaultdict(set)
        for identity, (roots, _) in e.items():
            for root in roots:
                target[root].add(identity)
        aliases = sorted({(identity, held) for identity, (roots, _) in p.items() for root in roots
                          for held in target[root] if held != identity})
        return dict(exact_count=len(exact), alias_count=len(aliases), exact_ids="|".join(exact),
                    alias_pairs="|".join(f"{a}={b}" for a, b in aliases),
                    prior_unresolved=sum(not roots for roots, _ in p.values()),
                    eval_unresolved=sum(not roots for roots, _ in e.values()),
                    prior_resolution_sources="|".join(sorted({s for _, ss in p.values() for s in ss})),
                    eval_resolution_sources="|".join(sorted({s for _, ss in e.values() for s in ss})))
