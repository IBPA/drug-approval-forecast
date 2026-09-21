"""Featurization: canonical rows -> a numeric matrix.

Two kinds of feature live here.

**Built from the canonical columns**, identically on every row:
  - `molecule` : ECFP4(2048)+MACCS(167), read from the precomputed `molecule_fp` column or
                 computed from a `smiles` list (rdkit) — identical either way.
  - `disease`  : multi-hot over each ICD-10 code AND its ICD-10-CM hierarchy ancestors
                 (category / block / chapter). No top-K cap, so distinct diseases stay distinct
                 while sharing signal up the hierarchy; the sparse block is reduced by
                 TruncatedSVD downstream.

**Composite groups over the rich passthrough columns** (`admet`, `target`, `pathway`), each an
ordered list of the generic sub-encoders in `encoders.py`.

`build_encoders(features, df)` maps a feature-set tuple to the encoder list, and
`FeaturePipeline` applies the encoders plus the per-group PCA bottleneck.
"""

from __future__ import annotations

import logging
from typing import ClassVar, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from encoders import AdmetPercentiles, MultiHot, Scalar, WeightedMap
from icd_hierarchy import icd_ancestor_tokens

logger = logging.getLogger(__name__)

ECFP_BITS = 2048
MACCS_BITS = 167

FEATURE_GROUPS: dict[str, type["FeatureGroup"]] = {}


@runtime_checkable
class FeatureGroup(Protocol):
    name: ClassVar[str]

    def is_available(self, df: pd.DataFrame) -> bool: ...
    def fit(self, df: pd.DataFrame, y=None) -> None: ...
    def transform(self, df: pd.DataFrame) -> np.ndarray: ...
    def feature_names(self) -> list[str]: ...


def register(cls: type[FeatureGroup]) -> type[FeatureGroup]:
    if not getattr(cls, "name", None):
        raise ValueError(f"{cls.__name__} missing class-level `name`")
    if cls.name in FEATURE_GROUPS:
        raise ValueError(f"feature group {cls.name!r} already registered")
    FEATURE_GROUPS[cls.name] = cls
    return cls


def build_group(name: str, **kwargs) -> FeatureGroup:
    if name not in FEATURE_GROUPS:
        raise KeyError(f"unknown feature group {name!r}; known: {sorted(FEATURE_GROUPS)}")
    return FEATURE_GROUPS[name](**kwargs)


# --------------------------------------------------------------------------- #
# Canonical-column features
# --------------------------------------------------------------------------- #
FP_BITS = ECFP_BITS + MACCS_BITS   # 2,215: ECFP4 bits first, then MACCS


def fingerprint_from_smiles(smiles_list) -> np.ndarray:
    """ECFP4(2048)+MACCS(167) bit vector for one row's SMILES list (bit-union across entries).
    Unparseable or empty input gives all zeros."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, MACCSkeys

    RDLogger.DisableLog("rdApp.*")
    ecfp = np.zeros(ECFP_BITS, dtype=np.float32)
    maccs = np.zeros(MACCS_BITS, dtype=np.float32)
    for smi in (smiles_list if smiles_list is not None else []):
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            continue
        ecfp = np.maximum(ecfp, np.array(
            AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=ECFP_BITS), dtype=np.float32))
        maccs = np.maximum(maccs, np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.float32))
    return np.concatenate([ecfp, maccs])


def pack_fingerprint(bits: np.ndarray) -> bytes:
    """(2215,) 0/1 vector -> 277 packed bytes, the on-disk `molecule_fp` representation."""
    return np.packbits(np.asarray(bits).astype(np.uint8)).tobytes()


def unpack_fingerprint(buf: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(buf, dtype=np.uint8))[:FP_BITS].astype(np.float32)


class MoleculeFP:
    """ECFP4(2048)+MACCS(167) over a row's molecule. Deterministic — `fit` is a no-op.

    Reads the packed `molecule_fp` column when the frame carries one (the released dataset ships
    fingerprints, not structures); otherwise computes the same bits from a `smiles` list, which is
    how `predict.py` scores a user-supplied molecule. Both paths produce identical vectors.
    """

    name = "molecule"

    def is_available(self, df: pd.DataFrame) -> bool:
        return "molecule_fp" in df.columns or "smiles" in df.columns

    def fit(self, df: pd.DataFrame, y=None) -> None:  # noqa: D401 - deterministic
        return None

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(df), FP_BITS), dtype=np.float32)
        if "molecule_fp" in df.columns:
            for i, buf in enumerate(df["molecule_fp"].values):
                if buf is not None:
                    out[i] = unpack_fingerprint(buf)
            return out
        for i, smiles in enumerate(df["smiles"].values):
            out[i] = fingerprint_from_smiles(smiles)
        return out

    def feature_names(self) -> list[str]:
        return [f"ecfp4_{i}" for i in range(ECFP_BITS)] + [f"maccs_{i}" for i in range(MACCS_BITS)]


def disease_encoder() -> MultiHot:
    """ICD-10 multi-hot over every train token plus its hierarchy ancestors (no top-K cap)."""
    return MultiHot("icd_codes", prefix="icd", top_k=None, token_fn=icd_ancestor_tokens)


# --------------------------------------------------------------------------- #
# Composite groups over the rich columns
# --------------------------------------------------------------------------- #
class CompositeGroup:
    """A feature group assembled from an ordered list of sub-encoders."""

    name: str = ""

    def __init__(self, name: str, encoders: list) -> None:
        self.name = name
        self._encoders = encoders

    def is_available(self, df: pd.DataFrame) -> bool:
        return any(e.is_available(df) for e in self._encoders)

    def fit(self, df: pd.DataFrame, y=None) -> None:
        for e in self._encoders:
            e.fit(df)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        blocks = [e.transform(df) for e in self._encoders]
        blocks = [b for b in blocks if b.shape[1] > 0]
        if not blocks:
            return np.empty((len(df), 0), dtype=np.float32)
        return np.hstack(blocks)

    def feature_names(self) -> list[str]:
        names: list[str] = []
        for e in self._encoders:
            names.extend(e.feature_names())
        return names


@register
class AdmetGroup(CompositeGroup):
    name = "admet"

    def __init__(self) -> None:
        super().__init__(self.name, [AdmetPercentiles()])


@register
class TargetGroup(CompositeGroup):
    name = "target"

    def __init__(self) -> None:
        super().__init__(self.name, [
            Scalar(["target_count", "has_target_data"]),
            MultiHot("opentargets_moa", prefix="moa", top_k=200),
            MultiHot("opentargets_action_type", prefix="action", top_k=50),
            Scalar([
                "max_genetic_score_for_indication",
                "mean_genetic_score_for_indication",
                "num_targets_with_genetic_support",
                "has_genetic_support",
                "has_indication_target_match",
            ]),
            Scalar([
                "min_loeuf_across_targets",
                "mean_loeuf_across_targets",
                "has_loeuf_data",
            ]),
            MultiHot("opentargets_tractability_modalities", prefix="tract_mod", top_k=10),
            MultiHot("opentargets_tractability_labels", prefix="tract_lbl", top_k=25),
        ])


@register
class PathwayGroup(CompositeGroup):
    name = "pathway"

    def __init__(self) -> None:
        super().__init__(self.name, [
            Scalar([
                "reactome_has_data",
                "reactome_n_pathways",
                "reactome_n_top_level_pathways",
                "reactome_n_leaf_pathways",
                "reactome_mean_depth",
                "reactome_max_depth",
            ]),
            MultiHot("reactome_top_level_pathway_ids", prefix="pathway_top", top_k=500),
            MultiHot("reactome_ancestor_pathway_ids", prefix="pathway_anc", top_k=500),
            WeightedMap("weighted_ancestor_pathway_scores", prefix="pathway_wanc", top_k=500),
            MultiHot("best_supported_target_pathway_ids", prefix="pathway_bst", top_k=500),
            Scalar(["num_pathways_from_supported_targets"]),
        ])


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def build_encoders(features, df: pd.DataFrame) -> list:
    """Map a feature-set tuple to its ordered encoder list."""
    encs = []
    for name in features:
        n = name.lower()
        if n == "molecule":
            encs.append(MoleculeFP())
        elif n == "disease":
            encs.append(disease_encoder())
        elif n in FEATURE_GROUPS:
            group = build_group(n)
            if not group.is_available(df):
                raise ValueError(
                    f"feature group {n!r} needs columns absent from this dataset")
            encs.append(group)
        else:
            raise ValueError(f"unknown feature {name!r}")
    return encs


def _takes_y(encoder) -> bool:
    """CompositeGroup.fit and MoleculeFP.fit accept (df, y); leaf encoders accept (df)."""
    return isinstance(encoder, (CompositeGroup, MoleculeFP))


class FeaturePipeline:
    """Fitted encoders + per-group PCA bottleneck. Picklable; this is what ships in the artifact."""

    def __init__(self, encoders, reducers=None):
        self.encoders = encoders
        self.reducers = reducers  # aligned to encoders, or None for full-dimensional features

    @classmethod
    def fit(cls, train_df: pd.DataFrame, features, *, seed: int, n_components: int | None):
        """Fit every encoder, then a PCA-<n_components> bottleneck per group, on `train_df` only."""
        encoders = build_encoders(features, train_df)
        y = train_df["label"].to_numpy(dtype=int)
        for e in encoders:
            e.fit(train_df, y) if _takes_y(e) else e.fit(train_df)

        reducers = None
        if n_components:
            from sklearn.decomposition import PCA, TruncatedSVD

            reducers = []
            for e in encoders:
                mat = e.transform(train_df)
                k = min(n_components, mat.shape[1] - 1)
                # disease is a high-dim sparse multi-hot -> TruncatedSVD (no centering);
                # dense groups keep PCA.
                is_disease = isinstance(e, MultiHot) and e.column == "icd_codes"
                red = (TruncatedSVD(n_components=k, random_state=seed) if is_disease
                       else PCA(n_components=k, random_state=seed))
                red.fit(mat)
                # Canonicalize array layout so the fitted object behaves identically before and
                # after a pickle round-trip (see train.save_artifact for the structural guarantee).
                for attr in ("components_", "mean_"):
                    v = getattr(red, attr, None)
                    if isinstance(v, np.ndarray):
                        setattr(red, attr, np.ascontiguousarray(v))
                reducers.append(red)
        return cls(encoders, reducers)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        blocks = []
        for i, e in enumerate(self.encoders):
            b = e.transform(df)
            if self.reducers is not None:
                b = self.reducers[i].transform(b)
            blocks.append(b)
        blocks = [b for b in blocks if b.shape[1] > 0]
        if not blocks:
            raise ValueError("no feature group produced any columns")
        return np.ascontiguousarray(np.hstack(blocks).astype(np.float32))


# Sanity: the registered composites satisfy the FeatureGroup protocol.
assert isinstance(AdmetGroup(), FeatureGroup)
