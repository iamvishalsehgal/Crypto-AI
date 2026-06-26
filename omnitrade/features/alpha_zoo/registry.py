"""
Alpha registry — AST-scan zoo modules, validate metadata, lazy-import on compute.

Ported from Vibe-Trading's agent/src/factors/registry.py (HKUDS, MIT license).
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

Theme = Literal[
    "momentum", "reversal", "volume", "volatility", "quality",
    "value", "liquidity", "microstructure", "sentiment", "growth", "leverage",
]

Universe = Literal["equity_us", "equity_cn", "equity_hk", "crypto", "futures"]


@dataclass(frozen=True)
class AlphaMeta:
    """Metadata for a single alpha factor, parsed from __alpha_meta__ dict."""

    id: str
    nickname: str = ""
    theme: tuple[str, ...] = ()
    formula_latex: str = ""
    columns_required: tuple[str, ...] = ("close",)
    extras_required: tuple[str, ...] = ()
    requires_sector: bool = False
    universe: tuple[str, ...] = ("equity_us",)
    frequency: tuple[str, ...] = ("1d",)
    decay_horizon: int = 5
    min_warmup_bars: int = 20
    notes: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "AlphaMeta":
        d = {**d}
        # Ensure tuples for hashable fields
        for key in ("theme", "columns_required", "extras_required", "universe", "frequency"):
            if key in d and isinstance(d[key], list):
                d[key] = tuple(d[key])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass(frozen=True)
class Alpha:
    """Lightweight handle for a registered alpha."""
    id: str
    zoo: str
    module_path: str
    meta: AlphaMeta


@runtime_checkable
class AlphaCompute(Protocol):
    def __call__(self, panel: dict) -> pd.DataFrame: ...


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class SkipAlpha(Exception):
    """Raised when alpha preconditions (columns, sector) are not met."""


class RegistryError(Exception):
    """Configuration or compute error in the alpha registry."""


# ---------------------------------------------------------------------------
# AST metadata parser
# ---------------------------------------------------------------------------

_MAX_PY_SIZE = 200_000  # bytes


def _parse_alpha_meta(path: Path) -> AlphaMeta:
    """Parse __alpha_meta__ dict from a Python file via AST — no import."""
    if path.stat().st_size > _MAX_PY_SIZE:
        raise RegistryError(f"Alpha file too large: {path}")

    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__alpha_meta__":
                    raw = ast.literal_eval(node.value)
                    if not isinstance(raw, dict):
                        raise RegistryError(f"__alpha_meta__ must be a dict in {path}")
                    return AlphaMeta.from_dict(raw)

    raise RegistryError(f"No __alpha_meta__ found in {path}")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

@dataclass
class _LoadError:
    alpha_id: str
    path: str
    error: str


class AlphaRegistry:
    """Scans zoo directories, lazily imports modules, computes alphas on demand."""

    def __init__(self, zoo_root: Optional[str] = None) -> None:
        if zoo_root is None:
            zoo_root = str(Path(__file__).resolve().parent / "zoo")
        self._zoo_root = Path(zoo_root)
        self._alphas: Dict[str, Alpha] = {}
        self._py_paths: Dict[str, Path] = {}
        self._module_cache: Dict[str, Any] = {}
        self._errors: List[_LoadError] = []
        self._scanned = False

    # ------------------------------------------------------------------
    # Scanning
    # ------------------------------------------------------------------

    def _scan(self) -> None:
        """Scan all zoo subdirectories for alpha .py files."""
        if self._scanned:
            return

        for zoo_dir in sorted(self._zoo_root.iterdir()):
            if not zoo_dir.is_dir():
                continue
            if zoo_dir.name.startswith("_") or zoo_dir.name.startswith("."):
                continue
            if zoo_dir.name == "__pycache__":
                continue

            zoo_name = zoo_dir.name
            for py_file in sorted(zoo_dir.glob("*.py")):
                if py_file.name.startswith("_"):
                    continue
                self._try_register(zoo_name, py_file)

        self._scanned = True
        logger.info(
            "AlphaRegistry scanned: %d loaded, %d failed",
            len(self._alphas), len(self._errors),
        )

    def _try_register(self, zoo: str, path: Path) -> None:
        """Parse metadata and register a single alpha file."""
        alpha_id = path.stem
        try:
            meta = _parse_alpha_meta(path)
        except Exception as exc:
            err = _LoadError(alpha_id=alpha_id, path=str(path), error=str(exc))
            self._errors.append(err)
            return

        module_path = f"omnitrade.features.alpha_zoo.zoo.{zoo}.{alpha_id}"
        alpha = Alpha(id=meta.id, zoo=zoo, module_path=module_path, meta=meta)
        self._alphas[meta.id] = alpha
        self._py_paths[meta.id] = path

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def list(
        self,
        zoo: Optional[str] = None,
        theme: Optional[str] = None,
        universe: Optional[str] = None,
    ) -> List[str]:
        """List alpha IDs, optionally filtered."""
        self._scan()
        result = []
        for alpha in self._alphas.values():
            if zoo is not None and alpha.zoo != zoo:
                continue
            if theme is not None and theme not in alpha.meta.theme:
                continue
            if universe is not None and universe not in alpha.meta.universe:
                continue
            result.append(alpha.id)
        return sorted(result)

    def get(self, alpha_id: str) -> Alpha:
        """Look up an alpha by ID."""
        self._scan()
        try:
            return self._alphas[alpha_id]
        except KeyError:
            raise KeyError(f"Alpha not found: {alpha_id}") from None

    def get_source(self, alpha_id: str) -> str:
        """Return raw source of an alpha file."""
        self._scan()
        path = self._py_paths.get(alpha_id)
        if path is None:
            raise KeyError(f"Alpha not found: {alpha_id}")
        return path.read_text(encoding="utf-8")

    def health(self) -> Dict[str, Any]:
        """Return registry health — loaded count, failures, errors."""
        self._scan()
        return {
            "loaded": len(self._alphas),
            "failed": len(self._errors),
            "errors": [{"id": e.alpha_id, "path": e.path, "error": e.error} for e in self._errors],
        }

    # ------------------------------------------------------------------
    # Compute
    # ------------------------------------------------------------------

    def compute(self, alpha_id: str, panel: dict) -> pd.DataFrame:
        """Compute a single alpha on the given panel."""
        alpha = self.get(alpha_id)
        meta = alpha.meta

        # Validate required columns
        for col in meta.columns_required:
            if col not in panel:
                raise SkipAlpha(f"{alpha_id} requires column '{col}' — not in panel")
        for col in meta.extras_required:
            if col not in panel:
                raise SkipAlpha(f"{alpha_id} requires extra '{col}' — not in panel")
        if meta.requires_sector and "sector" not in panel:
            raise SkipAlpha(f"{alpha_id} requires sector data — not in panel")

        module = self._load_module(alpha)
        compute_fn = getattr(module, "compute", None)
        if compute_fn is None:
            raise RegistryError(f"{alpha_id} has no compute() function")

        result = compute_fn(panel)
        return self._validate_output(alpha_id, result, panel.get("close"))

    def compute_all(
        self,
        panel: dict,
        themes: Optional[List[str]] = None,
        universe: Optional[str] = None,
        max_alphas: Optional[int] = None,
    ) -> pd.DataFrame:
        """Compute all matching alphas, returning a single wide DataFrame.

        Args:
            panel: Dict of column_name -> (date x asset) DataFrame.
            themes: Optional list of themes to include (e.g. ["momentum", "reversal"]).
            universe: Optional universe filter (e.g. "equity_us").
            max_alphas: Cap on number of alphas to compute (random sample if exceeded).

        Returns:
            DataFrame with alpha values as columns, indexed like panel["close"].
        """
        self._scan()

        candidates = []
        for alpha in self._alphas.values():
            if themes is not None and not any(t in alpha.meta.theme for t in themes):
                continue
            if universe is not None and universe not in alpha.meta.universe:
                continue
            candidates.append(alpha)

        if max_alphas is not None and len(candidates) > max_alphas:
            rng = np.random.RandomState(42)
            indices = rng.choice(len(candidates), size=max_alphas, replace=False)
            candidates = [candidates[i] for i in indices]

        frames: List[pd.DataFrame] = []
        succeeded = 0
        for alpha in candidates:
            try:
                result = self.compute(alpha.id, panel)
                result = result.add_prefix(f"{alpha.id}_")
                frames.append(result)
                succeeded += 1
            except SkipAlpha:
                pass
            except Exception as exc:
                logger.warning("Alpha %s compute failed: %s", alpha.id, exc)

        logger.info("AlphaRegistry compute_all: %d/%d alphas succeeded", succeeded, len(candidates))
        if not frames:
            return pd.DataFrame(index=panel.get("close", pd.DataFrame()).index)

        return pd.concat(frames, axis=1)

    # ------------------------------------------------------------------
    # Module loading
    # ------------------------------------------------------------------

    def _load_module(self, alpha: Alpha) -> Any:
        """Lazy-import an alpha module, caching in sys.modules."""
        if alpha.module_path in self._module_cache:
            return self._module_cache[alpha.module_path]

        try:
            module = importlib.import_module(alpha.module_path)
        except ImportError:
            # Fallback: load from file path
            path = self._py_paths[alpha.id]
            # Integrity check: verify file hash against known-good manifest
            self._verify_file_integrity(alpha.id, path)
            spec = importlib.util.spec_from_file_location(alpha.module_path, path)
            if spec is None or spec.loader is None:
                raise RegistryError(f"Cannot load module for {alpha.id}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[alpha.module_path] = module
            spec.loader.exec_module(module)

        self._module_cache[alpha.module_path] = module
        return module

    # ------------------------------------------------------------------
    # Integrity verification
    # ------------------------------------------------------------------

    _MANIFEST_PATH: Optional[Path] = None

    @staticmethod
    def _compute_file_hash(path: Path) -> str:
        """Compute SHA-256 hash of a file."""
        sha = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha.update(chunk)
        return sha.hexdigest()

    @classmethod
    def _load_manifest(cls) -> Dict[str, str]:
        """Load the known-good hash manifest (alpha_id → sha256)."""
        manifest_path = cls._MANIFEST_PATH
        if manifest_path is None:
            manifest_path = Path(__file__).resolve().parent / "alpha_manifest.json"
        if not manifest_path.exists():
            logger.warning(
                "Alpha manifest not found at %s — all files treated as unverified",
                manifest_path,
            )
            return {}
        try:
            import json
            raw = json.loads(manifest_path.read_text())
            return {entry["id"]: entry["sha256"] for entry in raw.get("alphas", [])}
        except Exception as exc:
            logger.warning("Failed to load alpha manifest: %s", exc)
            return {}

    @classmethod
    def _verify_file_integrity(cls, alpha_id: str, path: Path) -> None:
        """Verify a Python file's hash against the manifest. Warns on mismatch.

        Does NOT block execution — only logs warnings so legitimate new alphas
        are not broken. A future hard-enforcement mode can set
        ``ALPHA_ZOO_ENFORCE_HASHES=true`` in the environment.
        """
        manifest = cls._load_manifest()
        if not manifest:
            return  # No manifest — nothing to verify against

        expected = manifest.get(alpha_id)
        if expected is None:
            logger.warning(
                "Alpha %s not in manifest — unverified code will be executed. "
                "Run: python -m omnitrade.features.alpha_zoo.manifest --update",
                alpha_id,
            )
            return

        actual = cls._compute_file_hash(path)
        if actual != expected:
            msg = (
                f"Alpha {alpha_id} hash mismatch!\n"
                f"  Expected: {expected}\n"
                f"  Actual:   {actual}\n"
                f"  The file may have been tampered with or modified unexpectedly."
            )
            if os.environ.get("ALPHA_ZOO_ENFORCE_HASHES", "").lower() in ("1", "true", "yes"):
                raise RegistryError(msg)
            logger.warning(msg)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_output(
        alpha_id: str,
        result: pd.DataFrame,
        close: Optional[pd.DataFrame],
    ) -> pd.DataFrame:
        """Validate alpha output: is DataFrame, right shape, no inf, not all NaN."""
        if not isinstance(result, pd.DataFrame):
            raise RegistryError(f"{alpha_id} returned {type(result).__name__}, expected DataFrame")

        if close is not None and isinstance(close, pd.DataFrame):
            if result.shape != close.shape:
                logger.warning(
                    "%s: shape mismatch — result %s vs close %s",
                    alpha_id, result.shape, close.shape,
                )

        if np.isinf(result.values).any():
            logger.warning("%s contains Inf values — replacing with NaN", alpha_id)
            result = result.replace([np.inf, -np.inf], np.nan)

        nan_frac = result.isna().mean().mean()
        if nan_frac > 0.95:
            logger.warning("%s: %.0f%% NaN — likely unusable", alpha_id, nan_frac * 100)

        return result

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_manifest(self) -> Dict[str, Any]:
        """JSON-serializable manifest of all registered alphas."""
        self._scan()
        zoos: Dict[str, list] = {}
        for alpha in sorted(self._alphas.values(), key=lambda a: a.id):
            zoos.setdefault(alpha.zoo, []).append({
                "id": alpha.id,
                "nickname": alpha.meta.nickname,
                "theme": list(alpha.meta.theme),
                "universe": list(alpha.meta.universe),
                "columns_required": list(alpha.meta.columns_required),
                "decay_horizon": alpha.meta.decay_horizon,
                "min_warmup_bars": alpha.meta.min_warmup_bars,
            })
        return {
            "zoos": zoos,
            "total": len(self._alphas),
            "health": self.health(),
        }
