"""Long-lived reader state for MCP / harness use.

`TermIndex` and the jieba extractor are expensive to rebuild. A server should
load them once and refresh only when `terms.jsonl` or `concepts.jsonl` changes.
"""

from __future__ import annotations

from pathlib import Path

from .concepts import concepts_path, load_concepts
from .extractors import TermExtractor, make_extractor
from .reader_config import DEFAULT_CONFIG_PATH, ReaderConfig, load_config
from .term_store import TermIndex, load_terms, terms_path


def _stamp(path: Path | None) -> tuple[int, ...]:
    if path is None:
        return ()
    try:
        stat = path.stat()
    except FileNotFoundError:
        return ()
    # The ledger uses atomic replacement. A copied-in version can retain its
    # mtime, but its inode (or ctime for an in-place edit) identifies the change.
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


class ReaderRuntime:
    def __init__(
        self,
        store: str | Path,
        *,
        config: ReaderConfig | None = None,
        config_path: str | Path | None = None,
    ):
        self.store = Path(store)
        # An explicitly injected config is owned by the caller. Otherwise keep
        # the path so a long-lived MCP process can pick up config edits.
        self._config_path: Path | None = (
            None
            if config is not None
            else Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        )
        self._config_stamp = _stamp(self._config_path)
        self.config = config or load_config(self._config_path)
        self._terms_stamp: tuple[int, ...] | None = None
        self._concepts_stamp: tuple[int, ...] | None = None
        self.terms: list[dict] = []
        self.concepts: list[dict] = []
        self.index = TermIndex([])
        self.extractor: TermExtractor = make_extractor("jieba")
        self.generation = 0

    def refresh(self) -> None:
        config_stamp = _stamp(self._config_path)
        terms_stamp = _stamp(terms_path(self.store))
        concept_path = concepts_path(self.store)
        concepts_stamp = _stamp(concept_path)
        config_changed = config_stamp != self._config_stamp
        terms_changed = terms_stamp != self._terms_stamp
        concepts_changed = concepts_stamp != self._concepts_stamp
        if not (config_changed or terms_changed or concepts_changed):
            return

        config = load_config(self._config_path) if config_changed else self.config
        concepts = load_concepts(concept_path) if concepts_changed else self.concepts
        if terms_changed:
            terms = load_terms(self.store)
            index = TermIndex(terms)
            extractor = make_extractor("jieba")
            self.terms, self.index, self.extractor = terms, index, extractor
        self.config, self.concepts = config, concepts
        self._config_stamp = config_stamp
        self._terms_stamp = terms_stamp
        self._concepts_stamp = concepts_stamp
        self.generation += 1

    def invalidate(self) -> None:
        self._terms_stamp = None
        self._concepts_stamp = None
