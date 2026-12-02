"""Haoliang MCP server: reader primitives for a long-lived harness.

Run:

    haoliang-mcp --store var/reader --allow-write

Read tools are enabled by default. Write tools require `--allow-write`.
`confirm` is intentionally not exposed: canon stays a human CLI action.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from time import perf_counter

from .reader_tools import ReaderService


def create_server(
    store_dir: str,
    *,
    allow_write: bool = False,
    glossary_root: str | None = None,
    config_path: str | None = None,
):
    """Create a FastMCP server backed by a persistent ReaderService."""
    try:
        from mcp.server.mcpserver import MCPServer as FastMCP
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("Install haoliang[mcp] to run the MCP server") from exc

    service = ReaderService(
        store_dir,
        allow_write=allow_write,
        glossary_root=glossary_root or "var/glossary",
        config_path=config_path,
    )
    server = FastMCP("haoliang")
    activity_path = Path(store_dir) / "mcp-activity.jsonl"
    log_failed = False

    def record_activity(event: str, **fields) -> None:
        nonlocal log_failed
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "event": event,
            "pid": os.getpid(),
            "write_enabled": allow_write,
            **fields,
        }
        line = (json.dumps(entry, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            activity_path.parent.mkdir(parents=True, exist_ok=True)
            # One append per event keeps records separate across MCP processes.
            fd = os.open(activity_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(fd, "wb", buffering=0) as stream:
                stream.write(line)
        except OSError as exc:
            if not log_failed:
                logging.getLogger(__name__).warning(
                    "Haoliang MCP activity log unavailable (%s)", type(exc).__name__,
                )
                log_failed = True

    def logged_tool(name: str):
        def register(handler):
            @wraps(handler)
            def logged(*args, **kwargs):
                start = perf_counter()
                fields = {"status": "error"}
                try:
                    result = handler(*args, **kwargs)
                except Exception as exc:
                    if isinstance(exc, PermissionError):
                        fields["status"] = "denied"
                    fields["error_type"] = type(exc).__name__
                    raise
                else:
                    fields["status"] = "ok"
                    if name == "haoliang_brief":
                        fields["matched_terms"] = result["coverage"]["terms"]
                    elif name == "haoliang_observe":
                        fields["evidence_written"] = result["evidence_written"]
                    elif name == "haoliang_annotate":
                        judge = result["judge"]
                        fields["reviews_written"] = judge["reviews_written"]
                        fields["local_terms_written"] = judge["local_terms_written"]
                        if judge["error"]:
                            fields["judge_fallback"] = True
                    elif name == "haoliang_revise" and result["judge_error"]:
                        fields["judge_fallback"] = True
                    return result
                finally:
                    record_activity(
                        "tool_call",
                        tool=name,
                        duration_ms=round((perf_counter() - start) * 1000, 3),
                        **fields,
                    )

            return server.tool(name=name)(logged)

        return register

    @logged_tool("haoliang_brief")
    def haoliang_brief(
        query: str,
        domain: str | None = None,
        domain_mode: str = "soft",
        max_terms: int = 12,
    ) -> dict:
        """Use for a requested term-familiarity lookup or before explaining
        when depth depends on familiarity still unclear from the conversation.

        Call once with the current question and any known domain. Keep the task,
        object, and conditions if they affect the meaning. Zero coverage.candidate_terms
        means no matches. Each matched term includes all its historical evidence.
        Use the available quotes and contexts to judge which premises fit this question.
        Follow the current request and explain the mechanism asked about.
        """
        return service.brief(
            query,
            domain=domain,
            domain_mode=domain_mode,
            max_terms=max_terms,
        )

    @logged_tool("haoliang_domain_profile")
    def haoliang_domain_profile(domain: str, max_terms: int = 12) -> dict:
        """Use for the reader's familiarity across a whole domain. For one question use haoliang_brief."""
        return service.domain_profile(domain, max_terms=max_terms)

    @logged_tool("haoliang_annotate")
    def haoliang_annotate(
        text: str,
        domain: str | None = None,
        judge: bool = False,
        record_reviews: bool | None = None,
        record_local_terms: bool | None = None,
        project: str | None = None,
        defer_unseen: bool | None = None,
    ) -> dict:
        """Inspect a draft before adding term explanations.

        By default, undefined lists ledger-backed explanation targets.
        undecided contains candidates with insufficient evidence and their sentences.
        Use the current draft and user request to decide which need a short explanation.
        To edit, call haoliang_revise with the same text, domain and project and pass
        chosen undecided terms in priority order as selected_terms. Pass [] for ledger terms alone.

        Pass defer_unseen=false for the legacy local policy. An explicit judge=true
        uses the external judge. Its recording flags default to true in write mode.
        Pass both recording flags as false for read-only external judging.
        """
        record_by_default = judge and service.allow_write
        return service.annotate(
            text,
            domain=domain,
            judge=judge,
            record_reviews=(
                record_by_default if record_reviews is None else record_reviews
            ),
            record_local_terms=(
                record_by_default
                if record_local_terms is None
                else record_local_terms
            ),
            project=project,
            defer_unseen=(
                not (judge or record_reviews or record_local_terms)
                if defer_unseen is None else defer_unseen
            ),
        )

    @logged_tool("haoliang_revise")
    def haoliang_revise(
        text: str,
        domain: str | None = None,
        judge: bool = False,
        max_terms: int | None = None,
        record_reviews: bool | None = None,
        record_local_terms: bool | None = None,
        project: str | None = None,
        selected_terms: list[str] | None = None,
    ) -> dict:
        """Add missing definitions directly to a draft in one call.

        Pass selected_terms from annotate.undecided with the same draft, domain and
        project. An empty list edits ledger-backed terms only. Omit selected_terms
        for the legacy standalone policy. Selections require judge=false and both
        recording flags false. The existing max_terms budget applies.
        """
        # revise is documented as a read tool. Writes stay opt-in so one
        # editor call cannot create pending reviews as a side effect.
        return service.revise(
            text,
            domain=domain,
            judge=judge,
            max_terms=max_terms,
            record_reviews=(
                False if record_reviews is None else record_reviews
            ),
            record_local_terms=(
                False if record_local_terms is None else record_local_terms
            ),
            project=project,
            selected_terms=selected_terms,
        )

    @logged_tool("haoliang_observe")
    def haoliang_observe(
        term: str,
        domain: str,
        kind: str,
        quote: str = "",
        source: str = "",
        scope: str = "domain",
        context: str = "",
    ) -> dict:
        """When the user's own words this turn ask what a domain term means
        (asked) or accurately use, explain, apply, or correct it (used, explained,
        applied, corrected), record that evidence once with a short verbatim quote and source.

        If the quote needs background, add context: one or two sentences from
        the conversation about the task, object, or action at the time. Omit it
        when the quote is clear on its own or the background is unknown.
        Describe what happened. Leave out guesses about mastery or future preferences.

        Skip bare mentions, silence, third-party text, sensitive content, and internal jargon.
        """
        return service.observe(
            term,
            domain,
            kind,
            quote=quote,
            source=source,
            scope=scope,
            context=context,
        )

    @logged_tool("haoliang_propose")
    def haoliang_propose(
        term: str,
        domain: str,
        aliases: list[str] | None = None,
    ) -> dict:
        """Add a candidate domain term when a proposal without evidence is requested.
        To record user evidence, use haoliang_observe directly.
        """
        return service.propose(term, domain, aliases=aliases)

    @logged_tool("haoliang_pending_list")
    def haoliang_pending_list() -> list[dict]:
        """List unresolved reviews with card IDs for haoliang_pending_resolve."""
        return service.pending_list()

    @logged_tool("haoliang_pending_resolve")
    def haoliang_pending_resolve(
        term_id: str,
        action: str,
        domain: str | None = None,
        reason: str | None = None,
        note: str = "",
        confirmed_by: str = "",
    ) -> dict:
        """Use action "known" or "unknown" for an explicit user self-report about
        this term. Pass confirmed_by="user". Select one review by domain or reason
        if needed. Use action "archive" to retire the card.
        """
        return service.pending_resolve(
            term_id,
            action,
            domain=domain,
            reason=reason,
            note=note,
            confirmed_by=confirmed_by,
        )

    @logged_tool("haoliang_glossary_add")
    def haoliang_glossary_add(
        term: str,
        scope: str,
        project: str,
        definition: str = "",
        reason: str = "",
    ) -> dict:
        """Save project-specific or AI-coined jargon in the local glossary.

        Use scope "project" or "model".
        """
        return service.glossary_add(
            term,
            scope,
            project,
            definition=definition,
            reason=reason,
        )

    @logged_tool("haoliang_glossary_list")
    def haoliang_glossary_list(project: str | None = None) -> list[dict]:
        """List internal glossary entries, optionally for one project."""
        return service.glossary_list(project)

    record_activity("server_start")
    return server


def main() -> None:
    parser = argparse.ArgumentParser(prog="haoliang-mcp")
    parser.add_argument(
        "--store",
        default=os.environ.get("HAOLIANG_STORE", "var/reader"),
    )
    parser.add_argument(
        "--glossary-root",
        default=os.environ.get("HAOLIANG_GLOSSARY", "var/glossary"),
    )
    parser.add_argument("--config", default=None)
    parser.add_argument("--allow-write", action="store_true")
    args = parser.parse_args()

    server = create_server(
        str(Path(args.store)),
        allow_write=args.allow_write,
        glossary_root=args.glossary_root,
        config_path=args.config,
    )
    server.run()


if __name__ == "__main__":
    main()
