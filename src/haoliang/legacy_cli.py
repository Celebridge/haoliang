"""Command handlers for the legacy personal graph and persona tools."""

import argparse
import json
from pathlib import Path

from .llm import DEEPSEEK_API_KEY_ENV, DEEPSEEK_API_URL, DEEPSEEK_DEFAULT_MODEL


def _cmd_build(args: argparse.Namespace) -> int:
    """build 子命令：卡片 → 向量 → 边 → SQLite。"""
    from contextlib import closing
    from sqlite3 import connect
    from tempfile import TemporaryDirectory

    from .jsonl_store import lock_jsonl

    destination = Path(args.out)
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as scratch:
        stage = Path(scratch)
        manifest = _build_graph_files(args, stage)
        with lock_jsonl(destination / "manifest.json"):
            # Backup into SQLite through its own transaction. Its live WAL
            # and any open readers belong to the destination connection.
            with (
                closing(connect(stage / "index.sqlite")) as source,
                closing(connect(destination / "index.sqlite")) as target,
            ):
                source.backup(target)
            for name in ("cards.jsonl", "embeddings.npy", "embedding_meta.json",
                         "edges.jsonl", "manifest.json"):
                (stage / name).replace(destination / name)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _build_graph_files(args: argparse.Namespace, out: Path) -> dict:
    from .cards import build_cards
    from .embed import embed_cards, make_embedder
    from .graph import build_edges, write_edges
    from .index import build_index
    from .query import load_cards

    # 实体表是可选的；没有就传空列表
    known_entities: list[str] = []
    if args.entities:
        known_entities = json.loads(Path(args.entities).read_text(encoding="utf-8"))

    manifest = build_cards(args.source_md, args.answers, out, known_entities)

    # 重新读一遍 cards.jsonl：build_cards 已经把卡片写到磁盘，
    # 这里用同一个列表更省事，但重读能确保「写出去的」和「算向量的」一致。
    cards = load_cards(out)

    embedder = make_embedder(
        args.embedder,
        model=args.model,
        dim=args.dim,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        dimensions=args.dimensions,
        device=args.device,
        batch_size=args.batch_size,
        request_interval=args.request_interval,
    )
    embed_cards(cards, embedder, out, include_sensitive=args.include_sensitive)

    # 向量落盘后再读回来构图：
    # 这样图构建和 query 用的是同一份 embeddings.npy，避免内存/磁盘不一致。
    import numpy as np

    emb = np.load(out / "embeddings.npy")

    edges = build_edges(cards, emb, top_k=args.top_k, min_sim=args.min_sim)
    write_edges(edges, out)

    build_index(out)

    return manifest


def _cmd_query(args: argparse.Namespace) -> int:
    """query 子命令。"""
    from .query import query_store

    result = query_store(
        args.store,
        args.query,
        top_k=args.top_k,
        depth=args.depth,
        alpha=args.alpha,
        include_sensitive=args.include_sensitive,
        include_skipped=args.include_skipped,
        explain=args.explain,
        mode="vector" if args.no_graph else args.mode,
        max_hops=args.max_hops,
        min_edge_weight=args.min_edge_weight,
        seed_pool=args.seed_pool,
    )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    print(f"query: {result['query']}")

    if result.get("seeds"):
        print(
            "seeds:",
            ", ".join(f"{k}:{v:.3f}" for k, v in result["seeds"]),
        )

    for card in result["cards"]:
        print(f"\n[{card['id']}] {card['score']:.3f}  {card['title']}")
        print(f"  {card['summary']}")
        if card.get("path"):
            print("  path:", " → ".join(card["path"]))

    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    """stats 子命令。"""
    from .query import stats

    print(json.dumps(stats(args.store), ensure_ascii=False, indent=2))
    return 0


def _cmd_fts(args: argparse.Namespace) -> int:
    """fts 子命令：SQLite FTS5 关键词检索。"""
    from .index import search_fts

    print(
        json.dumps(
            search_fts(
                args.store, args.query, args.limit,
                include_sensitive=args.include_sensitive, include_skipped=args.include_skipped,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_persona(args: argparse.Namespace) -> int:
    """persona 子命令：编译大肥鱼人设。"""
    from .persona import compile_persona

    text = compile_persona(args.preset, args.answers)

    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)

    return 0


def _cmd_summarize(args: argparse.Namespace) -> int:
    """summarize 子命令：用模型生成卡片摘要，并可重建 store。"""
    from .summarize import summarize_store

    summarize_store(
        args.store,
        args.out,
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        max_chars=args.max_chars,
        batch_size=args.batch_size,
        limit=args.limit,
        include_sensitive=args.include_sensitive,
        device=args.device,
        rebuild=not args.no_rebuild,
    )
    return 0


def register_legacy_commands(sub) -> None:
    # ---- build ----
    b = sub.add_parser(
        "build",
        help="build cards, embeddings, graph, and SQLite index",
    )
    b.add_argument("--source-md", required=True)
    b.add_argument("--answers", required=True)
    b.add_argument("--out", default="var/store")
    b.add_argument(
        "--embedder",
        default="hash",
        choices=["hash", "openai", "bge", "local"],
    )
    b.add_argument("--model", default=None)
    b.add_argument("--dim", type=int, default=256)
    b.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL (e.g. https://ark.cn-beijing.volces.com/api/v3)",
    )
    b.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="environment variable holding the API key (e.g. ARK_API_KEY)",
    )
    b.add_argument(
        "--dimensions",
        type=int,
        default=None,
        help="requested embedding dimensions (OpenAI-compatible APIs)",
    )
    b.add_argument(
        "--device",
        default=None,
        help="BGE device: mps / cpu (default: auto)",
    )
    b.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="texts per embedding request (Ark Agent Plan: <= 10)",
    )
    b.add_argument(
        "--request-interval",
        type=float,
        default=0.0,
        help="seconds to sleep between embedding batches (Ark: 0.5-1.0)",
    )
    b.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="semantic neighbors per card",
    )
    b.add_argument("--min-sim", type=float, default=0.15)
    b.add_argument(
        "--entities",
        default=None,
        help="JSON list of known entity names",
    )
    b.add_argument("--include-sensitive", action="store_true", help="allow cloud embedding of sensitive cards")
    b.set_defaults(func=_cmd_build)

    # ---- query ----
    q = sub.add_parser("query", help="search the card graph")
    q.add_argument("query")
    q.add_argument("--store", default="var/store")
    q.add_argument("--top-k", type=int, default=10)
    q.add_argument("--depth", type=int, default=2)
    q.add_argument("--alpha", type=float, default=0.85)
    q.add_argument("--json", action="store_true")
    q.add_argument("--explain", action="store_true")
    q.add_argument("--include-sensitive", action="store_true")
    q.add_argument("--include-skipped", action="store_true")
    q.add_argument(
        "--no-graph",
        action="store_true",
        help="disable PPR graph rerank (vector-only baseline)",
    )
    q.add_argument(
        "--mode",
        choices=["graph", "vector", "deep"],
        default="graph",
        help="retrieval mode: graph (PPR), vector (semantic only), deep (bounded non-semantic walk)",
    )
    q.add_argument(
        "--max-hops",
        type=int,
        default=2,
        help="deep: max non-semantic hops from the anchor",
    )
    q.add_argument(
        "--min-edge-weight",
        type=float,
        default=0.6,
        help="deep: ignore edges below this weight",
    )
    q.add_argument(
        "--seed-pool",
        type=int,
        default=8,
        help="deep: pick the anchor from this many vector seeds",
    )
    q.set_defaults(func=_cmd_query)

    # ---- stats ----
    s = sub.add_parser("stats", help="show store stats")
    s.add_argument("--store", default="var/store")
    s.set_defaults(func=_cmd_stats)

    # ---- fts ----
    f = sub.add_parser("fts", help="keyword search via SQLite FTS5")
    f.add_argument("query")
    f.add_argument("--store", default="var/store")
    f.add_argument("--limit", type=int, default=20)
    f.add_argument("--include-sensitive", action="store_true")
    f.add_argument("--include-skipped", action="store_true")
    f.set_defaults(func=_cmd_fts)

    # ---- persona ----
    pe = sub.add_parser(
        "persona",
        help="compile a short persona brief from a preset",
    )
    pe.add_argument("--preset", required=True)
    pe.add_argument("--answers", required=True)
    pe.add_argument("--out", default=None)
    pe.set_defaults(func=_cmd_persona)

    sm = sub.add_parser(
        "summarize",
        help="summarize cards with an LLM and rebuild the store",
    )
    sm.add_argument("--store", default="var/store-links")
    sm.add_argument("--out", default="var/store-summarized")
    sm.add_argument("--model", default=DEEPSEEK_DEFAULT_MODEL)
    sm.add_argument("--base-url", default=DEEPSEEK_API_URL)
    sm.add_argument("--api-key-env", default=DEEPSEEK_API_KEY_ENV)
    sm.add_argument("--max-chars", type=int, default=120)
    sm.add_argument("--batch-size", type=int, default=8)
    sm.add_argument("--limit", type=int, default=0)
    sm.add_argument("--include-sensitive", action="store_true")
    sm.add_argument("--device", default="mps")
    sm.add_argument("--no-rebuild", action="store_true")
    sm.set_defaults(func=_cmd_summarize)
