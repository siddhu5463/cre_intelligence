"""Command line: `cre seed`, `cre worker`, `cre run <file>`, `cre create-key`, `cre api`, `cre mcp`."""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cre", description="CRE Intelligence")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("seed", help="create tables and load sample data")
    p.add_argument("--no-comps", action="store_true")
    p = sub.add_parser("create-key", help="create an API key")
    p.add_argument("name")
    p.add_argument("--role", default="submitter", choices=["submitter", "reviewer", "admin"])
    p = sub.add_parser("worker", help="poll the job queue")
    p.add_argument("--once", action="store_true")
    p.add_argument("--poll", type=float, default=1.0)
    p = sub.add_parser("run", help="run one job inline and print the result")
    p.add_argument("target", help="lease file path, address/BBL (with --ownership), or 'dq'")
    p.add_argument("--ownership", action="store_true")
    p = sub.add_parser("api", help="serve the REST API")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    sub.add_parser("mcp", help="serve the MCP tools over stdio")
    args = ap.parse_args(argv)

    if args.cmd == "seed":
        from cre.seed import seed_all

        print(json.dumps(seed_all(with_comps=not args.no_comps)))
    elif args.cmd == "create-key":
        from cre.db import init_db
        from cre.seed import create_api_key

        init_db()
        print(create_api_key(args.name, args.role))
    elif args.cmd == "worker":
        from cre.worker import run_worker

        run_worker(once=args.once, poll=args.poll)
    elif args.cmd == "run":
        from cre.db import init_db
        from cre.graphs.runner import create_job, run_job

        init_db()
        if args.target == "dq":
            jid, _ = create_job("data_quality", {"source": "seed"})
        elif args.ownership:
            key = "bbl" if args.target.isdigit() else "address"
            jid, _ = create_job("ownership_research", {key: args.target})
        else:
            from cre.tools.documents import ingest_document

            doc = ingest_document(args.target)
            jid, _ = create_job("lease_extraction", {"doc_id": doc.doc_id})
        out = run_job(jid)
        out["result"].pop("trace", None)
        print(json.dumps(out, indent=2, default=str))
    elif args.cmd == "api":
        import uvicorn

        uvicorn.run("cre.api.main:app", host=args.host, port=args.port)
    elif args.cmd == "mcp":
        from cre.mcp_server.server import main as serve_mcp

        serve_mcp()
    return 0


if __name__ == "__main__":
    sys.exit(main())
