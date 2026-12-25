"""Local platform diagnostics. Mutates only the platform DB, only with --work."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

from mip.contracts import Context, execute
from mip.knowledge import Knowledge
from mip.runtime import Registry, Runtime, local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("verify")
    for action, arg in [("layout", "page relative to Input"), ("audit", "run.json relative to Logs")]:
        command = sub.add_parser(action)
        command.add_argument("path", type=Path, help=arg)
        command.add_argument("--work", help="Persist a revision in this local work")
    options = parser.parse_args()
    registry = Registry(ROOT)
    if options.action == "verify":
        for key, model in registry.models.items():
            model.verify()
            print(key, model.backend, len(model.weights), "OK")
        return

    from mip.bridge import Panels, audit_png
    with tempfile.TemporaryDirectory() as temp:
        base = ROOT / "Logs" / "platform" if options.work else Path(temp)
        db = Knowledge(base / "knowledge.sqlite3")
        if options.action == "layout":
            stage = Panels(local(ROOT / "input", options.path))
            request = stage.request()
            ctx = Context(options.work or "preview", db, Runtime(registry))
            revision = execute(stage, ctx, request)
            value = db.get(ctx.work, "layout", request.entity, version=revision).value
        else:
            value, provenance = audit_png(ROOT, options.path)
            if options.work:
                revision = db.append(options.work, "result.audit", provenance["page"],
                                     value, provenance, status="measured")
        print(json.dumps(value, ensure_ascii=False))
        if options.work:
            print("Local revision:", revision)
        if value.get("protected_errors"):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
