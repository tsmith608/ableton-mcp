"""Install the hot-reloading loader into Ableton's User Library.

    uv run python dev/install_dev.py "<User Library>"
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def install(library):
    library = Path(library).expanduser()
    if not library.is_dir():
        raise SystemExit("User Library not found: %s" % library)
    source = (ROOT / "AbletonMCP_Remote_Script" / "__init__.py").as_posix()
    text = (Path(__file__).with_name("live_loader.py")).read_text(encoding="utf-8")
    text = text.replace('"@@SOURCE@@"', repr(source))
    target = library / "Remote Scripts" / "AbletonMCP" / "__init__.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.read_text(encoding="utf-8") != text:
        backup = target.with_name("__init__.py.bak")
        if backup.exists():
            raise SystemExit("Move this backup away first: %s" % backup)
        target.replace(backup)
    target.write_text(text, encoding="utf-8")
    return target


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print("Installed %s" % install(sys.argv[1]))
