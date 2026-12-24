"""``python -m gekko_rust.studio [model.py ...]``"""

import argparse
import webbrowser

from .server import Studio


def main():
    parser = argparse.ArgumentParser(prog="python -m gekko_rust.studio", description=__doc__)
    parser.add_argument("model", nargs="*", help="Python files with a GEKKO model")
    parser.add_argument("--port", type=int, default=0, help="default: 8765, or a free one")
    parser.add_argument("--no-browser", action="store_true", help="only print the address")
    args = parser.parse_args()
    studio = Studio(args.model, port=args.port)
    print(f"GEKKO Embedded Control Studio: {studio.url}\nPress Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(studio.url)
    try:
        studio.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        studio.close()


if __name__ == "__main__":
    main()
