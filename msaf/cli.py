"""Command line of MSAF."""
import argparse

import msaf


def main(args=None):
    """Runs the `msaf` command."""
    parser = argparse.ArgumentParser(prog="msaf", description=msaf.__doc__)
    parser.add_argument("--version", action="version", version=msaf.__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    ui = commands.add_parser(
        "ui", help="Opens a web page to listen to songs and see their structure"
    )
    ui.add_argument(
        "paths",
        nargs="*",
        help="Audio files, or folders with them (e.g., an MSAF dataset). "
        "They can also be added from the page",
    )
    ui.add_argument("--port", type=int, default=0, help="Port (default: a free one)")
    ui.add_argument(
        "--no-browser", action="store_true", help="Don't open the page in the browser"
    )
    ui.add_argument(
        "--cache-dir",
        help="Folder to save the features (default: the one in the config)",
    )
    ui.add_argument(
        "--public",
        action="store_true",
        help="Accept connections from other computers, to host the page: each "
        "visitor only sees their own songs and the ones of the command",
    )
    ui.add_argument(
        "--about",
        metavar="URL",
        help="With --public, page with more information (e.g., the credits of the "
        "songs), which is linked from the top",
    )
    args = parser.parse_args(args)

    from msaf.ui import run

    try:
        run(
            args.paths,
            args.port,
            not args.no_browser,
            args.cache_dir,
            args.public,
            args.about,
        )
    except OSError as error:  # E.g., a missing file, or a port in use
        parser.exit(1, f"msaf ui: {error}\n")


if __name__ == "__main__":
    main()
