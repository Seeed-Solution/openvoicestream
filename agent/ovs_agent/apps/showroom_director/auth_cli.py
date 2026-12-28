"""CLI utility to inspect, reset, or set the showroom_director :18000 admin password.

Usage:
  python -m ovs_agent.apps.showroom_director.auth_cli status [--state-path <path>]
  python -m ovs_agent.apps.showroom_director.auth_cli reset [--state-path <path>]
  python -m ovs_agent.apps.showroom_director.auth_cli set-password [--state-path <path>] [--password <pw> | --password-stdin]
"""
from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

from .auth import ShowroomAuthManager


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or "python -m ovs_agent.apps.showroom_director.auth_cli",
        description="Manage showroom_director :18000 dashboard admin password.",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    for name, help_text in (
        ("status", "Show persisted password authentication status"),
        ("reset", "Reset persisted password so next browser visit prompts for setup"),
        ("set-password", "Set or replace the admin password (hot-reloads without restart)"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument(
            "--state-path",
            type=Path,
            default=None,
            help="Override auth.json path (default: $OVS_AUTH_STATE_PATH or /var/lib/ovs-agent/auth.json)",
        )
        if name == "set-password":
            grp = p.add_mutually_exclusive_group()
            grp.add_argument(
                "--password",
                default=None,
                help="New password (8-128 chars; prefer interactive prompt or --password-stdin in shells)",
            )
            grp.add_argument(
                "--password-stdin",
                action="store_true",
                help="Read new password from stdin (single line)",
            )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    mgr = ShowroomAuthManager(state_path=args.state_path)

    if args.action == "status":
        print(json.dumps(mgr.get_record_summary(), ensure_ascii=False))
        return 0

    if args.action == "reset":
        existed = mgr.reset()
        if existed:
            print(
                f"Password reset ({mgr.state_path} removed). "
                "Open :18000 in a browser to register a new password (takes effect immediately)."
            )
        else:
            print(
                f"No password configured ({mgr.state_path} not present). "
                "Open :18000 in a browser to register a new password."
            )
        return 0

    if args.action == "set-password":
        pw: str
        if args.password is not None:
            pw = args.password
        elif args.password_stdin:
            pw = sys.stdin.readline().rstrip("\r\n")
        else:
            if not sys.stdin.isatty():
                print("ERROR: stdin is not a TTY; pass --password-stdin or --password", file=sys.stderr)
                return 2
            pw1 = getpass.getpass("New dashboard password (8-128 chars): ")
            pw2 = getpass.getpass("Confirm dashboard password: ")
            if pw1 != pw2:
                print("ERROR: passwords do not match", file=sys.stderr)
                return 1
            pw = pw1
        try:
            mgr.set_password(pw)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(
            f"Admin password updated at {mgr.state_path} (mode 0600). "
            "Existing browser sessions have been invalidated immediately."
        )
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
