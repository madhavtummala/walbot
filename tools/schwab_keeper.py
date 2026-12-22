"""Keep Walbot's Schwab approval from expiring. Runs in the schwab-token-renew container.

    python -m tools.schwab_keeper          # check hourly, renew when it is nearly due
    python -m tools.schwab_keeper --now    # renew once now, clearing any earlier stop
    python -m tools.schwab_keeper --now --show    # the same, watching it over noVNC

Logs in at most once a day. If a submitted login goes nowhere it stops trying until ``--now`` is
run by a person, because repeating a rejected password is how an account gets locked. When Schwab
wants a 2FA code, the browser is shown over noVNC with a one-time password until the login is done.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from tools.schwab_login import HUMAN_SECONDS, LoginStopped, complete_consent, say

AUTH = "http://walbot:8000/api/schwab/auth"
CHECK_EVERY = 3600
RENEW_WITHIN = 48 * 3600
#: A little under a day, so a daily attempt does not drift later each time.
ATTEMPT_GAP = 23 * 3600
STATE = Path("/browser_profile/renewal-state.json")


def call(url: str, method: str = "GET") -> dict[str, Any]:
    with urllib.request.urlopen(urllib.request.Request(url, method=method), timeout=15) as response:
        return json.load(response)


def load() -> dict[str, Any]:
    try:
        return json.loads(STATE.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        # Without its memory of the last attempt it cannot know that another one is safe.
        return {"stopped": "its saved state could not be read"}


def save(state: dict[str, Any]) -> None:
    fresh = STATE.with_suffix(".new")
    fresh.write_text(json.dumps(state))
    fresh.replace(STATE)


def decide(auth: dict[str, Any], state: dict[str, Any], now: float) -> tuple[bool, str]:
    """Whether to log in now, and why or why not."""
    if state.get("stopped"):
        return False, f"stopped: {state['stopped']}. Renew by hand with --now."
    if auth.get("state") == "unconfigured":
        return False, "Walbot has no Schwab app configured"
    expires_at = auth.get("expires_at")
    if auth.get("state") not in {"missing", "expired"}:
        if not expires_at:
            return False, "Walbot does not know when the approval expires"
        if expires_at - now > RENEW_WITHIN:
            return False, f"not due: {auth.get('detail')}"
    if now - state.get("last_attempt", 0) < ATTEMPT_GAP:
        return False, "due, but already tried within the last day"
    return True, f"due: {auth.get('detail')}"


@contextmanager
def only_one() -> Iterator[None]:
    """Stop the hourly loop and a manual ``--now`` from using the profile at the same time."""
    with STATE.with_suffix(".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise LoginStopped("Another renewal is already running.") from None
        yield


class Viewer:
    """noVNC onto the virtual screen, switched on only while a person is needed."""

    def __init__(self) -> None:
        self.running: list[subprocess.Popen] = []

    def show(self) -> None:
        if self.running:
            print("\nSchwab needs you, in the browser you already have open.\n", flush=True)
            return
        password = secrets.token_hex(4)  # VNC reads no more than eight characters.
        handle, secret = tempfile.mkstemp()  # Readable by this user only; x11vnc deletes it once read.
        with os.fdopen(handle, "w") as file:
            file.write(password)
        quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        self.running = [
            subprocess.Popen(["x11vnc", "-localhost", "-rfbport", "5900", "-forever", "-shared",
                              "-passwdfile", f"rm:{secret}"], **quiet),
            subprocess.Popen(["websockify", "--web=/usr/share/novnc", "6080", "127.0.0.1:5900"], **quiet),
        ]
        print(f"\nOpen http://THIS-MACHINE:6080/vnc.html in a browser.\nOne-time password: {password}\n"
              f"If Schwab wants a code, you have {HUMAN_SECONDS // 60} minutes to enter it.\n", flush=True)

    def hide(self) -> None:
        for process in self.running:
            process.terminate()
        for process in self.running:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        self.running = []


def renew(ask_human: Callable[[], None]) -> str:
    """Log in with a fresh link from Walbot, and return its new status once the expiry has moved."""
    user, password = os.getenv("SCHWAB_USER"), os.getenv("SCHWAB_PASSWORD")
    if not user or not password:
        raise LoginStopped("SCHWAB_USER and SCHWAB_PASSWORD are not set.")
    before = call(AUTH)
    # The running Walbot has to issue the link: it saves the state it checks when Schwab redirects back.
    link = call(f"{AUTH}/start", method="POST")["authorize_url"]
    complete_consent(link, before["callback_url"], user, password, ask_human)
    after = call(AUTH)
    if (after.get("expires_at") or 0) <= (before.get("expires_at") or 0):
        raise LoginStopped("Schwab finished, but Walbot's expiry did not move.")
    return after["detail"]


def attempt(state: dict[str, Any], now: float, show: bool = False) -> bool:
    # Saved first: if this crashes and the container restarts, it must not log in again.
    state = {**state, "last_attempt": now}
    save(state)
    viewer = Viewer()
    try:
        if show:
            viewer.show()
            input("Connect first, then press Enter here to start the login. ")
        say(f"Renewed: {renew(viewer.show)}")
        return True
    except LoginStopped as error:
        say(f"NOT renewed: {error}")
        if error.login_unanswered:
            save({**state, "stopped": "Schwab did not accept the login, or a 2FA code was not entered in time"})
            say("Stopped trying, so repeated logins cannot lock the account. Renew by hand with --now.")
    except (OSError, EOFError) as error:
        say(f"NOT renewed: {type(error).__name__}: {error}")
    finally:
        viewer.hide()
    return False


def watch() -> None:
    said = ""
    while True:
        try:
            due, reason = decide(call(AUTH), load(), time.time())
        except (OSError, ValueError) as error:
            due, reason = False, f"cannot reach Walbot ({type(error).__name__})"
        if reason != said:
            say(reason)
            said = reason
        if due:
            try:
                with only_one():
                    attempt(load(), time.time())
            except LoginStopped as error:
                say(str(error))
        time.sleep(CHECK_EVERY)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--now", action="store_true", help="Renew once now, clearing any earlier stop")
    parser.add_argument("--show", action="store_true", help="With --now: watch the browser from the start")
    args = parser.parse_args()
    if args.show and not args.now:
        parser.error("--show needs --now")
    # Turned into an exit so Chrome is closed properly when the container stops.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    if not args.now:
        watch()
    try:
        with only_one():
            sys.exit(0 if attempt({}, time.time(), args.show) else 1)
    except LoginStopped as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
