"""Take one Schwab consent link through login and back to Walbot, in the container's Chrome.

Accepts Schwab's terms and keeps the account selection exactly as Schwab shows it. Every step
checks the page against what was recorded from a manual login and stops if it differs. The
password is submitted once and never retried, so a wrong one cannot lock the account.

Chrome is started here and Playwright attaches to it, rather than Playwright launching it: that
is the setup Schwab's login was tested with.
"""

from __future__ import annotations

import subprocess
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

CHROME = "/usr/bin/google-chrome-stable"
PROFILE = Path("/browser_profile")
PORT = 9333
SCHWAB_HOST = "sws-gateway.schwab.com"
STEP_MS = 30_000
#: Unhurried on purpose: a renewal is weekly, so finishing reliably matters more than finishing soon.
KEY_DELAY_MS = 250
PAUSE_MS = 1_500
SLOW_MO_MS = 300
#: Walbot honours a consent link for 15 minutes; this leaves time for the pages after a 2FA code.
HUMAN_SECONDS = 12 * 60


class LoginStopped(RuntimeError):
    """The flow did not look as recorded, so nothing further was clicked.

    ``login_unanswered`` marks a submitted password that never led to the terms page: rejected, or
    a 2FA code nobody entered. Submitting it again unattended is what could lock the account.
    """

    login_unanswered = False


def say(message: str) -> None:
    """Print a line for ``docker logs``. Never pass it a credential or a full URL."""
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)


def at(url: str, route: str) -> bool:
    parts = urlsplit(url)
    return (parts.scheme == "https" and parts.hostname == SCHWAB_HOST
            and parts.fragment.split("?")[0] == route)


def log_in(page, authorize_url: str, callback_url: str, user: str, password: str,
           ask_human: Callable[[], None]) -> None:
    """Drive one login on ``page``, from the consent link to Walbot's callback.

    ``ask_human`` is called if the login does not lead straight to the terms page, as when Schwab
    wants a 2FA code.
    """
    from playwright.sync_api import Error

    callback = urlsplit(callback_url)
    step = "open the login page"
    submitted = past_login = False

    def on_route(route: str, timeout: float = STEP_MS) -> None:
        page.wait_for_url(lambda url: at(url, route), timeout=timeout, wait_until="commit")

    def heading(text: str) -> None:
        # By visible text, not role and name: Schwab gives the terms title a different aria-label.
        page.locator("h1:visible, h2:visible, h3:visible", has_text=text).first.wait_for(timeout=STEP_MS)

    def begin(name: str) -> None:
        nonlocal step
        step = name
        say(f"- {name}")

    def type_into(name: str, selector: str, value: str) -> None:
        """Fill a box and confirm it holds exactly ``value``. Nothing is submitted here, so retyping is safe."""
        box = page.locator(selector)
        for attempt in range(3):
            page.wait_for_timeout(PAUSE_MS)
            box.fill("", timeout=STEP_MS)  # press_sequentially adds to whatever is already there.
            if attempt < 2:
                # One key press at a time, unlike fill(), which sets the whole value at once.
                box.press_sequentially(value, delay=KEY_DELAY_MS, timeout=STEP_MS)
            else:
                box.fill(value, timeout=STEP_MS)
            page.wait_for_timeout(PAUSE_MS)  # Let the page react before checking.
            got = len(box.input_value()) - len(value)
            if box.input_value() == value:
                return
            problem = "is missing characters" if got < 0 else "has extra characters" if got else "has different characters"
            say(f"  the {name} box {problem} (try {attempt + 1} of 3)")
        box.fill("", timeout=STEP_MS)
        raise LoginStopped(f"The {name} box never held the text as typed, so nothing was submitted.")

    def press(button) -> None:
        """Let the page rest, then click. Playwright itself waits for the button to be usable."""
        page.wait_for_timeout(PAUSE_MS)
        button.click(delay=100, timeout=STEP_MS)

    try:
        begin(step)
        page.goto(authorize_url, wait_until="domcontentloaded")
        on_route("/login-one-step")
        heading("Log In")

        begin("log in")
        type_into("login ID", "#loginIdInput", user)
        type_into("password", "#passwordInput", password)
        if not at(page.url, "/login-one-step"):
            raise LoginStopped("The page changed before the login was submitted.")
        submitted = True
        press(page.locator("#btnLogin"))
        say("  Log in pressed")
        try:
            on_route("/third-party-auth/cag")
        except Error:
            say("  Schwab did not go straight on: it wants a 2FA code, or it rejected the login")
            ask_human()
            on_route("/third-party-auth/cag", HUMAN_SECONDS * 1000)

        past_login = True
        begin("accept the terms")
        heading("Trader API End User Terms and Conditions")
        page.wait_for_timeout(PAUSE_MS)
        page.locator("#acceptTerms").check(timeout=STEP_MS)
        press(page.locator("#submit-btn", has_text="Continue"))

        begin("accept the consent pop-up")
        heading("Instruction and Informed Consent")
        press(page.locator("#agree-modal-btn-", has_text="Accept"))

        begin("keep the accounts Schwab has ticked")
        on_route("/third-party-auth/account")
        heading("Select your Schwab accounts to link")
        proceed = page.locator("#submit-btn", has_text="Continue")
        proceed.wait_for(timeout=STEP_MS)
        page.wait_for_timeout(PAUSE_MS)  # The boxes are read once, so let them all arrive.
        ticks = [box.is_checked() for box in page.locator("input[type=checkbox]").all()]
        say(f"  {sum(ticks)} of {len(ticks)} accounts ticked; leaving them as they are")
        if not any(ticks):
            raise LoginStopped("No account is ticked.")
        press(proceed)

        begin("confirm the review page")
        on_route("/third-party-auth/confirmation")
        heading("Review your selected accounts")
        # This id is also the Cancel button's on the page before, so the text matters.
        press(page.locator("#cancel-btn", has_text="Done"))

        begin("return to Walbot")
        page.wait_for_url(lambda url: urlsplit(url)[:3] == callback[:3], timeout=STEP_MS, wait_until="commit")
        heading("Schwab connected")
    except Error as error:
        # Playwright's message can quote what was being filled in, so only its type is shown.
        stopped = LoginStopped(f"Stopped at '{step}' ({type(error).__name__}).")
        stopped.login_unanswered = submitted and not past_login
        raise stopped from None


def chrome_ready() -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/version", timeout=3):
            return True
    except OSError:
        return False


def start_chrome() -> subprocess.Popen:
    # A profile left by a killed container still looks in use, and Chrome would refuse it.
    for name in ("SingletonLock", "SingletonCookie", "SingletonSocket"):
        (PROFILE / name).unlink(missing_ok=True)
    process = subprocess.Popen(
        [CHROME, f"--user-data-dir={PROFILE}", f"--remote-debugging-port={PORT}",
         "--no-first-run", "--window-position=0,0", "--window-size=1280,900",
         # Docker's 64 MB /dev/shm is too small for Chrome, so it uses /tmp.
         "--disable-dev-shm-usage", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(40):
        if chrome_ready():
            return process
        time.sleep(0.5)
    stop_chrome(process)
    raise LoginStopped("Chrome did not start.")


def stop_chrome(process: subprocess.Popen) -> None:
    """Close Chrome and wait for it, so the profile's cookies are written out."""
    process.terminate()
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def complete_consent(authorize_url: str, callback_url: str, user: str, password: str,
                     ask_human: Callable[[], None]) -> None:
    """Run ``log_in`` in a Chrome opened for it and closed afterwards."""
    from playwright.sync_api import sync_playwright

    chrome = start_chrome()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.connect_over_cdp(f"http://127.0.0.1:{PORT}", no_defaults=True, slow_mo=SLOW_MO_MS)
            page = browser.contexts[0].new_page()
            page.bring_to_front()
            log_in(page, authorize_url, callback_url, user, password, ask_human)
    finally:
        stop_chrome(chrome)
