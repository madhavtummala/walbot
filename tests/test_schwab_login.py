from __future__ import annotations

from pathlib import Path

import pytest

from tests import schwab_mock as mock
from tools import schwab_login
from tools.schwab_login import LoginStopped, log_in

playwright = pytest.importorskip("playwright.sync_api", reason="playwright is only needed to renew Schwab")
needs_chrome = pytest.mark.skipif(not Path(schwab_login.CHROME).exists(), reason="runs in the schwab-token-renew image")


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(schwab_login, "STEP_MS", 2500)
    monkeypatch.setattr(schwab_login, "KEY_DELAY_MS", 10)
    monkeypatch.setattr(schwab_login, "PAUSE_MS", 50)
    monkeypatch.setattr(schwab_login, "HUMAN_SECONDS", 6)


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as running:
        opened = running.chromium.launch(executable_path=schwab_login.CHROME, headless=True)
        yield opened
        opened.close()


@pytest.fixture
def run(browser):
    context = browser.new_context()

    def go(link=mock.CONSENT_LINK, ask_human=lambda: None, **options):
        mock.answer(context, **options)
        page = context.new_page()
        log_in(page, link, mock.CALLBACK, mock.USER, mock.PASSWORD, ask_human)
        return page

    yield go
    context.close()


@needs_chrome
@pytest.mark.parametrize("options", [{}, {"lose_keys_once": 1}, {"lose_keys": 1}])
def test_reaches_the_callback_with_the_account_ticks_unchanged(run, options, capsys) -> None:
    assert run(**options).url.endswith("ticks=110")
    assert mock.PASSWORD not in capsys.readouterr().out


@needs_chrome
def test_waits_for_a_person_when_schwab_wants_a_code(run) -> None:
    asked = []
    assert run(code="auto", ask_human=lambda: asked.append(1)).url.endswith("ticks=110")
    assert asked == [1]


@needs_chrome
def test_a_rejected_login_is_marked_as_unsafe_to_repeat(run) -> None:
    with pytest.raises(LoginStopped, match="log in") as stopped:
        run(reject=1)
    assert stopped.value.login_unanswered
    assert mock.PASSWORD not in str(stopped.value)


@needs_chrome
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"alter_text": 1}, "password box never held"),
        ({"none_ticked": 1}, "No account is ticked"),
        # That button's id is Cancel's on the page before, so only its text tells them apart.
        ({"no_done": 1}, "confirm the review page"),
        ({"link": "https://evil.example.test/"}, "open the login page"),
    ],
)
def test_stops_when_a_page_is_not_as_recorded(run, options, message) -> None:
    with pytest.raises(LoginStopped, match=message) as stopped:
        run(**options)
    assert not stopped.value.login_unanswered
