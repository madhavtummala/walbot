from __future__ import annotations

import pytest

from tools import schwab_keeper
from tools.schwab_login import LoginStopped

HOUR = 3600
NOW = 1_000_000.0


@pytest.fixture(autouse=True)
def files(monkeypatch, tmp_path):
    monkeypatch.setattr(schwab_keeper, "STATE", tmp_path / "keeper.json")


def ok(hours: float) -> dict:
    return {"state": "ok", "expires_at": NOW + hours * HOUR, "detail": ""}


@pytest.mark.parametrize(
    ("auth", "state", "due"),
    [
        (ok(100), {}, False),
        (ok(47), {}, True),
        ({"state": "expired", "expires_at": NOW - 1}, {}, True),
        ({"state": "missing", "expires_at": None}, {}, True),
        ({"state": "ok", "expires_at": None}, {}, False),
        ({"state": "unconfigured"}, {}, False),
        (ok(47), {"last_attempt": NOW - 2 * HOUR}, False),
        (ok(47), {"last_attempt": NOW - 24 * HOUR}, True),
        (ok(-5), {"stopped": "rejected"}, False),
    ],
)
def test_logs_in_only_when_due_and_at_most_daily(auth, state, due) -> None:
    assert schwab_keeper.decide(auth, state, NOW)[0] is due


def failing(unanswered: bool):
    def renew(*_args, **_options):
        # The attempt is on record before the login starts, so a crash cannot repeat it.
        assert schwab_keeper.load()["last_attempt"] == NOW
        error = LoginStopped("no")
        error.login_unanswered = unanswered
        raise error

    return renew


@pytest.mark.parametrize("unanswered", [True, False])
def test_only_an_unanswered_login_stops_further_tries(monkeypatch, unanswered) -> None:
    monkeypatch.setattr(schwab_keeper, "renew", failing(unanswered))
    assert not schwab_keeper.attempt({}, NOW)
    assert ("stopped" in schwab_keeper.load()) is unanswered


def test_a_manual_renewal_clears_an_earlier_stop(monkeypatch) -> None:
    monkeypatch.setattr(schwab_keeper, "renew", lambda *_args, **_options: "fine")
    schwab_keeper.save({"stopped": "rejected"})
    assert schwab_keeper.attempt({}, NOW)
    assert "stopped" not in schwab_keeper.load()


def test_unreadable_state_stops_logins() -> None:
    schwab_keeper.STATE.write_text("{")
    assert not schwab_keeper.decide(ok(1), schwab_keeper.load(), NOW)[0]


def test_two_renewals_cannot_run_at_once() -> None:
    with schwab_keeper.only_one(), pytest.raises(LoginStopped), schwab_keeper.only_one():
        pass


def test_watching_opens_the_viewer_before_the_login_and_closes_it_after(monkeypatch) -> None:
    order = []
    monkeypatch.setattr(schwab_keeper.Viewer, "show", lambda self: order.append("show"))
    monkeypatch.setattr(schwab_keeper.Viewer, "hide", lambda self: order.append("hide"))
    monkeypatch.setattr("builtins.input", lambda _prompt: order.append("enter"))
    monkeypatch.setattr(schwab_keeper, "renew", lambda *_args, **_options: order.append("login"))
    schwab_keeper.attempt({}, NOW, show=True)
    assert order == ["show", "enter", "login", "hide"]


@pytest.fixture
def walbot(monkeypatch):
    status = {"expires_at": 100, "detail": "fine", "callback_url": "CALLBACK"}
    links = []

    def call(_url, method="GET"):
        if method == "GET":
            return dict(status)
        links.append(1)
        return {"authorize_url": "LINK"}

    monkeypatch.setattr(schwab_keeper, "call", call)
    monkeypatch.setenv("SCHWAB_USER", "user")
    monkeypatch.setenv("SCHWAB_PASSWORD", "password")
    return status, links


def test_a_renewal_counts_only_once_the_expiry_has_moved(monkeypatch, walbot) -> None:
    status, _links = walbot
    monkeypatch.setattr(schwab_keeper, "complete_consent", lambda *_args: None)
    with pytest.raises(LoginStopped, match="did not move"):
        schwab_keeper.renew(lambda: None)

    def consent(*args):
        assert args[:4] == ("LINK", "CALLBACK", "user", "password")
        status["expires_at"] += 1

    monkeypatch.setattr(schwab_keeper, "complete_consent", consent)
    assert schwab_keeper.renew(lambda: None) == "fine"


def test_no_link_is_requested_without_a_password(monkeypatch, walbot) -> None:
    monkeypatch.setenv("SCHWAB_PASSWORD", "")
    with pytest.raises(LoginStopped, match="not set"):
        schwab_keeper.renew(lambda: None)
    assert not walbot[1]
