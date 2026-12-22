"""A stand-in for Schwab's login pages, as recorded from the real ones.

Every request the browser makes is answered here, so nothing reaches Schwab or Walbot.
"""

from __future__ import annotations

import json
from urllib.parse import quote

USER, PASSWORD = "fake-user", "fake-pass-XYZ"
CALLBACK = "https://walbot.example.test/schwab/callback"
PAGES = "https://sws-gateway.schwab.com/ui/host/"
CONSENT_LINK = f"https://api.schwabapi.com/v1/oauth/authorize?client_id=x&redirect_uri={quote(CALLBACK, safe='')}&state=x"

_HTML = """<body><script>
const O = __OPTIONS__, b = document.body, el = id => document.getElementById(id), go = r => { location.hash = r };
function draw() {
  const r = location.hash.slice(1);
  if (r == '/login-one-step') {
    b.innerHTML = '<h1>Log In</h1><input id=loginIdInput><input type=password id=passwordInput><button id=btnLogin>Log in</button>';
    const p = el('passwordInput');
    p.addEventListener('input', () => {
      if (O.lose_keys_once && !window.lost && p.value.length == 5) { window.lost = 1; p.value = p.value.slice(0, 3) }
      if (O.lose_keys && p.value.length == 5) p.value = p.value.slice(0, 3);
      if (O.alter_text) p.value = p.value.toUpperCase();
    });
    el('btnLogin').onclick = () => {
      if (O.reject || el('loginIdInput').value != '__USER__' || p.value != '__PASSWORD__') return;
      el('btnLogin').innerText = '';
      setTimeout(() => go(O.code ? '/code' : '/third-party-auth/cag'), 200);
    };
  }
  if (r == '/code') {
    b.innerHTML = '<h1>Enter your code</h1><input id=code style="width:600px;height:300px">';
    el('code').oninput = () => { if (el('code').value == '123456') go('/third-party-auth/cag') };
    if (O.code == 'auto') setTimeout(() => go('/third-party-auth/cag'), 4000);
  }
  if (r == '/third-party-auth/cag') {
    b.innerHTML = '<input type=checkbox id=acceptTerms><button id=submit-btn></button>';
    setTimeout(() => {
      b.innerHTML = '<h1 aria-label="Consent and Grant Form"><strong>Trader API End User Terms and Conditions</strong><p>x</p></h1>'
        + '<input type=checkbox id=acceptTerms><button>Cancel</button><button id=submit-btn>Continue</button>';
      el('submit-btn').onclick = () => {
        if (!el('acceptTerms').checked) return;
        const d = document.createElement('div');
        d.innerHTML = '<h2>Instruction and Informed Consent</h2><button id=cancel-modal-btn>Cancel</button><button id=agree-modal-btn->Accept</button>';
        b.append(d);
        el('agree-modal-btn-').onclick = () => go('/third-party-auth/account');
      };
    }, 400);
  }
  if (r == '/third-party-auth/account') {
    b.innerHTML = '<h1>Select your Schwab accounts to link</h1>'
      + [1, 1, 0].map(on => '<input class=account type=checkbox ' + (on && !O.none_ticked ? 'checked' : '') + '>').join('')
      + '<button id=cancel-btn>Cancel</button><button id=submit-btn>Continue</button>';
    el('submit-btn').onclick = () => {
      sessionStorage.ticks = [...document.querySelectorAll('.account')].map(x => +x.checked).join('');
      go('/third-party-auth/confirmation');
    };
  }
  if (r == '/third-party-auth/confirmation') {
    b.innerHTML = '<h1>Review your selected accounts</h1><button id=cancel-btn>' + (O.no_done ? 'Cancel' : 'Done') + '</button>';
    el('cancel-btn').onclick = () => { location.href = '__CALLBACK__?code=SECRET&ticks=' + sessionStorage.ticks };
  }
}
addEventListener('hashchange', draw);
location.hash ? draw() : go('/login-one-step');
</script>"""


def answer(context, **options) -> None:
    """Serve the mock pages to everything opened in ``context``."""
    html = _HTML.replace("__OPTIONS__", json.dumps(options)).replace("__USER__", USER)
    html = html.replace("__PASSWORD__", PASSWORD).replace("__CALLBACK__", CALLBACK)

    def handle(route) -> None:
        url = route.request.url
        if url.startswith(CALLBACK):
            route.fulfill(content_type="text/html", body="<h2>Schwab connected</h2>")
        elif url.startswith((PAGES, "https://evil.example.test/")):
            route.fulfill(content_type="text/html", body=html)
        elif url.startswith("https://api.schwabapi.com/"):
            # Stands in for Schwab's redirect, which a mocked response cannot issue.
            route.fulfill(content_type="text/html", body=f"<script>location.replace('{PAGES}')</script>")
        else:
            route.abort()

    context.route("**/*", handle)
