# Keeps Walbot's Schwab approval renewed. Separate from the Walbot image so that a browser and a
# brokerage password never share a container with the process that trades.
#
#   docker build -f docker/schwab-token-renew/Dockerfile -t schwab-token-renew .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DISPLAY=:99

# Google's own Chrome rather than Playwright's build: it is what the login was tested with, and
# rebuilding this image picks up the current release.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl tini xvfb x11vnc novnc websockify fonts-liberation \
    && curl -fsSLo /tmp/chrome.deb "https://dl.google.com/linux/direct/google-chrome-stable_current_$(dpkg --print-architecture).deb" \
    && apt-get install -y --no-install-recommends /tmp/chrome.deb \
    && rm -rf /tmp/chrome.deb /var/lib/apt/lists/*

# The Python package only. It attaches to the Chrome above, so its own browsers are not downloaded.
RUN pip install --no-cache-dir playwright==1.62.0

RUN useradd --uid 1000 --create-home app && mkdir /browser_profile && chown app:app /browser_profile
WORKDIR /app
COPY tools/__init__.py tools/schwab_login.py tools/schwab_keeper.py ./tools/
COPY --chmod=755 docker/schwab-token-renew/entrypoint.sh /usr/local/bin/entrypoint.sh

USER app
VOLUME ["/browser_profile"]
# noVNC. Answers only while a login is being watched or needs a person, with a one-time password.
EXPOSE 6080

ENTRYPOINT ["tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["python", "-m", "tools.schwab_keeper"]
