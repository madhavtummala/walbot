# Walbot - Pluggable Trading Platform

Walbot is a plugin-oriented trading automation platform with optional agent integration. It supports modular market data connectors, extensible trading algorithms, MCP-facing tools for agent runtimes, and automatic DuckDB caching.

## Architecture

The project follows a **Plugin-Oriented Architecture**:

- **Core (`src/core/`)**: Config, interfaces, orders, portfolio logic, and bot runtime.
- **Connectors (`src/connectors/`)**: Modular market-data providers.
- **Data (`src/data/`)**: State, cache, DuckDB storage, universe, and provider fallback logic.
- **Algorithms (`src/algorithms/`)**: Strategy plugins for equities, options, and DCA.
- **MCP (`src/mcp_server.py`)**: Agent-facing tools for runtimes such as OpenClaw.

## Features

- **Standardized Interfaces**: Easily add new connectors or algorithms.
- **Automatic Caching**: `BaseConnector` automatically caches all requests to DuckDB.
- **Waterfall Fallback**: Configurable provider order ensures data availability.
- **Shared Signals**: Reusable indicator library for all strategies.
- **DuckDB Integration**: Fast, columnar storage for market data.

## Getting Started

### Prerequisites

```bash
pip install -r requirements.txt
```

### Configuration

Everything non-secret lives in `config/walbot.yaml`, one file with a section per concern:
`accounts`, `data_sources`, `tradable_universe`, `algorithms`, and the bot runtime. Keep secrets
in environment variables referenced by `*_env` fields, never in the YAML.

That file is gitignored -- it names the accounts you actually trade -- so start from the
template:

```bash
cp config/walbot.yaml.sample config/walbot.yaml
```

The template is deliberately minimal: one account per broker type and one algorithm. Every key
it omits has a default, and the dashboard writes your tuning back into the real file as you go.
A container started against an empty volume seeds the same template.

### Running the Dashboard

```bash
python -m src.container_entrypoint
```

This starts the dashboard/API on port `8000` and the MCP tool server for external agents on
port `8001`. The built-in bot scheduler also runs, but nothing fires unless an algorithm is
deployed and switched on in the dashboard (see below).

Open the dashboard at:

```text
http://localhost:8000
```

Override the ports with `--port` / `--mcp-port` or the `PORT` / `MCP_PORT` environment
variables:

```bash
python -m src.container_entrypoint --port 8010
```

Logging defaults to `WARNING`. Raise it with `TRADING_LOG_LEVEL=INFO` or lower it with
`DEBUG` (which also turns Uvicorn's per-request access logs back on).

## Local Development

Install dependencies:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt
```

Create `.env` in the project root. For local non-Docker development, paths may stay relative:

```bash
TRADING_CONFIG_FILE=config/walbot.yaml
STATE_DUCKDB_PATH=data/walbot.duckdb
```

After setup, run the dashboard with the command in [Running the Dashboard](#running-the-dashboard).

There are no `--bot` / `--mcp` process-wide modes. The dashboard, the bot scheduler, and the
MCP tool server all start together; whether an algorithm is driven by the clock or by an agent
is a property of its *deployment*. An algorithm is deployed by naming the one account it
trades, and carries a **cron expression** evaluated in market time — `0 11 * * 1-5` — or an
empty one, which parks it: switched on, waiting for an agent. A process mode could only
contradict the deployment's own schedule.

An algorithm trades at most one account; an account may run several algorithms. Deployment
lives on the algorithm's own section in `walbot.yaml`, beside its tuning:

```yaml
algorithms:
  options_maxxing:
    account_id: local_paper   # omit to leave it undeployed
    enabled: false
    cron: 2/10 10-15 * * 1-5  # empty means an agent drives it
```

There is no out-of-band trade approval. Review happens through the MCP flow instead:
`get_algorithm_plan` runs the algorithm, places nothing, and returns the plan with a
`plan_token`. An external agent reviews it against outside information and calls
`place_orders(plan_token)` only when satisfied. The plan itself never travels back — it is held
server-side, so what executes is what was reviewed.

## Exposing the Dashboard

The dashboard and API have no login of their own, and can turn on live trading. Never expose them
directly: put a reverse proxy with a password in front, and leave only `/schwab/callback` open.

## Schwab Authorization

Schwab uses three-legged OAuth. The dashboard drives the whole consent flow, so no manual
copy-paste of authorization codes is needed.

Set these alongside the other environment variables:

```bash
SCHWAB_APP_KEY=...
SCHWAB_APP_SECRET=...
SCHWAB_CALLBACK_URL=https://your-host/schwab/callback
SCHWAB_ACCOUNT_NUMBER=...
```

`SCHWAB_CALLBACK_URL` must match a callback URL registered on the Schwab developer app
byte-for-byte, and Schwab requires HTTPS. Behind a TLS reverse proxy, point it at this app's
`/schwab/callback` route.

Once set, a status pill appears at the top of the dashboard:

- **green** - authorized, more than 36 hours of refresh-token life left
- **amber** - expires within 36 hours
- **red** - expired, or never authorized

Click the pill to authorize. A popup carries you through Schwab login and consent, the
callback route exchanges the code for a refresh token, and the pill turns green.

Schwab refresh tokens expire **7 days** after the consent that minted them. Refreshing an
access token does not extend that window, so this is a weekly click. Leave
`SCHWAB_REFRESH_TOKEN` unset — the token lives in the state store under `schwab_oauth_token`
along with its issue time, and a stale env value would override it.

### Automatic renewal

The optional `schwab-token-renew` container does that weekly click. It checks hourly, and with less
than 48 hours left it signs in to Schwab in its own Chrome and walks through the consent pages,
accepting Schwab's terms and leaving the account selection as Schwab shows it.

```bash
mkdir -p schwab-token-renew/browser_profile   # a signed-in browser; keep it out of shared backups
nano schwab-token-renew/login.env             # SCHWAB_USER='...' and SCHWAB_PASSWORD='...', nothing else
chmod 600 schwab-token-renew/login.env
docker compose --profile schwab-token-renew up -d
docker exec -it schwab-token-renew python -m tools.schwab_keeper --now --show   # first login
```

`--show` lets you watch: go to `http://HOST:6080/vnc.html` over your private network or VPN and
enter the one-time password the command prints. Never forward that port to the internet. Expect
Schwab to want a 2FA code the first time; you have 12 minutes to type it into that browser, and
the rest finishes by itself. Later renewals run unseen unless Schwab asks for a code again.

It logs in at most once a day, and stops completely if a submitted login goes nowhere, so that a
changed password cannot lock the account. `docker logs schwab-token-renew` says why; the same `--now`
command starts it again. Nothing is sent to your phone, so the dashboard pill turning amber is
the sign that it needs you.

Warm or refresh the local YFinance market-data cache:

```bash
python -m src.data.cache_warmup
```

By default this refreshes the configured algorithm universe with enough daily EOD bars for the configured backtest period and recent 15-minute intraday bars. Existing cached rows are preserved unless `--clear` is supplied.

Warm only one algorithm's symbols for a single America/Chicago market date:

```bash
python -m src.data.cache_warmup --algorithm rally_rotation --start-date 2026-06-03 --end-date 2026-06-03
```

Use `--eod` or `--intraday` to warm only that bar category. Use `--symbols SPY QQQM` instead of `--algorithm` to warm an explicit symbol list.

Long backtests (e.g. 12M) fetch a lot of history and replay thousands of cached reads. The
replay runs on read-only DuckDB connections, so other *processes* -- a cache warmup, CLI tools
-- can keep reading while it runs. The network fetch itself holds no database lock at all.

DuckDB allows one read-write process per database file, and while a process holds it
read-write no other process can open the file at all -- not even read-only. So the dashboard,
the scheduler and the MCP tool server all share a single process rather than contending for
`data/walbot.duckdb`; inside that process DuckDB's own MVCC interleaves readers and writers.
Running a CLI tool against the same file while the dashboard is up is still the one case that
can collide, and it retries briefly before failing (`LOCK_WAIT_SECONDS` in
`src/data/duckdb_store.py`).

Docker starts the dashboard, the scheduler, and the MCP tool server together (there is no mode
flag -- see [Running the Dashboard](#running-the-dashboard)):

```bash
docker run --rm -p 8000:8000 -p 8001:8001 ghcr.io/madhavtummala/walbot:latest
```

With compose:

```bash
docker compose up
```

Run tests:

```bash
pytest
```

## Project Layout

- `src/api/` - FastAPI API, payload builders, and static web app server
- `src/algorithms/` - algorithm plugins and strategy implementations
- `src/connectors/` - market-data provider connectors
- `src/core/` - config, interfaces, orders, portfolio logic, and bot runtime
- `src/data/` - state, cache, universe, and storage helpers
- `src/execution/` - live runner and backtest execution
- `src/mcp_server.py` - MCP tools for external agent runtimes
- `src/container_entrypoint.py` - Docker/local runtime entrypoint: dashboard, scheduler, and MCP server
- `web/` - dashboard HTML, CSS, and JavaScript
- `config/` - committed non-secret runtime config
- `Dockerfile` - production image
- `docker-compose.yml` - local container run helper
- `.github/workflows/docker-publish.yml` - GHCR publisher

## Safety Notes

- `ALPACA_BASE_URL=https://paper-api.alpaca.markets` is the default and recommended starting point.
- `KILL_SWITCH=true` prevents order submission.
- Treat generated signals and backtests as decision support, not instructions.
- Backtests are approximate and do not guarantee live execution quality.
