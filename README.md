# sgmviewer

An inventory, browsing and analysis tool for SGM beamline data. It walks the
beamline data directory, builds a SQLite catalogue of every project and scan,
and serves a web UI for browsing datasets, inspecting and comparing scans
(XAS/XRF plots, maps, group statistics), and running batch analyses such as
flux normalization and fit comparison.

**Beta software** — expect rough edges. Bug reports and feedback are very
welcome on the [Issues](https://github.com/regiert/sgmviewer/issues) tab.

**AI-assisted development** — a warning: this project was developed with
AI programming tools (large language models wrote most of the code). It
is covered by an automated test suite, but AI-generated code can contain
subtle errors — verify anything you rely on, and please report problems
on the [Issues](https://github.com/regiert/sgmviewer/issues) tab.

What it does:

- **Catalogue** — indexes every project directory, scan file, detector image
  and processing report under the data root into a local SQLite database.
- **Web UI** — dataset counts and disk usage over time, per-project and
  per-scan detail pages, interactive plots of scan data (served from a
  vendored Plotly bundle, no CDN needed).
- **Analysis** — spectrum overlays, group statistics, flux normalization,
  NNLS/XRF fitting helpers and batch job support, built on the bundled
  `sgmcore` analysis library.

Safety properties: the data root is only ever read, never written; the
catalogue lives entirely in a local database file; the server binds to
`127.0.0.1` by default.

## Requirements

- Python **3.10 or newer** (3.12 recommended).
- A few hundred MB of disk for the virtual environment and its dependencies
  (numpy, scipy, h5py, xraydb, fastapi, uvicorn, psutil, platformdirs,
  pillow — all installed automatically).
- Access to the data you want to catalogue: a local copy of the scans
  (see [Accessing your data with Globus](#accessing-your-data-with-globus)
  if you need to transfer data from the beamline), or — on the beamline —
  the facility archive (the scanner's default data root).

## Accessing your data with Globus

Beamline data reaches you through Globus, a research data-transfer
service. The short version — the
[step-by-step guide with screenshots](docs/SGM_Globus_Instructions.docx)
covers every click:

1. **Log in** at <https://app.globus.org>, choosing **Canadian Light
   Source** as your institution, and sign in with your User Portal
   username and password. (On a first login you may be asked to
   confirm the authentication step — continue past it.)
2. **Find your data**: in the File Manager, use **Search** to find the
   **CLS Beamline Data** endpoint and open it. You will see the
   projects/proposals you are associated with in the User Portal. At
   this point you can download individual files directly.
3. **Transfer whole datasets**: install
   [Globus Connect Personal](https://www.globus.org/globus-connect-personal)
   and give your computer's endpoint a name such as `SGM_Data`. In the
   File Manager, switch to the **2-pane** view, select your personal
   endpoint on the right (*Your Collections* → `SGM_Data`), pick a
   destination folder, tick the files you want and click **Start**.
   Transfers keep running after you close the browser — you get an
   email when one completes.

Then point the scanner and server at the folder you transferred into
(`--data-root`): any structure works, the scanner finds scan directories
wherever they sit (see [Usage](#usage)).

## Installation

### 1. Get sgmviewer

**Option A — release wheel** (simplest; one file, same on every platform):
download `sgmviewer-<version>-py3-none-any.whl` from the
[Releases](https://github.com/regiert/sgmviewer/releases) page.

**Option B — clone** (for development):

```sh
git clone https://github.com/regiert/sgmviewer.git
cd sgmviewer
```

### 2. Create a virtual environment

**Windows** (PowerShell). Install Python 3.12 from python.org (tick *Add
python.exe to PATH*), or via winget:

```powershell
winget install -p Python.Python.3.12
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

If script execution is blocked, use `Set-ExecutionPolicy -Scope CurrentUser
RemoteSigned` first, or run `python -m venv .venv` and activate with
`.venv\Scripts\activate`.

**macOS**. Install Python with Homebrew (`brew install python@3.12`) or the
python.org installer, then:

```sh
python3 -m venv .venv
source .venv/bin/activate
```

(In tcsh use `source .venv/bin/activate.csh` instead — the bash activate
script cannot be parsed by tcsh and silently leaves PATH unchanged.)

**Linux**. Install Python and venv support (Debian/Ubuntu):

```sh
sudo apt update
sudo apt install python3 python3-venv python3-pip
```

or (Fedora/RHEL):

```sh
sudo dnf install python3 python3-pip
```

then:

```sh
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install sgmviewer

From a release wheel:

```sh
pip install sgmviewer-*-py3-none-any.whl
```

Or from a clone (repository root, virtual environment active):

```sh
pip install .
```

Either way this installs the `sgmviewer` command and both Python packages
(`sgmviewer`, `sgmcore`).

## Usage

### 1. Build the catalogue

```sh
python -m sgmviewer.scanner --data-root /path/to/your-data
```

The catalogue is written to `~/sgm/inventory/sgm_inventory.db`.

The scanner does not require a fixed directory structure. With the default
`--layout auto` it uses the beamline archive layout when `<data-root>/projects`
exists, and otherwise searches the given directory and all its subdirectories
for scan data: scan directories (a folder holding `.h5` files or per-eV
subdirectories) and loose gen1/2 `.nxs` files are found wherever they sit.
Scans are grouped under their nearest project folder; scans downloaded without
a project folder (loose scan dirs at the top level) are catalogued under the
data root's own name. Processing-report folders (`*-report-*`) and hidden
folders are skipped.

Useful options:

| Option | Meaning |
|---|---|
| `--data-root DIR` | directory to index (default `/beamlinedata/SGM`, env `SGM_INV_DATA`) |
| `--db PATH` | database file (env `SGM_INV_DB`) |
| `--layout auto\|beamline\|user\|generic` | `auto` (default): beamline archive when `<root>/projects` exists, else structure-free search; `beamline`: `<root>/projects/<name>`; `user`: directories containing `raw/`; `generic`: structure-free search |
| `--workers N` | parallel scan-file workers (default 8) |
| `--force` | rescan everything, ignoring cached signatures |
| `--limit N` / `--only PRJ` | limit or restrict the scan (for testing) |

Rescans are incremental: unchanged projects are skipped. The scanner never
writes anything under the data root.

### 2. Start the web server

```sh
sgmviewer --data-root /path/to/your-data --port 8765
```

The server defaults to **user mode** (the laptop deployment): only
projects under the data directory are visible, and the badge in the top
bar reads `user`. Omit `--data-root` and the UI will ask for a folder on
first start (and remember it).

For the on-site beamline deployment, pass `--mode staff`: the whole
catalogue is visible, with facility statistics. The badge in the top bar
shows which mode is active; it is fixed at server start and cannot be
switched from the UI.

(If the shell says `sgmviewer: command not found`, the virtual environment
is not active — activate it as shown above, or run the server as
`python -m sgmviewer.web --port 8765`.)

Then open <http://127.0.0.1:8765> in a browser. Options:

| Option | Meaning |
|---|---|
| `--host` / `--port` | bind address (default `127.0.0.1:8765`) |
| `--db PATH` | catalogue database (default as above, env `SGM_INV_DB`) |
| `--data-root DIR` | data directory to scope user mode to (env `SGM_INV_DATA`) |
| `--mode user\|staff` | access mode (default `user`; env `SGM_INV_MODE`) |
| `--layout auto\|beamline\|user\|generic` | scanner layout used by UI-triggered rescans (default `auto` in user mode, `beamline` in staff mode) |

To expose the UI to other machines on a trusted network, bind with
`--host 0.0.0.0` — there is no authentication, so only do this where you
intend the data to be visible.

## Development

```sh
pip install -e ".[dev]"     # editable install + pytest
pytest tests/ -q            # full test suite
```

## Repository layout

- `sgmviewer/` — the tool: scanner, web server, static UI assets
- `sgmcore/` — analysis core (library, profiles, tests) shipped in the same wheel
- `tests/` — pytest suite for both packages

## Licence

Apache License 2.0 — see [LICENSE](LICENSE).