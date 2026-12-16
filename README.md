# Epi-AI-Agent

A local AI assistant for epidemiological research, with a browser interface
for exploring study data, reviewing evidence, and running analyses.
Supports macOS and Linux with Python 3.12.

[Watch the demo video](https://drive.google.com/file/d/1A-N8pTOn6tKcZ_D6DLPc62EWvb2e_68E/view?usp=sharing)

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
git clone https://github.com/xutao-wang/Epi-AI-Agent.git
cd Epi-AI-Agent

uv python install 3.12
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

cp .env.example .env
```

Add a provider API key to `.env`, or configure one when you first start the app.

## Start the app

```bash
python run_fastapi.py
```

Open <http://127.0.0.1:8080/>.

First startup asks you to choose a data folder, configure a model provider,
and acknowledge the generated Python execution warning.
To change providers later, run `python run_fastapi.py --reconfigure`.

## Study data

Install a study package to ask questions about its data. For example, use the
RePORT India Synthetic package:

```bash
python study_installer.py --study report-india-synthetic-0.5.0.tar.gz
```

The installer asks where to store study packages. Install other studies with
the same command and their archive paths, then restart the app.
For NHANES analyses, use package version 0.4.0 with Cohere or version
0.3.1 with OpenAI.

## Model providers

Configure the providers you want in `.env`:

- **OpenAI:** `OPENAI_API_KEY`.
- **Anthropic:** `ANTHROPIC_API_KEY`.
- **OpenRouter:** `OPENROUTER_API_KEY` and models registered in
  `config/custom_models.json`; start from
  [the example configuration](config/custom_models.example.json).
- **Amazon Bedrock (optional):** `BEDROCK_API_KEY` and `BEDROCK_REGION`.

### Adding API keys in the web page

- **Where:** open the app, then the **User** button at the bottom left of the
  sidebar, then **Add API key**. One dialog lists OpenAI, Anthropic,
  OpenRouter, Amazon Bedrock (key and region) and the compatible endpoints,
  each with its state and **Add key** or **Replace key** and **Remove saved key**.
- **First start:** when no provider works, the app opens the same list as a
  setup page. In the terminal menu, option **11** starts the app without a
  provider so you can do this in the browser.
- **Long keys:** use the web page. The terminal prompt cannot take keys of 1024
  characters or more (short-term Bedrock keys are often longer).
- **Checking:** the app checks a key with its provider, then saves it (see
  [Where keys are stored](#where-keys-are-stored)). A key that fails the check
  is not saved. The model list updates without a restart.
- **Read-only keys:** a key set in your shell or in `config/app.env` shows as
  "Set in the environment, read-only". Change it where it is set, then restart.
- **Compatible endpoints:** the dialog lists the endpoints registered in
  `config/custom_models.json`. **Enable** checks the endpoint, then makes it the
  endpoint in use, as the terminal menu does; **Disable** stops using it.
- **Expired key:** if the saved Bedrock key stops working (for example, a
  short-term key expired) and no other provider works, the app still starts and
  opens the setup page, so you can paste a new key. It does not stop at startup.
- **Who can change a key:** only this computer, from the app's own page
  (same address and port). This is a local check, not a login: any program
  running on this computer as you can already read `.env`. To use a separate
  dev server such as Vite, list its exact origin in
  `REPORT_AGENT_KEY_SCREEN_EXTRA_ORIGINS`, for example
  `REPORT_AGENT_KEY_SCREEN_EXTRA_ORIGINS=http://127.0.0.1:5173`.
- **Container:** the web page shows the state only; set the keys (for example
  `OPENAI_API_KEY`, or `BEDROCK_API_KEY` and `BEDROCK_REGION`) in the container
  environment instead, then restart it.

### Where keys are stored

- **Keychain first:** a key saved from the web page or the terminal menu goes
  to your computer's keychain (macOS Keychain, Windows Credential Locker, or
  the Linux Secret Service), through the `keyring` package. Only those OS
  backends are accepted; any other keyring backend (a third-party or
  file-based one) is refused, and a keyring chain is narrowed to its first OS
  backend. At startup the app writes a test item there, reads it back and
  deletes it; only if that works is the keychain used. Settings that are not
  secrets, such as `BEDROCK_REGION` and the enabled compatible endpoint, stay
  in `.env`.
- **One place only:** once every keychain write reads back the same, the app
  removes those keys' lines from `.env`. At startup the keychain keys are
  loaded after `.env`, so they survive a restart. A native run ignores
  `*_API_KEY` values inherited from your shell, so of the key names only
  `AWS_BEARER_TOKEN_BEDROCK` set in the shell still wins over the keychain.
- **Fallback:** with no usable keychain (no approved backend, or a test item
  that does not read back), keys go to `.env`, rewritten owner-only (mode 600).
  The dialog says which store is in use.
- **No stale keychain copy:** when the app fell back to `.env` but an approved
  keychain exists, a save or removal also deletes that key from the keychain.
  If that delete fails, the key name (never the value) is recorded in
  `REPORT_AGENT_KEYCHAIN_TOMBSTONES` in `.env`, the dialog says an older copy
  may remain, and that copy is never used; the next start with a working
  keychain deletes it. A removal in keychain mode whose keychain delete fails
  does the same and still removes the key. With no approved keychain at all,
  nothing is recorded.
- **Keychain against `.env` at startup:** without a tombstone, the keychain
  value is used. A `.env` line with the same value is removed as a duplicate;
  a different `.env` value is left alone and named (never shown) in a warning.
- **Move to keychain:** a key that an older version saved in `.env` shows
  **Move to keychain** when a keychain works. The app writes the key to the
  keychain, reads it back, and only then deletes the `.env` line; if the
  read-back fails, nothing is deleted.
- **Settings:**
  - `REPORT_AGENT_KEY_STORE=file` always uses `.env` and never touches the
    keychain (keyring is not even loaded). Keys saved in the keychain earlier
    stay there and are used again if you switch back.
  - `REPORT_AGENT_KEY_STORE=env` reads keys only from the environment the
    platform injects; the web page is read-only and the terminal menu refuses
    to save a key. Inside a container the web page is read-only too.
  - `REPORT_AGENT_KEYCHAIN_SERVICE` changes the keychain service name (default
    `epi-ai-agent`). Keys saved under the old name stay there and are not
    loaded; save them again, or switch back to the old name first.
- **Generated Python:** analysis code the model writes runs as your user with
  the same Python, and on macOS that Python can read the app's keychain items
  without a prompt. The code check refuses imports of `keyring`, `keyrings`,
  `secretstorage`, `jeepney`, `win32ctypes`, `dotenv`, every top-level package
  and module of this repository, the modules beside the analysis worker script
  and `__main__`, and the indirect importers `importlib`, `builtins`,
  `pkgutil`, `runpy` and `__import__`. It also refuses a bare `open(...)` call
  and any attribute call named `open`, such as `io.open(...)`,
  `codecs.open(...)`, `gzip.open(...)` or `Image.open(...)`. It does not catch
  every way to read a file: an imported name (`from io import open as o`),
  `io.FileIO`, `fileinput`, `linecache` and `zipfile.ZipFile(path)` all pass
  the check. The analysis process starts with `python -P`, so the worker's
  folder is not on its import path, and gets the "null" keyring backend. This
  is a policy check, not an operating-system sandbox: Guarded Local mode has
  none. Generated code can still read files your account can read, including
  the project folder and a key store kept in `.env`
  (`REPORT_AGENT_KEY_STORE=file`), and other bypasses exist (for example
  through `sys.modules` or objects the allowed libraries expose).
- **Limits:** the upload checker (plug) reads no key of its own: for each
  upload window this app lends it the conversation's Anthropic or Amazon
  Bedrock key, from wherever the app holds it (keychain or file), and the
  checker drops it at Accept (see "Key lease" below). On macOS, a new Python build (for example a recreated `.venv`) may ask
  once for keychain access to each saved key. If the keychain gets in the way
  (a key too long for the Windows Credential Locker, or a locked Secret Service
  on a headless Linux machine), set `REPORT_AGENT_KEY_STORE=file`.

For a local vLLM server, run `python run_fastapi.py --reconfigure` and choose
**Connect to a compatible endpoint**. For HPC setup, see
[the Amarel instructions](config/vllm_amarel/load_llm_amarel_instruction.md).

You need at least one API key or a local vLLM server to start the application.

## Semantic search

The default profile uses OpenAI text-embedding-3-large and `OPENAI_API_KEY`.
For semantic search with NHANES 0.4.0 and RePORT India Synthetic 0.5.0, set
`BEDROCK_API_KEY` (or `AWS_BEARER_TOKEN_BEDROCK`) and select the Cohere profile
in `.env` before restarting the app.

```dotenv
DB_RAG_EMBEDDING_PROFILE=bedrock-cohere-embed-v4
```

This profile calls Cohere Embed v4 in `us-east-1` and matches package indexes
declaring `Bedrock/cohere-embed-v4-1536`. Searches fall back to lexical
matching if the selected profile is unavailable or differs from a package's
embedding identity.

## Python analyses

Generated Python runs with your account's permissions and is not an
operating-system sandbox. Read the startup warning before enabling it.
Analysis results are staged for your review.

To add a Python package, update `requirements.txt`, stop the app, and run
`uv pip install -r requirements.txt` before restarting. See
[the execution policy](tools/python_execution_policy.md) for details.

## Optional upload checker (upload plug)

The paperclip can hand uploads to a separate checker service (a "plug") before
anything reaches a conversation. It is off by default.

### Settings

Set both in `.env` (or the environment) to turn it on:

| Variable | Meaning |
| --- | --- |
| `REPORT_AGENT_UPLOAD_PLUG_URL` | The plug's origin only, for example `http://127.0.0.1:8090`. No path, query or credentials. Plain `http` only for `127.0.0.1`, `localhost` or `::1`; otherwise `https`. |
| `REPORT_AGENT_UPLOAD_PLUG_SECRET` | Shared secret, at least 32 characters. The app refuses to start if the URL is set without it. |
| `REPORT_AGENT_UPLOAD_PLUG_TIMEOUT_SECONDS` | Server-to-server timeout, default 30. |
| `REPORT_AGENT_UPLOAD_PLUG_REQUIRED` | Optional, empty (off) by default. `1`, `true` or `yes` makes the checker mandatory: with no URL set, every upload is refused (409 `UPLOAD_PLUG_REQUIRED`) and the paperclip says "Uploads are disabled until the upload checker is configured". Any value other than `1`, `true`, `yes`, `0`, `false`, `no` or empty refuses to start. |

With no URL and the setting off, the app behaves as before and shows a
"PHI checker: off" badge next to the paperclip.

### What changes when it is on

- The paperclip opens the checker's window first, empty: the study ZIP (one
  `.zip`) is picked inside the checker's page, and this app's own file picker
  does not open. Plain uploads to `/api/threads/{id}/attachments` are refused
  (409) before the body is read.
- The checker's page runs in a modal (sandboxed iframe). The app never sees,
  stores or attaches the ZIP itself, and does not learn its name: the
  checker's errors are listed under "Study ZIP".
- A refused or failed check stays in the window: the page lists the problems
  and lets the researcher pick another ZIP. The window closes only on Accept
  and send, on Cancel (the page's or the modal's), when the page sends
  `PLUG_REJECTED` (a wrong thread or invalid limits) or speaks another contract
  version, or when it does not say `ready` within 20 seconds
  (`PLUG_UNREACHABLE`).
- When the plug releases the cleaned study ZIP, the browser gets only an opaque
  handle. The app pulls the ZIP from the plug server to server, opens it in
  memory (the ZIP itself is never written to disk or logged), checks it against
  the plug's manifest and stages each file under the name it was uploaded with
  (`Riverbend Heart (v2)_DATA.csv`), all or none, through the normal upload
  checks. The checker rewrites the author fields of Word, Excel and PDF files
  and retypes the fields of a `datapackage.json`; otherwise the dictionary,
  forms and metadata arrive as uploaded, so a PDF form arrives as a PDF.
- Files staged this way show a "Passed upload checker" badge on the composer
  chip and the message card. The model sees a `deidentified` mark on them and,
  on each dataset, the checker's per-column record in short: the method (Safe
  Harbor or Expert Determination), how many columns were kept, and each changed
  column's header, a fixed word (`NAME`, `ID`, `PARTICIPANT_ID`, `DATE`, `AGE`,
  `ZIP`, `FREE_TEXT`, `REDACTED` and so on) and what it now holds, at most 200
  per file. One fixed note explains those words, study codes, year-only or
  shifted dates, `90+` and 3-digit ZIP codes, and that the checker can miss an
  identifier, which the model must not repeat, infer from or use to re-identify
  anyone. The badge says the files came through the configured plug, not that
  no protected health information remains. The app trusts whichever plug holds
  the shared secret: a plug that does not check would still get its files
  marked. Plain uploads and files the app derives later are never marked.
- While such chips are staged, "Download passed files" beside them saves those
  files as one `passed_files.zip` (and each chip has its own small download icon, beside the x that removes it, which
  saves that one file under its staged name: `GET /api/threads/{id}/plug-attachments/{attachment_id}/download`, with
  the same rules): the files this app holds and will send, under
  their staged names, built in memory on the click
  (`POST /api/threads/{id}/plug-attachments/archive`, the chips' ids in the
  body). Only this conversation's staged files from the checker can be in it;
  any other id, a sent file, a name that is not a plain file name or two files
  with the same name fail the whole download. More files or more bytes than one
  message may hold answer 422 (`PASSED_FILES_TOO_MANY`, `PASSED_FILES_TOO_LARGE`),
  checked on the stored sizes before any file is read. The original upload is never in
  it: the checker keeps that, this app never receives it.
- In the checker's page the uploader reviews the per-column plan, chooses Safe
  Harbor or Expert Determination and answers Keep or Remove for any column the
  checker asks about. These choices are made in the checker, not in this app.

### Key lease

The checker reads no model key from its environment or files. It borrows the
researcher's key for one upload window (contract 6, required):

- When the window opens, before the checker's page loads, the browser asks this
  app for a lease (`POST /api/upload-plug/lease`, body `{"thread_id": ...}`,
  the conversation id only). This app reads the key of the provider the
  conversation's model runs on, the same way that model's own calls read it,
  and sends it to the checker server to server:
  `PUT {url}/v1/threads/{thread_id}/lease` with
  `{"provider": "anthropic", "key": ...}` or
  `{"provider": "bedrock", "key": ..., "region": ...}`. The browser gets `204`
  or an error code, never the key; the key never goes through the checker's
  page, its messages or its URL.
- Only Anthropic and Amazon Bedrock keys can be lent. A conversation whose
  model runs on OpenAI, OpenRouter or a compatible endpoint gets
  `LEASE_PROVIDER_UNSUPPORTED` ("The PHI checker can use only an Anthropic or
  Amazon Bedrock key. Add one in User > Add API key."); one with no usable key
  gets `LEASE_NO_KEY` ("Add an Anthropic or Amazon Bedrock key in User > Add
  API key first."). The window then does not open.
- The checker holds the key in memory only and drops it itself when the
  researcher presses Accept, and on cancel, refusal or expiry. When the window
  closes (done, cancel, close or page unload) the browser also asks this app to
  release it (`DELETE /api/upload-plug/lease/{thread_id}`, best effort), and
  this app sends `DELETE {url}/v1/threads/{thread_id}/lease`.
- This app keeps no copy beyond the one request and never logs the key, puts
  it in an error or returns it. The key is read fresh at each window open, so
  a saved, removed or moved key, or a restart, takes effect at the next one.
- The key travels only to the configured checker URL: plain `http` only when
  its host is `127.0.0.1`, `localhost` or `::1`, `https` for any other host.
  The routes take the key routes' guard (this computer, this app's own page).
- Plug answers: `204` is the only success; `401`/`403` and any other `4xx`
  (including `422` for a region it does not allow) are `PLUG_REJECTED` with a
  fixed message, `409` is `CONTRACT_MISMATCH`, and any `5xx`, timeout or
  connection error is `PLUG_UNREACHABLE`. Nothing the checker writes is shown.

### Contract version 6 (pinned)

Browser and plug page (`postMessage`, exact origin and source window checked
both ways):

- The app loads `{origin}/embed?thread_id={id}&contract=6`, after the key
  lease is held.
- Plug to app: `{type: "ready"}`, `{type: "done", thread_id, handle}`,
  `{type: "cancel"}`, `{type: "error", code}`; every message carries
  `contract: "6"`. The page sends `error` only as `PLUG_REJECTED`; codes are
  `[A-Z_]` only, and anything else becomes `PLUG_REJECTED`. An `error` on another contract version, and a
  `CONTRACT_MISMATCH` the app server gets when it pulls the files, show the
  same contract-mismatch message.
- App to plug, once, after `ready`: `{type: "caps", contract, thread_id, caps}`.
  No file: the researcher picks the ZIP in the plug's page. `caps` holds this
  app's limits: `max_files`, `max_file_bytes`,
  `max_total_bytes`, `max_table_rows`, `max_table_columns`, `max_table_cells`,
  `max_data_files`. Only the checker's data tables count against
  `max_data_files` (`REPORT_AGENT_ATTACHMENT_MAX_GATE_DATA_FILES`, default 25,
  1 to 100); its dictionaries, forms and package description ride along, up to 50.
- A handle matches `^[A-Za-z0-9_-]{16,128}$`.

App server and plug (`Authorization: Bearer {secret}`, `X-Gate-Contract: 6`,
no redirects, no proxy settings from the environment; the delivery routes also
carry the query `thread_id`, the lease routes above carry none):

- `GET {url}/v1/deliveries/{handle}` returns
  `{contract: "6", archive: {size, sha256}, members: [{path, mime, size, sha256}, ...], record: {path, mime, size, sha256}}`.
  Each `path` is a role folder (`dataset`, `dictionary`, `forms` or `metadata`)
  and the uploaded file name: printable ASCII, no slash or backslash,
  starting with a letter, digit, `_` or `(`, at most 200 characters before
  `.csv`, `.tsv`, `.xlsx`, `.txt`, `.md`, `.json`, `.xml`, `.docx` or `.pdf`.
- Before the archive is fetched, the app checks every path, that file names are
  unique ignoring case across the delivery, its file count, per-file and total
  caps, and that `archive.size` is at most
  `sum(size) + 22 + sum(76 + 2 * len(path))`, the record counted as one more
  entry. `record` must be `record/columns.json`, `application/json`, 1 byte to
  2 MiB. A delivery refused here is not spent.
- `GET {url}/v1/deliveries/{handle}/archive` returns the ZIP, read up to
  `archive.size` and checked against `archive.sha256`.
- The ZIP's entries must be exactly the manifest's paths (no extra, missing,
  duplicate, directory, absolute, `..` or backslash entry), not encrypted,
  stored or deflated only, each with its manifest size and sha256, and the
  record must be the last entry.
- The record is the checker's per-column record: `contract`, `method`, `model`,
  `prompt_version`, `gate`, `request_sha256`, `statement`, `not_sent`, `unchanged_files`,
  `columns` (per column: `file`, `sheet`, `header`, `action`, `written`,
  `source`, `reason`, `cells_changed`, `note`) and `risk` (uniqueness counts per
  table). The app checks its sha256 and validates it strictly: ASCII JSON,
  exactly these keys, the closed lists of methods, actions and sources,
  non-negative whole numbers, strings of at most 1024 characters, and every
  column and count belonging to a delivered dataset (matched by name, as the
  record names files by their path in the uploaded ZIP). It is not staged as
  an attachment. Each dataset keeps its own summary with the file; only the
  method, the kept count and the changed columns reach the model, never the
  counts, reasons, notes or statement. Any failure refuses the whole delivery
  with a fixed `PLUG_REJECTED` message; a 409 is `CONTRACT_MISMATCH`.
- A delivery can be pulled once.

### Limits

- Native run only: `compose.yaml` does not pass the plug variables.
- Open the app at the exact origin the plug expects (`127.0.0.1` and
  `localhost` are different origins).
- With the plug on, images and loose files cannot be attached.
- Typed chat text is not checked by the plug.
- If staging fails after the pull, the delivery is spent: upload the ZIP again.
  The error lists the app's reason codes.
- The checker this was built for (epi-phi-gate) is pre-1.0, tested on synthetic
  data only, and not cleared for real protected health information.
