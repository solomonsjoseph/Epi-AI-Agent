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
included synthetic RePORT India package:

```bash
python study_installer.py --study report-india-synthetic-0.4.0.tar.gz
```

The installer asks where to store study packages. Install other studies with
the same command and their archive paths, then restart the app.
For NHANES analyses, use the corrected package version 0.3.1 or later.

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
- **Checking:** the app checks a key with its provider, then saves it to `.env`.
  A key that fails the check is not saved. The model list updates without a
  restart.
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

For a local vLLM server, run `python run_fastapi.py --reconfigure` and choose
**Connect to a compatible endpoint**. For HPC setup, see
[the Amarel instructions](config/vllm_amarel/load_llm_amarel_instruction.md).

Default semantic search uses OpenAI embeddings. When they are unavailable,
search falls back to lexical matching.

You need at least on API key or local vLLM server configure to start using the application.
## Python analyses

Generated Python runs with your account's permissions and is not an
operating-system sandbox. Read the startup warning before enabling it.
Analysis results are staged for your review.

To add a Python package, update `requirements.txt`, stop the app, and run
`uv pip install -r requirements.txt` before restarting. See
[the execution policy](tools/python_execution_policy.md) for details.
