import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import "@testing-library/jest-dom/vitest";
import { useEffect } from "react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { createApiClient } from "./apiClient";
import App from "./App";
import AppShell from "./AppShell";
import ProviderGate from "./ProviderGate";
import type { ProviderStatus } from "./types";

const CANARY = "CANARYQX7";

function fakeKey(length: number): string {
  const prefix = `bedrock-api-key-${CANARY}`;
  const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  let body = "";
  for (let index = 0; body.length < length - prefix.length; index += 1) {
    body += alphabet[(index * 7) % alphabet.length];
  }
  return prefix + body;
}

const NOT_SET = { configured: false, state: "not_set", source: "none" } as const;
const SETUP: ProviderStatus = {
  setup_required: true,
  web_setup_available: true,
  bedrock: { configured: false, region: null, state: "not_set", source: "none" },
  providers: { openai: NOT_SET, anthropic: NOT_SET, openrouter: { ...NOT_SET, hint: null } },
  compatible: { source: "none", endpoints: [], hint: "No compatible models are registered. Copy config/custom_models.example.json to config/custom_models.json, edit the endpoint, and retry." },
};
const READY: ProviderStatus = {
  ...SETUP,
  setup_required: false,
  bedrock: { configured: true, region: "us-east-1", state: "working", source: "app store" },
};
const OPENAI_READY: ProviderStatus = {
  ...SETUP,
  setup_required: false,
  providers: { ...SETUP.providers, openai: { configured: true, state: "working", source: "app store" } },
};

interface Call {
  url: string;
  method: string;
  body: string;
}

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function deferred() {
  let resolve!: (response: Response) => void;
  const promise = new Promise<Response>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

function fakeServer(responses: Record<string, Array<Response | Promise<Response>>>) {
  const calls: Call[] = [];
  const fetchImpl = vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = String(input);
    const method = init.method ?? "GET";
    calls.push({ url, method, body: typeof init.body === "string" ? init.body : "" });
    const queue = responses[`${method} ${url}`];
    const next = queue?.shift();
    if (!next) {
      throw new Error(`unexpected request ${method} ${url}`);
    }
    return next;
  });
  return { apiClient: createApiClient({ fetchImpl: fetchImpl as typeof fetch }), calls };
}

function FakeApp({
  footer,
  notice,
  onMount,
  version,
}: {
  footer: React.ReactNode;
  notice: React.ReactNode;
  onMount: () => void;
  version: number;
}) {
  useEffect(onMount, []);
  return (
    <AppShell
      conversation={
        <>
          {notice}
          <p>Model list version {String(version)}</p>
        </>
      }
      headerAction={null}
      input={
        <>
          <label htmlFor="draft">Draft</label>
          <textarea id="draft" />
        </>
      }
      sidebar={<p>Saved conversations</p>}
      sidebarFooter={footer}
    />
  );
}

function renderGate(apiClient: ReturnType<typeof createApiClient>) {
  const mounts = vi.fn();
  render(
    <ProviderGate
      apiClient={apiClient}
      renderApp={(footer, version, notice) => (
        <FakeApp footer={footer} notice={notice} onMount={mounts} version={version} />
      )}
    />,
  );
  return mounts;
}

function keyInput(label = "Amazon Bedrock"): HTMLInputElement {
  return screen.getByLabelText(`${label} API key`) as HTMLInputElement;
}

function row(name: string): HTMLElement {
  return screen.getByRole("region", { name });
}

// Opens the key form of one provider row (setup page or dialog).
function openRow(name: string) {
  fireEvent.click(within(row(name)).getByRole("button", { name: /^(Add|Replace) key$/ }));
}

// Opens the API key dialog from the sidebar footer: User, then Add API key.
async function openKeyDialog(): Promise<HTMLButtonElement> {
  const user = (await screen.findByRole("button", { name: "User" })) as HTMLButtonElement;
  fireEvent.click(user, { detail: 1 });
  fireEvent.click(screen.getByRole("menuitem", { name: "Add API key" }));
  return user;
}

// With no provider ready the chat opens with a banner; its button opens the dialog.
async function openKeyDialogFromBanner() {
  const banner = await screen.findByRole("region", { name: "No API key" });
  fireEvent.click(within(banner).getByRole("button", { name: "Add API key" }));
  return banner;
}

async function setupWithBedrockForm(apiClient: ReturnType<typeof createApiClient>) {
  const mounts = renderGate(apiClient);
  await openKeyDialogFromBanner();
  openRow("Amazon Bedrock");
  return mounts;
}

beforeAll(() => {
  // Some Node versions leave jsdom's window.localStorage undefined; the app
  // shell reads its sidebar width from it.
  if (!window.localStorage) {
    const values = new Map<string, string>();
    Object.defineProperty(window, "localStorage", {
      configurable: true,
      value: {
        getItem: (name: string) => values.get(name) ?? null,
        setItem: (name: string, value: string) => void values.set(name, String(value)),
        removeItem: (name: string) => void values.delete(name),
        clear: () => values.clear(),
      },
    });
  }
  // jsdom has no modal dialog support; open and close like the browser does.
  HTMLDialogElement.prototype.showModal = function showModal(this: HTMLDialogElement) {
    this.setAttribute("open", "");
  };
  // Browsers queue the close event instead of firing it during close().
  HTMLDialogElement.prototype.close = function close(this: HTMLDialogElement) {
    this.removeAttribute("open");
    setTimeout(() => this.dispatchEvent(new Event("close")), 0);
  };
});

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

// What the server sends for a refused key: the public code follows the text.
const REFUSED_OPENAI = "OpenAI rejected the key. Check that you copied the whole key and that it is still active.";
const REFUSED_OPENAI_WITH_CODE = `${REFUSED_OPENAI} Error: PROVIDER_AUTHENTICATION_FAILED`;

function countErrorWords(text: string | null | undefined): number {
  return (text ?? "").split("Error:").length - 1;
}

// One change made in the dialog: the requests it needs and how to make it.
interface KeyChange {
  name: string;
  before: ProviderStatus;
  // A fresh queue per test: the fake server consumes each response.
  responses: () => Record<string, Array<Response | Promise<Response>>>;
  act: () => void;
  confirmation: string;
}

const OPENAI_IN_FILE: ProviderStatus = {
  ...OPENAI_READY,
  key_store: { kind: "keychain", message: "New keys are saved in your computer's keychain.", keychain_available: true },
  providers: { ...SETUP.providers, openai: { configured: true, state: "working", source: "app store", stored_in: "file" } },
};
const OPENAI_IN_KEYCHAIN: ProviderStatus = {
  ...OPENAI_IN_FILE,
  providers: { ...OPENAI_IN_FILE.providers, openai: { ...OPENAI_IN_FILE.providers.openai, stored_in: "keychain" } },
};

const KEY_CHANGES: KeyChange[] = [
  {
    name: "save",
    before: SETUP,
    responses: () => ({ "POST /api/providers/openai": [json(200, OPENAI_IN_KEYCHAIN)] }),
    act: () => {
      openRow("OpenAI");
      fireEvent.change(keyInput("OpenAI"), { target: { value: `sk-${CANARY}-${"a".repeat(60)}` } });
      fireEvent.click(screen.getByRole("button", { name: "Check and save key" }));
    },
    confirmation: "OpenAI key saved in your computer's keychain.",
  },
  {
    name: "save to the protected file",
    before: SETUP,
    responses: () => ({ "POST /api/providers/openai": [json(200, OPENAI_IN_FILE)] }),
    act: () => {
      openRow("OpenAI");
      fireEvent.change(keyInput("OpenAI"), { target: { value: `sk-${CANARY}-${"a".repeat(60)}` } });
      fireEvent.click(screen.getByRole("button", { name: "Check and save key" }));
    },
    confirmation: "OpenAI key saved in a protected file.",
  },
  {
    name: "remove",
    before: OPENAI_IN_KEYCHAIN,
    responses: () => ({ "DELETE /api/providers/openai": [json(200, SETUP)] }),
    act: () => {
      fireEvent.click(within(row("OpenAI")).getByRole("button", { name: "Remove saved key" }));
      fireEvent.click(screen.getByRole("button", { name: "Yes, remove the key" }));
    },
    confirmation: "OpenAI key removed.",
  },
  {
    name: "move to keychain",
    before: OPENAI_IN_FILE,
    responses: () => ({ "POST /api/providers/openai/move-to-keychain": [json(200, OPENAI_IN_KEYCHAIN)] }),
    act: () => {
      fireEvent.click(within(row("OpenAI")).getByRole("button", { name: "Move to keychain" }));
    },
    confirmation: "OpenAI key moved to your computer's keychain.",
  },
];

// Opens the dialog the way the status allows: the banner when no key works.
async function openDialogFor(status: ProviderStatus) {
  if (status.setup_required) {
    await openKeyDialogFromBanner();
  } else {
    await openKeyDialog();
  }
}

describe("provider key screen", () => {
  it("opens the chat with a banner when no provider is ready; its dialog lists every provider", async () => {
    const { apiClient } = fakeServer({ "GET /api/providers/status": [json(200, SETUP)] });
    const mounts = await setupWithBedrockForm(apiClient);

    for (const name of ["OpenAI", "Anthropic", "OpenRouter", "Amazon Bedrock", "Compatible endpoint"]) {
      expect(row(name)).toBeInTheDocument();
    }
    expect(within(row("Compatible endpoint")).getByText(/config\/custom_models\.json/)).toBeInTheDocument();
    const input = keyInput();
    expect(input).toHaveAttribute("type", "password");
    expect(input).toHaveAttribute("autocomplete", "new-password");
    expect(input).toHaveAttribute("spellcheck", "false");
    expect(input).not.toHaveAttribute("maxlength");
    expect(input.form).toHaveAttribute("method", "post");
    expect(screen.getByLabelText("AWS region of the key")).toHaveValue("us-east-1");
    expect(input).toHaveAccessibleDescription(/saved in this app/);
    expect(document.body.textContent?.includes(".env")).toBe(false);
    expect(input).toHaveFocus();
    // The app itself is mounted at once: no full-page setup screen.
    expect(mounts).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("heading", { name: "Connect an AI provider" })).not.toBeInTheDocument();
    expect(screen.getByRole("region", { name: "No API key" })).toHaveTextContent(
      "No API key yet. Open User > Add API key to start.",
    );
  });

  it("shows and hides the typed key with a toggle button", async () => {
    const { apiClient } = fakeServer({ "GET /api/providers/status": [json(200, SETUP)] });
    await setupWithBedrockForm(apiClient);
    const toggle = screen.getByRole("button", { name: "Show key" });
    expect(toggle).toHaveAttribute("aria-pressed", "false");

    fireEvent.click(toggle);

    expect(keyInput()).toHaveAttribute("type", "text");
    expect(screen.getByRole("button", { name: "Hide key" })).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(screen.getByRole("button", { name: "Hide key" }));
    expect(keyInput()).toHaveAttribute("type", "password");
  });

  it("ties a missing-key error to the field and moves focus there without a request", async () => {
    const { apiClient, calls } = fakeServer({ "GET /api/providers/status": [json(200, SETUP)] });
    await setupWithBedrockForm(apiClient);
    act(() => screen.getByLabelText("AWS region of the key").focus());

    fireEvent.click(screen.getByRole("button", { name: "Check and save key" }));

    const input = keyInput();
    expect(input).toHaveAttribute("aria-invalid", "true");
    expect(input).toHaveAccessibleDescription(/Error: Paste your Amazon Bedrock API key\./);
    expect(input).toHaveFocus();
    expect(calls.map((call) => call.method)).toEqual(["GET"]);
  });

  it.each([
    ["a space", `${fakeKey(1200)} ${fakeKey(1000)}`],
    ["a control character", `${fakeKey(1200)}\u0007${fakeKey(1000)}`],
    ["more than 8192 characters", fakeKey(8193)],
  ])("rejects a key with %s before sending it", async (_label, value) => {
    const { apiClient, calls } = fakeServer({ "GET /api/providers/status": [json(200, SETUP)] });
    await setupWithBedrockForm(apiClient);
    fireEvent.change(keyInput(), { target: { value } });

    fireEvent.click(screen.getByRole("button", { name: "Check and save key" }));

    expect(keyInput()).toHaveAttribute("aria-invalid", "true");
    expect(calls.map((call) => call.method)).toEqual(["GET"]);
    expect(document.body.textContent?.includes(CANARY)).toBe(false);
  });

  it("sends a 2288-character key only in the POST body, then drops the banner", async () => {
    const key = fakeKey(2288);
    const { apiClient, calls } = fakeServer({
      "GET /api/providers/status": [json(200, SETUP)],
      "POST /api/providers/bedrock": [json(200, READY)],
    });
    const mounts = await setupWithBedrockForm(apiClient);
    fireEvent.change(keyInput(), { target: { value: key } });
    fireEvent.change(screen.getByLabelText("AWS region of the key"), {
      target: { value: "eu-west-1" },
    });

    fireEvent.click(screen.getByRole("button", { name: "Check and save key" }));

    await waitFor(() => expect(screen.queryByRole("region", { name: "No API key" })).not.toBeInTheDocument());
    expect(await screen.findByText("Model list version 1")).toBeInTheDocument();
    expect(mounts).toHaveBeenCalledTimes(1);
    const post = calls.find((call) => call.method === "POST");
    expect(post?.url).toBe("/api/providers/bedrock");
    const sentKeyMatches = JSON.parse(post?.body ?? "{}").api_key === key;
    expect(sentKeyMatches).toBe(true);
    expect(JSON.parse(post?.body ?? "{}").region).toBe("eu-west-1");
    const keyInAnyUrl = calls.some((call) => call.url.includes(CANARY));
    expect(keyInAnyUrl).toBe(false);
    expect(screen.getByRole("button", { name: "User" })).toBeInTheDocument();
  });

  it.each([
    ["OpenAI", "openai"],
    ["Anthropic", "anthropic"],
    ["OpenRouter", "openrouter"],
  ])("saves a %s key from its own row, with no region, to its own route", async (label, provider) => {
    const key = `sk-${CANARY}-${"a".repeat(120)}`;
    const { apiClient, calls } = fakeServer({
      "GET /api/providers/status": [json(200, SETUP)],
      [`POST /api/providers/${provider}`]: [json(200, OPENAI_READY)],
    });
    renderGate(apiClient);
    await openKeyDialogFromBanner();
    openRow(label);

    expect(screen.queryByLabelText("AWS region of the key")).not.toBeInTheDocument();
    expect(keyInput(label)).toHaveFocus();
    fireEvent.change(keyInput(label), { target: { value: `  "${key}" ` } });
    fireEvent.click(screen.getByRole("button", { name: "Check and save key" }));

    expect(await screen.findByRole("button", { name: "User" })).toBeInTheDocument();
    const post = calls.find((call) => call.method === "POST");
    expect(post?.url).toBe(`/api/providers/${provider}`);
    const body = JSON.parse(post?.body ?? "{}");
    expect(Object.keys(body)).toEqual(["api_key"]);
    expect(body.api_key === key).toBe(true);
  });

  it("shows a server error on the region field it names, without echoing the key", async () => {
    const { apiClient } = fakeServer({
      "GET /api/providers/status": [json(200, SETUP)],
      "POST /api/providers/bedrock": [
        json(400, {
          detail: {
            code: "NO_MODELS",
            field: "region",
            message: "No supported native Converse/tool models were discovered in this region.",
          },
        }),
      ],
    });
    await setupWithBedrockForm(apiClient);
    fireEvent.change(keyInput(), { target: { value: fakeKey(2288) } });

    fireEvent.click(screen.getByRole("button", { name: "Check and save key" }));

    const region = screen.getByLabelText("AWS region of the key");
    await waitFor(() => expect(region).toHaveAttribute("aria-invalid", "true"));
    expect(region).toHaveAccessibleDescription(/Error: No supported native Converse\/tool models/);
    expect(region).toHaveFocus();
    expect(document.body.textContent?.includes(CANARY)).toBe(false);
    expect(screen.getByRole("dialog", { name: "API keys" })).toHaveAttribute("open");
    expect(keyInput()).toHaveValue("");
    expect(region).toHaveValue("us-east-1");
  });

  it("replaces a key from the sidebar menu, keeps the app mounted and reloads only the model list", async () => {
    const { apiClient, calls } = fakeServer({
      "GET /api/providers/status": [json(200, READY)],
      "POST /api/providers/bedrock": [json(200, READY)],
    });
    const mounts = renderGate(apiClient);
    fireEvent.change(await screen.findByLabelText("Draft"), { target: { value: "my unsent question" } });
    const trigger = await openKeyDialog();

    const dialog = screen.getByRole("dialog", { name: "API keys" });
    expect(dialog).toHaveAttribute("open");
    expect(dialog.contains(document.activeElement)).toBe(true);
    expect(within(row("Amazon Bedrock")).getByText(/Saved in this app\. Works\. Region us-east-1\./)).toBeInTheDocument();
    openRow("Amazon Bedrock");
    expect(dialog).toHaveTextContent("A key is saved for us-east-1 and works.");
    expect(keyInput()).toHaveFocus();
    fireEvent.change(keyInput(), { target: { value: fakeKey(2400) } });
    fireEvent.click(screen.getByRole("button", { name: "Check and save key" }));

    expect(await screen.findByText("Model list version 1")).toBeInTheDocument();
    await waitFor(() => expect(trigger).toHaveFocus());
    expect(mounts).toHaveBeenCalledTimes(1);
    expect(screen.getByLabelText("Draft")).toHaveValue("my unsent question");
    expect(dialog).not.toHaveAttribute("open");
    expect(screen.queryByLabelText("Amazon Bedrock API key")).not.toBeInTheDocument();
    expect(calls.filter((call) => call.method === "POST")).toHaveLength(1);
  });

  it("returns focus to the User button when Esc closes the dialog, and drops the typed key", async () => {
    const { apiClient } = fakeServer({ "GET /api/providers/status": [json(200, READY)] });
    renderGate(apiClient);
    const trigger = await openKeyDialog();
    openRow("Amazon Bedrock");
    fireEvent.change(keyInput(), { target: { value: fakeKey(2288) } });

    act(() => (screen.getByRole("dialog", { name: "API keys" }) as HTMLDialogElement).close());

    await waitFor(() => expect(trigger).toHaveFocus());
    expect(screen.queryByLabelText("Amazon Bedrock API key")).not.toBeInTheDocument();
  });

  it.each([
    ["error", json(400, { detail: { code: "PROVIDER_AUTHENTICATION_FAILED", field: "api_key", message: "Amazon Bedrock rejected the key." } }), "alert", "Error: Amazon Bedrock rejected the key."],
    ["success", json(200, READY), "status", "Amazon Bedrock key saved."],
  ])("still reports the %s of a save that finishes after Esc closed the dialog", async (_label, answer, role, text) => {
    const pending = deferred();
    const { apiClient } = fakeServer({
      "GET /api/providers/status": [json(200, READY)],
      "POST /api/providers/bedrock": [pending.promise],
    });
    renderGate(apiClient);
    await openKeyDialog();
    openRow("Amazon Bedrock");
    fireEvent.change(keyInput(), { target: { value: fakeKey(2288) } });
    fireEvent.click(screen.getByRole("button", { name: "Check and save key" }));
    act(() => (screen.getByRole("dialog", { name: "API keys" }) as HTMLDialogElement).close());
    await waitFor(() => expect(screen.queryByLabelText("Amazon Bedrock API key")).not.toBeInTheDocument());

    await act(async () => pending.resolve(answer));

    expect(await screen.findByRole(role)).toHaveTextContent(text);
    expect(document.body.textContent?.includes(CANARY)).toBe(false);
  });

  it.each(KEY_CHANGES.map((change) => [change.name, change] as const))(
    "confirms a %s in a notice that outlives the dialog, with no key in it",
    async (_name, change) => {
      const { apiClient } = fakeServer({ "GET /api/providers/status": [json(200, change.before)], ...change.responses() });
      renderGate(apiClient);
      await openDialogFor(change.before);

      change.act();

      // The form's own progress line is a status too; wait for the notice.
      const notice = await screen.findByText(change.confirmation);
      expect(notice).toHaveAttribute("role", "status");
      expect(notice.closest("[aria-live='polite']")).not.toBeNull();
      await waitFor(() => expect(document.querySelector("dialog")).not.toHaveAttribute("open"));
      expect(notice.closest("dialog")).toBeNull();
      expect(document.body.textContent?.includes(CANARY)).toBe(false);
      fireEvent.click(screen.getByRole("button", { name: "Dismiss" }));
      expect(screen.queryByText(change.confirmation)).not.toBeInTheDocument();
    },
  );

  it("hides the change notice by itself after about six seconds", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const change = KEY_CHANGES[0];
    const { apiClient } = fakeServer({ "GET /api/providers/status": [json(200, change.before)], ...change.responses() });
    renderGate(apiClient);
    await openDialogFor(change.before);
    change.act();
    expect(await screen.findByText(change.confirmation)).toHaveAttribute("role", "status");

    act(() => void vi.advanceTimersByTime(5000));
    expect(screen.getByText(change.confirmation)).toBeInTheDocument();
    act(() => void vi.advanceTimersByTime(1500));

    expect(screen.queryByText(change.confirmation)).not.toBeInTheDocument();
  });

  it("closes an open key form with Cancel, drops the typed key and returns focus to the row button", async () => {
    const { apiClient, calls } = fakeServer({ "GET /api/providers/status": [json(200, SETUP)] });
    renderGate(apiClient);
    await openKeyDialogFromBanner();
    openRow("OpenAI");
    const toggle = within(row("OpenAI")).getByRole("button", { expanded: true });
    expect(toggle).toHaveTextContent("Close form");
    fireEvent.change(keyInput("OpenAI"), { target: { value: `sk-${CANARY}-${"a".repeat(60)}` } });

    fireEvent.click(within(row("OpenAI")).getByRole("button", { name: "Cancel" }));

    expect(screen.queryByLabelText("OpenAI API key")).not.toBeInTheDocument();
    expect(toggle).toHaveTextContent("Add key");
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(toggle).toHaveFocus();
    expect(screen.getByRole("dialog", { name: "API keys" })).toHaveAttribute("open");
    openRow("OpenAI");
    expect(keyInput("OpenAI")).toHaveValue("");
    expect(calls.map((call) => call.method)).toEqual(["GET"]);
  });

  it.each([
    ["the key field", "api_key"],
    ["the form", null],
  ])("shows a refused key on %s with one Error: word", async (_where, field) => {
    const { apiClient } = fakeServer({
      "GET /api/providers/status": [json(200, SETUP)],
      "POST /api/providers/openai": [
        json(400, { detail: { code: "PROVIDER_AUTHENTICATION_FAILED", field, message: REFUSED_OPENAI_WITH_CODE } }),
      ],
    });
    renderGate(apiClient);
    await openKeyDialogFromBanner();
    openRow("OpenAI");
    fireEvent.change(keyInput("OpenAI"), { target: { value: `sk-${CANARY}-${"a".repeat(60)}` } });

    fireEvent.click(screen.getByRole("button", { name: "Check and save key" }));

    const shown = await within(row("OpenAI")).findByText(new RegExp(REFUSED_OPENAI.replace(/\./g, "\\.")));
    expect(shown).toHaveTextContent(`Error: ${REFUSED_OPENAI}`);
    expect(countErrorWords(row("OpenAI").textContent)).toBe(1);
  });

  it("shows a refused row change with one Error: word", async () => {
    const { apiClient } = fakeServer({
      "GET /api/providers/status": [json(200, OPENAI_IN_FILE)],
      "POST /api/providers/openai/move-to-keychain": [
        json(500, { detail: { code: "MOVE_FAILED", field: null, message: "The OpenAI key could not be moved. Error: MOVE_FAILED" } }),
      ],
    });
    renderGate(apiClient);
    await openKeyDialog();

    fireEvent.click(within(row("OpenAI")).getByRole("button", { name: "Move to keychain" }));

    expect(await within(row("OpenAI")).findByRole("alert")).toHaveTextContent("Error: The OpenAI key could not be moved.");
    expect(countErrorWords(row("OpenAI").textContent)).toBe(1);
  });

  it("puts the progress line beside the save button, not in a row of its own", async () => {
    const { apiClient } = fakeServer({
      "GET /api/providers/status": [json(200, SETUP)],
      "POST /api/providers/openai": [
        json(400, { detail: { code: "PROVIDER_AUTHENTICATION_FAILED", field: null, message: REFUSED_OPENAI_WITH_CODE } }),
      ],
    });
    renderGate(apiClient);
    await openKeyDialogFromBanner();
    openRow("OpenAI");
    fireEvent.change(keyInput("OpenAI"), { target: { value: `sk-${CANARY}-${"a".repeat(60)}` } });
    fireEvent.click(screen.getByRole("button", { name: "Check and save key" }));
    await within(row("OpenAI")).findByRole("alert");

    const progress = within(row("OpenAI")).getByRole("status");
    const save = screen.getByRole("button", { name: "Check and save key" });
    // An empty grid row of the form would leave a gap above the button.
    expect(progress).toBeEmptyDOMElement();
    expect(progress.parentElement).toBe(save.parentElement);
  });

  it("keeps the key out of browser storage, history and the URL", async () => {
    const setItem = vi.spyOn(window.localStorage, "setItem");
    const pushState = vi.spyOn(window.history, "pushState");
    const replaceState = vi.spyOn(window.history, "replaceState");
    const { apiClient } = fakeServer({
      "GET /api/providers/status": [json(200, SETUP)],
      "POST /api/providers/bedrock": [json(400, { detail: { code: "VERIFY_FAILED", field: "api_key", message: "Amazon Bedrock verification failed." } }), json(200, READY)],
    });
    await setupWithBedrockForm(apiClient);
    for (let attempt = 0; attempt < 2; attempt += 1) {
      fireEvent.change(keyInput(), { target: { value: fakeKey(2288) } });
      fireEvent.click(screen.getByRole("button", { name: "Check and save key" }));
      if (attempt === 0) {
        await waitFor(() => expect(keyInput()).toHaveValue(""));
      }
    }

    expect(await screen.findByRole("button", { name: "User" })).toBeInTheDocument();
    // The app shell stores only its sidebar width.
    expect(setItem.mock.calls.every(([name]) => name === "report-agent.sidebar-width")).toBe(true);
    expect(setItem.mock.calls.some(([, value]) => String(value).includes(CANARY))).toBe(false);
    expect(pushState).not.toHaveBeenCalled();
    expect(replaceState).not.toHaveBeenCalled();
    expect(window.location.href.includes(CANARY)).toBe(false);
  });

  it("removes the key after a confirmation, keeps the chat with a banner, and the dialog opens again", async () => {
    const { apiClient, calls } = fakeServer({
      "GET /api/providers/status": [json(200, READY)],
      "DELETE /api/providers/bedrock": [json(200, SETUP)],
      "POST /api/providers/bedrock": [json(200, READY)],
    });
    const mounts = renderGate(apiClient);
    fireEvent.change(await screen.findByLabelText("Draft"), { target: { value: "my unsent question" } });
    await openKeyDialog();

    fireEvent.click(within(row("Amazon Bedrock")).getByRole("button", { name: "Remove saved key" }));
    expect(screen.getByRole("group")).toHaveTextContent(
      "If no other provider works, sending stays off until you add a key; your draft is kept.",
    );
    expect(screen.getByRole("button", { name: "Keep the key" })).toHaveFocus();
    expect(calls.some((call) => call.method === "DELETE")).toBe(false);
    fireEvent.click(screen.getByRole("button", { name: "Yes, remove the key" }));

    expect(await screen.findByRole("region", { name: "No API key" })).toBeInTheDocument();
    // The dialog has finished closing (focus is back on User) before it reopens.
    await waitFor(() => expect(screen.getByRole("button", { name: "User" })).toHaveFocus());
    expect(calls.filter((call) => call.method === "DELETE")).toHaveLength(1);
    expect(screen.getByLabelText("Draft")).toHaveValue("my unsent question");
    expect(mounts).toHaveBeenCalledTimes(1);

    await openKeyDialogFromBanner();
    openRow("Amazon Bedrock");
    fireEvent.change(keyInput(), { target: { value: fakeKey(2288) } });
    fireEvent.click(screen.getByRole("button", { name: "Check and save key" }));
    await waitFor(() => expect(screen.queryByRole("region", { name: "No API key" })).not.toBeInTheDocument());
    await waitFor(() => expect(screen.getByRole("button", { name: "User" })).toHaveFocus());
    await openKeyDialog();
    await new Promise((resolve) => setTimeout(resolve, 10));

    expect(screen.getByRole("dialog", { name: "API keys" })).toHaveAttribute("open");
    expect(row("Amazon Bedrock")).toBeInTheDocument();
  });

  it("shows a key from the shell or config/app.env as read-only, with no save or remove", async () => {
    const readOnly: ProviderStatus = {
      ...OPENAI_READY,
      providers: { ...SETUP.providers, openai: { configured: true, state: "working", source: "environment" } },
      compatible: { source: "environment", endpoints: [{ id: "vllm", label: "Local vLLM", enabled: true, state: "working" }], hint: null },
    };
    const { apiClient } = fakeServer({ "GET /api/providers/status": [json(200, readOnly)] });
    renderGate(apiClient);
    await openKeyDialog();

    const openai = row("OpenAI");
    expect(openai).toHaveTextContent("Set in the environment, read-only. Works.");
    expect(openai).toHaveTextContent("your shell or the shared config file");
    // Storage stays store-neutral: no file name in what the user reads.
    expect(document.body.textContent?.includes(".env")).toBe(false);
    expect(within(openai).queryByRole("button")).not.toBeInTheDocument();
    expect(within(row("Compatible endpoint")).queryByRole("button")).not.toBeInTheDocument();
    expect(within(row("Anthropic")).getByRole("button", { name: "Add key" })).toBeInTheDocument();
  });

  it("says where keys are kept, for the keychain and for the protected file", async () => {
    const inKeychain: ProviderStatus = {
      ...OPENAI_READY,
      key_store: { kind: "keychain", message: "New keys are saved in your computer's keychain.", keychain_available: true },
      providers: { ...SETUP.providers, openai: { configured: true, state: "working", source: "app store", stored_in: "keychain" } },
    };
    const inFile: ProviderStatus = {
      ...OPENAI_READY,
      key_store: {
        kind: "file",
        message: "New keys are saved in a protected file (mode 600) because no keychain is available.",
        keychain_available: false,
      },
      providers: { ...SETUP.providers, openai: { configured: true, state: "working", source: "app store", stored_in: "file" } },
    };
    const { apiClient } = fakeServer({ "GET /api/providers/status": [json(200, inKeychain)] });
    renderGate(apiClient);
    await openKeyDialog();

    expect(row("OpenAI")).toHaveTextContent("Saved in your computer's keychain. Works.");
    expect(screen.getByText("New keys are saved in your computer's keychain.")).toBeInTheDocument();
    expect(within(row("OpenAI")).queryByRole("button", { name: "Move to keychain" })).not.toBeInTheDocument();
    cleanup();

    renderGate(fakeServer({ "GET /api/providers/status": [json(200, inFile)] }).apiClient);
    await openKeyDialog();

    expect(row("OpenAI")).toHaveTextContent("Saved in a protected file. Works.");
    expect(screen.getByText(/because no keychain is available/)).toBeInTheDocument();
    expect(screen.queryByText(/may remain in your computer's keychain/)).not.toBeInTheDocument();
    cleanup();

    const staleCopy: ProviderStatus = {
      ...inFile,
      key_store: {
        ...inFile.key_store!,
        notice: "An older copy of a key may remain in your computer's keychain. The app ignores it and uses the key saved here.",
      },
    };
    renderGate(fakeServer({ "GET /api/providers/status": [json(200, staleCopy)] }).apiClient);
    await openKeyDialog();

    expect(
      screen.getByText(/because no keychain is available\. An older copy of a key may remain in your computer's keychain\. The app ignores it/),
    ).toBeInTheDocument();
    // No keychain to move to: no Move button.
    expect(within(row("OpenAI")).queryByRole("button", { name: "Move to keychain" })).not.toBeInTheDocument();
    expect(document.body.textContent?.includes(".env")).toBe(false);
  });

  it("moves a key from the protected file to the keychain with an empty JSON body", async () => {
    const inFile: ProviderStatus = {
      ...OPENAI_READY,
      key_store: { kind: "keychain", message: "New keys are saved in your computer's keychain.", keychain_available: true },
      providers: { ...SETUP.providers, openai: { configured: true, state: "working", source: "app store", stored_in: "file" } },
    };
    const moved: ProviderStatus = {
      ...inFile,
      providers: { ...inFile.providers, openai: { ...inFile.providers.openai, stored_in: "keychain" } },
    };
    const { apiClient, calls } = fakeServer({
      "GET /api/providers/status": [json(200, inFile)],
      "POST /api/providers/openai/move-to-keychain": [json(200, moved)],
    });
    renderGate(apiClient);
    await openKeyDialog();
    expect(row("OpenAI")).toHaveTextContent("Saved in a protected file. Works.");
    // Only the row whose key sits in the file offers the move.
    expect(within(row("Anthropic")).queryByRole("button", { name: "Move to keychain" })).not.toBeInTheDocument();

    fireEvent.click(within(row("OpenAI")).getByRole("button", { name: "Move to keychain" }));

    await waitFor(() => expect(calls.filter((call) => call.method === "POST")).toHaveLength(1));
    const post = calls.find((call) => call.method === "POST");
    expect(post?.url).toBe("/api/providers/openai/move-to-keychain");
    expect(post?.body).toBe("{}");
    await openKeyDialog();
    expect(await within(row("OpenAI")).findByText(/Saved in your computer's keychain\. Works\./)).toBeInTheDocument();
    expect(within(row("OpenAI")).queryByRole("button", { name: "Move to keychain" })).not.toBeInTheDocument();
  });

  it("shows a failed move in the row and keeps the key where it was", async () => {
    const inFile: ProviderStatus = {
      ...READY,
      key_store: { kind: "keychain", message: "New keys are saved in your computer's keychain.", keychain_available: true },
      bedrock: { ...READY.bedrock, stored_in: "file" },
    };
    const { apiClient } = fakeServer({
      "GET /api/providers/status": [json(200, inFile)],
      "POST /api/providers/bedrock/move-to-keychain": [
        json(500, {
          detail: {
            code: "MOVE_FAILED",
            field: null,
            message: "The Amazon Bedrock key could not be moved to the keychain. It is still saved in the protected file and in use.",
          },
        }),
      ],
    });
    renderGate(apiClient);
    await openKeyDialog();

    fireEvent.click(within(row("Amazon Bedrock")).getByRole("button", { name: "Move to keychain" }));

    expect(await within(row("Amazon Bedrock")).findByRole("alert")).toHaveTextContent(
      "Error: The Amazon Bedrock key could not be moved to the keychain. It is still saved in the protected file and in use.",
    );
    expect(row("Amazon Bedrock")).toHaveTextContent("Saved in a protected file. Works.");
  });

  it("enables a registered compatible endpoint by its id and shows a refused change in its row", async () => {
    const withEndpoint: ProviderStatus = {
      ...OPENAI_READY,
      compatible: { source: "none", endpoints: [{ id: "vllm", label: "Local vLLM", enabled: false, state: "not_set" }], hint: null },
    };
    const { apiClient, calls } = fakeServer({
      "GET /api/providers/status": [json(200, withEndpoint)],
      "POST /api/providers/compatible/enable": [
        json(400, { detail: { code: "PROVIDER_CONNECTION_FAILED", field: null, message: "The compatible endpoint could not be reached." } }),
        json(200, { ...withEndpoint, compatible: { ...withEndpoint.compatible, endpoints: [{ id: "vllm", label: "Local vLLM", enabled: true, state: "working" }] } }),
      ],
    });
    renderGate(apiClient);
    await openKeyDialog();
    const endpoints = row("Compatible endpoint");
    expect(endpoints).toHaveTextContent("Local vLLM (vllm)Not enabled");

    fireEvent.click(within(endpoints).getByRole("button", { name: "Enable Local vLLM" }));

    expect(await within(endpoints).findByRole("alert")).toHaveTextContent("Error: The compatible endpoint could not be reached.");
    fireEvent.click(within(endpoints).getByRole("button", { name: "Enable Local vLLM" }));
    expect(await screen.findByText("Model list version 1")).toBeInTheDocument();
    const posts = calls.filter((call) => call.method === "POST");
    expect(posts.map((call) => JSON.parse(call.body))).toEqual([{ endpoint_id: "vllm" }, { endpoint_id: "vllm" }]);
  });

  it.each([
    ["the app is ready", false],
    ["setup is needed", true],
  ])("shows a restart line, never a crash, when an older server sends no provider lists and %s", async (_label, setupRequired) => {
    // The status an older server sends: Bedrock only.
    const older = {
      setup_required: setupRequired,
      web_setup_available: true,
      bedrock: { configured: !setupRequired, region: "us-east-1", state: setupRequired ? "not_set" : "working" },
    };
    const { apiClient } = fakeServer({ "GET /api/providers/status": [json(200, older)] });
    renderGate(apiClient);
    fireEvent.change(await screen.findByLabelText("Draft"), { target: { value: "my unsent question" } });
    if (setupRequired) {
      await openKeyDialogFromBanner();
    } else {
      await openKeyDialog();
    }

    // Exactly the restart line: the error boundary's fallback is a different text.
    expect(await screen.findByRole("alert")).toHaveTextContent(/^Restart the app to use the key menu\.$/);
    expect(screen.queryByRole("region", { name: "OpenAI" })).not.toBeInTheDocument();
    expect(screen.getByLabelText("Draft")).toHaveValue("my unsent question");
  });

  it("keeps the chat mounted when the key menu fails to render", async () => {
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    // Lists present but the endpoint list missing: its row throws on render.
    const broken = { ...READY, compatible: { source: "none", hint: null } };
    const { apiClient } = fakeServer({ "GET /api/providers/status": [json(200, broken)] });
    renderGate(apiClient);
    fireEvent.change(await screen.findByLabelText("Draft"), { target: { value: "my unsent question" } });

    await openKeyDialog();

    expect(await screen.findByRole("alert")).toHaveTextContent("The key menu could not be shown.");
    expect(screen.getByLabelText("Draft")).toHaveValue("my unsent question");
    expect(screen.getByRole("button", { name: "User" })).toBeInTheDocument();
  });

  it("locks the Bedrock region to the one set in the environment and sends that region", async () => {
    const locked: ProviderStatus = {
      ...SETUP,
      bedrock: { configured: false, region: "eu-west-1", state: "not_set", source: "none", region_source: "environment" },
    };
    const { apiClient, calls } = fakeServer({
      "GET /api/providers/status": [json(200, locked)],
      "POST /api/providers/bedrock": [json(200, READY)],
    });
    await setupWithBedrockForm(apiClient);
    const region = screen.getByLabelText("AWS region of the key");

    expect(region).toBeDisabled();
    expect(region).toHaveValue("eu-west-1");
    expect(region).toHaveAccessibleDescription(/The region is set in the environment, so the key is checked for eu-west-1\./);
    fireEvent.change(keyInput(), { target: { value: fakeKey(2288) } });
    fireEvent.click(screen.getByRole("button", { name: "Check and save key" }));

    expect(await screen.findByRole("button", { name: "User" })).toBeInTheDocument();
    expect(JSON.parse(calls.find((call) => call.method === "POST")?.body ?? "{}").region).toBe("eu-west-1");
  });

  it("explains container setup and shows status only", async () => {
    const { apiClient } = fakeServer({
      "GET /api/providers/status": [json(200, { ...SETUP, web_setup_available: false })],
    });
    renderGate(apiClient);
    await openKeyDialogFromBanner();

    expect(await screen.findByText(/reads provider keys from the environment it runs in/)).toBeInTheDocument();
    expect(screen.getByText(/BEDROCK_API_KEY and BEDROCK_REGION/)).toBeInTheDocument();
    expect(within(row("OpenAI")).queryByRole("button")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Amazon Bedrock API key")).not.toBeInTheDocument();
  });
});

describe("sidebar", () => {
  function renderShell(footer?: React.ReactNode) {
    render(
      <AppShell
        conversation={<p>Conversation</p>}
        input={<p>Input</p>}
        sidebar={<p>Saved conversations</p>}
        sidebarFooter={footer}
      />,
    );
    return screen.getByRole("button", { name: "Sidebar" });
  }

  it("opens and closes with a burger disclosure button that stays visible", () => {
    const burger = renderShell(<button type="button">Footer action</button>);
    const controlled = (burger.getAttribute("aria-controls") ?? "").split(" ");
    expect(burger).toHaveAttribute("aria-expanded", "true");
    expect(burger.querySelector("svg")).toHaveAttribute("aria-hidden", "true");
    expect(burger).not.toHaveTextContent(/<<|>>/);
    expect(controlled).toHaveLength(2);
    expect(controlled.every((id) => document.getElementById(id))).toBe(true);

    fireEvent.click(burger);

    expect(burger).toHaveAttribute("aria-expanded", "false");
    expect(burger).toBeVisible();
    expect(screen.getByText("Saved conversations")).not.toBeVisible();
    expect(screen.getByRole("button", { name: "Footer action", hidden: true })).not.toBeVisible();
    fireEvent.click(burger);
    expect(burger).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText("Saved conversations")).toBeVisible();
  });

  it("puts the User menu in the sidebar footer with Add API key, opened by keyboard", async () => {
    const { apiClient } = fakeServer({ "GET /api/providers/status": [json(200, READY)] });
    renderGate(apiClient);
    const user = await screen.findByRole("button", { name: "User" });

    expect(user.closest(".report-sidebar-footer")).not.toBeNull();
    expect(user).toHaveAttribute("aria-haspopup", "menu");
    expect(user).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();

    act(() => user.focus());
    fireEvent.keyDown(user, { key: "ArrowDown" });

    const menu = screen.getByRole("menu", { name: "User" });
    const item = within(menu).getByRole("menuitem", { name: "Add API key" });
    expect(user).toHaveAttribute("aria-expanded", "true");
    expect(user).toHaveAttribute("aria-controls", menu.id);
    expect(item).toHaveFocus();
    fireEvent.keyDown(item, { key: "ArrowDown" });
    expect(item).toHaveFocus();
    fireEvent.keyDown(item, { key: "ArrowUp" });
    expect(item).toHaveFocus();
    fireEvent.keyDown(item, { key: "Escape" });
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
    expect(user).toHaveFocus();
    expect(user).toHaveAttribute("aria-expanded", "false");

    fireEvent.keyDown(user, { key: "ArrowUp" });
    expect(screen.getByRole("menuitem", { name: "Add API key" })).toHaveFocus();
    fireEvent.keyDown(screen.getByRole("menuitem", { name: "Add API key" }), { key: "Enter" });
    fireEvent.click(screen.getByRole("menuitem", { name: "Add API key" }));
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
    expect(screen.getByRole("dialog", { name: "API keys" })).toHaveAttribute("open");
  });

  it("opens the User menu on click without moving focus, and closes it on a click outside", async () => {
    const { apiClient } = fakeServer({ "GET /api/providers/status": [json(200, READY)] });
    renderGate(apiClient);
    const user = await screen.findByRole("button", { name: "User" });

    act(() => user.focus());
    fireEvent.click(user, { detail: 1 });
    expect(screen.getByRole("menu")).toBeInTheDocument();
    expect(user).toHaveFocus();

    fireEvent.pointerDown(screen.getByLabelText("Draft"));

    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
    expect(user).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(user, { detail: 1 });
    fireEvent.click(user, { detail: 1 });
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
  });
});

describe("chat with no provider ready", () => {
  // What the server sends for /api/runtime/options before any key works.
  const NO_MODELS = {
    defaults: {
      model_name: "",
      temperature: 0,
      top_p: 1,
      max_steps: 4,
      timeout_seconds: null,
      db_rag_embedding_model: "OpenAI/text-embedding-3-large",
      db_rag_reranker_model: "disabled",
    },
    models: [] as unknown[],
    capabilities: {},
    embedding_startup_status: {
      profile_id: "openai",
      profile_label: "OpenAI",
      provider: "openai",
      index_compatibility: "compatible",
      available: true,
      retrieval_mode: "semantic",
      reason_code: null,
      message: "",
      compatible_study_ids: [],
      incompatible_study_ids: [],
    },
  };
  const MODEL = {
    id: "gpt-5.6-terra",
    label: "gpt-5.6-terra (Medium)",
    provider: "openai",
    provider_label: "OpenAI",
    supports_sampling_controls: false,
    summary: "",
    initial_output_tokens: 8192,
    automatic_output_token_ceiling: 16384,
    user_output_token_increment: 8192,
    absolute_output_token_ceiling: 24576,
    request_timeout_seconds: 120,
    workflow_timeout_seconds: 600,
    automatic_output_cost: null,
    incremental_output_cost: null,
  };
  const WITH_MODEL = { ...NO_MODELS, defaults: { ...NO_MODELS.defaults, model_name: MODEL.id }, models: [MODEL] };

  function renderRealApp(responses: Record<string, Array<Response | Promise<Response>>>) {
    const server = fakeServer({ "GET /api/conversations": [json(200, { items: [] })], ...responses });
    render(
      <ProviderGate
        apiClient={server.apiClient}
        renderApp={(footer, version, notice) => (
          <App apiClient={server.apiClient} providerNotice={notice} providerVersion={version} sidebarFooter={footer} />
        )}
      />,
    );
    return server.calls;
  }

  it("opens the real chat with the banner, keeps Send off, and a saved key turns Send on without a reload", async () => {
    const calls = renderRealApp({
      "GET /api/providers/status": [json(200, SETUP)],
      "GET /api/runtime/options": [json(200, NO_MODELS), json(200, WITH_MODEL)],
      "POST /api/providers/openai": [json(200, OPENAI_READY)],
    });
    const banner = await screen.findByRole("region", { name: "No API key" });
    const input = screen.getByRole("textbox", { name: "Ask a question about your dataset!" });

    expect(banner).toHaveTextContent("No API key yet. Open User > Add API key to start.");
    expect(screen.getByRole("button", { name: "Sidebar" })).toHaveAttribute("aria-expanded", "true");
    await waitFor(() => expect(screen.getByText("Sending is off until an API key is added.")).toBeInTheDocument());
    fireEvent.change(input, { target: { value: "my unsent question" } });
    const send = screen.getByRole("button", { name: "Send" });
    expect(send).toBeDisabled();
    fireEvent.submit((input as HTMLTextAreaElement).form as HTMLFormElement);
    // Nothing that needs a model reached the server.
    expect(calls.some((call) => call.method === "POST")).toBe(false);

    fireEvent.click(screen.getByRole("button", { name: "User" }), { detail: 1 });
    fireEvent.click(screen.getByRole("menuitem", { name: "Add API key" }));
    expect(screen.getByRole("dialog", { name: "API keys" })).toHaveAttribute("open");
    openRow("OpenAI");
    fireEvent.change(keyInput("OpenAI"), { target: { value: `sk-${CANARY}-${"a".repeat(60)}` } });
    fireEvent.click(screen.getByRole("button", { name: "Check and save key" }));

    await waitFor(() => expect(screen.getByRole("button", { name: "Send" })).toBeEnabled());
    expect(screen.queryByRole("region", { name: "No API key" })).not.toBeInTheDocument();
    expect(screen.queryByText("Sending is off until an API key is added.")).not.toBeInTheDocument();
    expect(input).toHaveValue("my unsent question");
    expect(calls.filter((call) => call.url === "/api/runtime/options")).toHaveLength(2);
    expect(calls.some((call) => call.url === "/api/threads")).toBe(false);
  });

  it("returns focus to the banner button when the dialog it opened is closed", async () => {
    renderRealApp({
      "GET /api/providers/status": [json(200, SETUP)],
      "GET /api/runtime/options": [json(200, NO_MODELS)],
    });
    const button = within(await screen.findByRole("region", { name: "No API key" })).getByRole("button", {
      name: "Add API key",
    });

    fireEvent.click(button);
    act(() => (screen.getByRole("dialog", { name: "API keys" }) as HTMLDialogElement).close());

    await waitFor(() => expect(button).toHaveFocus());
  });
});
