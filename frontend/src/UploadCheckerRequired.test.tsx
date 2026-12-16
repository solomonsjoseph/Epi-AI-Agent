import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import App, { AppForTesting } from "./App";
import { afterEach, describe, expect, it, vi } from "vitest";
import AttachmentComposer from "./AttachmentComposer";
import { createApiClient, getUploadPlug, isUploadPlugUnconfigured } from "./apiClient";
import type { AttachmentManifestSummary } from "./types";

const MESSAGE = "Uploads are disabled until the upload checker is configured";

function renderComposer(props: {
  checkerRequired?: boolean;
  attachDisabled?: boolean;
  checkerOff?: boolean;
  staged?: AttachmentManifestSummary[];
  onOpenChecker?: () => void;
}) {
  return render(
    <AttachmentComposer
      action={null}
      attachDisabled={props.attachDisabled}
      checkerOff={props.checkerOff}
      checkerRequired={props.checkerRequired}
      disabled={false}
      errors={[]}
      isUploading={false}
      onDismissError={vi.fn()}
      onFilesSelected={vi.fn()}
      onOpenChecker={props.onOpenChecker}
      onRemove={vi.fn(async () => undefined)}
      staged={props.staged ?? []}
    />,
  );
}

describe("The paperclip", () => {
  afterEach(() => vi.restoreAllMocks());

  it("with no checker configured, opens the plain file picker as before", () => {
    const picker = vi.spyOn(HTMLInputElement.prototype, "click").mockImplementation(() => undefined);
    renderComposer({ checkerOff: true });
    const input = screen.getByTestId("attachment-file-input") as HTMLInputElement;
    expect(input.accept).toBe(".csv,.tsv,.xls,.xlsx,.json,.xml,.pdf,.docx,.txt,.md,.png,.jpg,.jpeg");
    expect(input.multiple).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Attach files" }));
    expect(picker).toHaveBeenCalledTimes(1);
  });

  it("with the checker on, opens the checker window first and no file picker", () => {
    const picker = vi.spyOn(HTMLInputElement.prototype, "click").mockImplementation(() => undefined);
    const onOpenChecker = vi.fn();
    renderComposer({ onOpenChecker });
    fireEvent.click(screen.getByRole("button", { name: "Attach a study ZIP" }));
    expect(onOpenChecker).toHaveBeenCalledTimes(1);
    expect(picker).not.toHaveBeenCalled();
  });
});

// The whole app with a stub server: only the routes the paperclip needs answer.
const SETTINGS = {
  model_name: "m", temperature: null, top_p: null, max_steps: null, timeout_seconds: null,
  db_rag_embedding_model: "e", db_rag_reranker_model: "r",
};
const AVAILABLE = { status: "available", message: "" };
const OPTIONS = {
  defaults: SETTINGS,
  models: [{
    id: "m", label: "M", provider: "openai", provider_label: "OpenAI", supports_sampling_controls: false, summary: "",
    initial_output_tokens: 1, automatic_output_token_ceiling: 1, user_output_token_increment: 1,
    absolute_output_token_ceiling: 1, request_timeout_seconds: 1, workflow_timeout_seconds: 1,
    automatic_output_cost: null, incremental_output_cost: null,
  }],
  capabilities: { publication_knowledge: AVAILABLE, db_rag_dataset: AVAILABLE, python_execution: AVAILABLE },
  embedding_startup_status: {
    profile_id: "p", profile_label: "P", provider: "x", index_compatibility: "ok", available: true,
    retrieval_mode: "hybrid_vector_lexical", reason_code: null, message: "", compatible_study_ids: [], incompatible_study_ids: [],
  },
};
const PLUG_INFO = {
  origin: "http://127.0.0.1:8090",
  contract: "6",
  caps: { max_files: 10, max_file_bytes: 1, max_total_bytes: 1, max_table_rows: 1, max_table_columns: 1, max_table_cells: 1 },
};

const PASSED = [
  { id: "attachment-" + "a".repeat(32), filename: "visits.csv", kind: "tabular", mime: "text/csv", byte_size: 9, status: "staged", deidentified: true },
  { id: "attachment-" + "b".repeat(32), filename: "Data Dictionary.txt", kind: "document", mime: "text/plain", byte_size: 9, status: "staged", deidentified: true },
];

function stubServer(
  plug: unknown,
  archive?: () => Promise<Response>,
  options: () => unknown = () => OPTIONS,
  lease: () => Response = () => new Response(null, { status: 204 }),
) {
  const json = (body: unknown) =>
    new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
  const fetchImpl = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
    const path = new URL(String(input), "http://app.test").pathname;
    if (path === "/api/runtime/options") return json(options());
    if (path === "/api/runtime") return json(SETTINGS);
    if (path === "/api/upload-plug") return json(plug);
    if (path === "/api/threads") return json({ thread_id: "t1" });
    if (path === "/api/upload-plug/lease") return lease();
    if (path === "/api/upload-plug/lease/t1") return new Response(null, { status: 204 });
    if (path === "/api/threads/t1/plug-attachments") return json({ attachments: PASSED, errors: [] });
    if (path === "/api/threads/t1/plug-attachments/archive") {
      if (archive) return archive();
      return new Response(new Blob(["PK"]), { status: 200, headers: { "Content-Type": "application/zip" } });
    }
    return new Response(JSON.stringify({ detail: "not stubbed" }), { status: 404 });
  });
  // the sidebar keeps its width in localStorage, which this test environment does not provide
  const kept = new Map<string, string>();
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => kept.get(key) ?? null,
    setItem: (key: string, value: string) => void kept.set(key, value),
    removeItem: (key: string) => void kept.delete(key),
  });
  return fetchImpl;
}

function renderApp(
  plug: unknown,
  archive?: () => Promise<Response>,
  options?: () => unknown,
  lease?: () => Response,
) {
  const fetchImpl = stubServer(plug, archive, options, lease);
  render(<AppForTesting fetchImpl={fetchImpl as unknown as typeof fetch} loadConversationHistory={false} />);
  return fetchImpl;
}

const NO_MODEL_OPTIONS = { ...OPTIONS, models: [] };
const NO_MODEL_NOTE = "Sending is off until an API key is added.";
const threadPosts = (fetchImpl: ReturnType<typeof stubServer>) =>
  fetchImpl.mock.calls.filter(
    ([url, init]) => String(url).endsWith("/api/threads") && (init as RequestInit | undefined)?.method === "POST",
  );

const leaseCalls = (fetchImpl: ReturnType<typeof stubServer>) =>
  fetchImpl.mock.calls.filter(([url]) => new URL(String(url), "http://app.test").pathname === "/api/upload-plug/lease");
const releaseCalls = (fetchImpl: ReturnType<typeof stubServer>) =>
  fetchImpl.mock.calls.filter(([url]) => new URL(String(url), "http://app.test").pathname === "/api/upload-plug/lease/t1");

// Opens the checker's window from the paperclip, then answers as the checker does when the
// researcher accepts: the staged passed files appear with a "Download passed files" button.
async function acceptPlugUpload() {
  const clip = await screen.findByRole("button", { name: "Attach a study ZIP" });
  await waitFor(() => expect((clip as HTMLButtonElement).disabled).toBe(false));
  fireEvent.click(clip);
  const frame = (await screen.findByTitle("Study upload preparation")) as HTMLIFrameElement;
  // The frame can be found before the window's message listener is attached: let effects run.
  await act(async () => undefined);
  const source = frame.contentWindow as Window;
  vi.spyOn(source, "postMessage").mockImplementation(() => undefined);
  const send = (data: unknown) =>
    act(() => {
      window.dispatchEvent(new MessageEvent("message", { data, origin: PLUG_INFO.origin, source }));
    });
  send({ type: "ready", contract: "6" });
  send({ type: "done", contract: "6", thread_id: "t1", handle: "h".repeat(32) });
  return (await screen.findByRole("button", { name: "Download passed files" })) as HTMLButtonElement;
}

// Records the file name of every download the app saves.
function captureDownloads() {
  const saved: string[] = [];
  vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) {
    saved.push(this.download);
  });
  vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: vi.fn(() => "blob:passed"), revokeObjectURL: vi.fn() }));
  return saved;
}

describe("The paperclip in the app", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("with a checker configured, opens the key lease, then the checker's window empty and no file picker", async () => {
    const picker = vi.spyOn(HTMLInputElement.prototype, "click").mockImplementation(() => undefined);
    const fetchImpl = renderApp(PLUG_INFO);
    const clip = await screen.findByRole("button", { name: "Attach a study ZIP" });
    await waitFor(() => expect((clip as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(clip);
    const dialog = await screen.findByRole("dialog", { name: "Study upload check" });
    const frame = await screen.findByTitle("Study upload preparation");
    expect(dialog.contains(frame)).toBe(true);
    expect(frame.getAttribute("src")).toBe("http://127.0.0.1:8090/embed?thread_id=t1&contract=6");
    // The lease names the conversation only; the browser never sees or sends a key.
    const leases = leaseCalls(fetchImpl);
    expect(leases).toHaveLength(1);
    expect(leases[0][1]?.method).toBe("POST");
    expect(JSON.parse(String(leases[0][1]?.body))).toEqual({ thread_id: "t1" });
    expect(picker).not.toHaveBeenCalled();
    // Leaving the page with the window open still ends the lease, with a request that outlives it.
    act(() => {
      window.dispatchEvent(new Event("pagehide"));
    });
    await waitFor(() => expect(releaseCalls(fetchImpl)).toHaveLength(1));
    expect(releaseCalls(fetchImpl)[0][1]).toMatchObject({ method: "DELETE", keepalive: true });
  });

  it("shows why the checker cannot start and never loads its window when the lease is refused", async () => {
    const NO_KEY = "LEASE_NO_KEY: Add an Anthropic or Amazon Bedrock key in User > Add API key first.";
    const fetchImpl = renderApp(PLUG_INFO, undefined, undefined, () =>
      new Response(JSON.stringify({ detail: NO_KEY }), { status: 422, headers: { "Content-Type": "application/json" } }),
    );
    const clip = await screen.findByRole("button", { name: "Attach a study ZIP" });
    await waitFor(() => expect((clip as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(clip);
    expect(
      await screen.findByText("Study ZIP: Add an Anthropic or Amazon Bedrock key in User > Add API key first."),
    ).toBeTruthy();
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(screen.queryByTitle("Study upload preparation")).toBeNull();
    await waitFor(() => expect(releaseCalls(fetchImpl)).toHaveLength(1));
  });

  async function acceptedApp(archive?: () => Promise<Response>) {
    const fetchImpl = renderApp(PLUG_INFO, archive);
    const button = await acceptPlugUpload();
    const saved = captureDownloads();
    const archiveCalls = () => fetchImpl.mock.calls.filter(([url]) => String(url).endsWith("/plug-attachments/archive"));
    return { button, saved, archiveCalls, fetchImpl };
  }

  it("asks once on a double click and holds the button until the ZIP is saved", async () => {
    let answer: (response: Response) => void = () => undefined;
    const pending = new Promise<Response>((resolve) => {
      answer = resolve;
    });
    const { button, saved, archiveCalls } = await acceptedApp(() => pending);
    // two clicks in one batch: the second lands before React re-renders the button off
    act(() => {
      button.click();
      button.click();
    });
    await waitFor(() => expect(button.disabled).toBe(true));
    fireEvent.click(button);
    expect(archiveCalls()).toHaveLength(1);
    await act(async () => {
      answer(new Response(new Blob(["PK"]), { status: 200, headers: { "Content-Type": "application/zip" } }));
    });
    await waitFor(() => expect(saved).toEqual(["passed_files.zip"]));
    await waitFor(() => expect(button.disabled).toBe(false));
    expect(archiveCalls()).toHaveLength(1);
  });

  it("says why a download was refused and lets the researcher try again", async () => {
    const TOO_MANY =
      "PASSED_FILES_TOO_MANY: more files were chosen than one message may hold; remove some of them and download again";
    const answers = [
      new Response(JSON.stringify({ detail: TOO_MANY }), { status: 422, headers: { "Content-Type": "application/json" } }),
      new Response(new Blob(["PK"]), { status: 200, headers: { "Content-Type": "application/zip" } }),
    ];
    const { button, saved, archiveCalls } = await acceptedApp(async () => answers.shift() as Response);
    fireEvent.click(button);
    expect(await screen.findByText(`422: ${TOO_MANY}`)).toBeTruthy();
    await waitFor(() => expect(button.disabled).toBe(false));
    expect(saved).toEqual([]);
    fireEvent.click(button);
    await waitFor(() => expect(saved).toEqual(["passed_files.zip"]));
    expect(archiveCalls()).toHaveLength(2);
  });

  it("after Accept, ends the key lease once and downloads the passed files as one ZIP from this app", async () => {
    const { button, saved, archiveCalls, fetchImpl } = await acceptedApp();
    await waitFor(() => expect(releaseCalls(fetchImpl)).toHaveLength(1));
    expect(releaseCalls(fetchImpl)[0][1]?.method).toBe("DELETE");
    fireEvent.click(button);
    await waitFor(() => expect(saved).toEqual(["passed_files.zip"]));
    expect(archiveCalls()).toHaveLength(1);
    const init = archiveCalls()[0][1] as RequestInit;
    expect(init.method).toBe("POST");
    expect(JSON.parse(String(init.body))).toEqual({ attachment_ids: PASSED.map((a) => a.id) });
  });

  it("with no checker configured, opens the plain file picker and no window", async () => {
    const picker = vi.spyOn(HTMLInputElement.prototype, "click").mockImplementation(() => undefined);
    renderApp(null);
    const clip = await screen.findByRole("button", { name: "Attach files" });
    await waitFor(() => expect((clip as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(clip);
    expect(picker).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(screen.getByText("PHI checker: off")).toBeTruthy();
  });

  it.each([
    { checker: "on", plug: PLUG_INFO, clipName: "Attach a study ZIP" },
    { checker: "off", plug: null, clipName: "Attach files" },
  ])("with no model and the checker $checker, attaching stays off and no conversation starts", async ({ plug, clipName }) => {
    const picker = vi.spyOn(HTMLInputElement.prototype, "click").mockImplementation(() => undefined);
    const fetchImpl = renderApp(plug, undefined, () => NO_MODEL_OPTIONS);
    await screen.findByText(NO_MODEL_NOTE);
    // the clip's name says the checker answer is in, so only the missing model can hold it off
    const clip = (await screen.findByRole("button", { name: clipName })) as HTMLButtonElement;
    if (plug === null) await screen.findByText("PHI checker: off");
    const input = screen.getByTestId("attachment-file-input") as HTMLInputElement;
    expect(clip.disabled).toBe(true);
    expect(input.disabled).toBe(true);
    expect((screen.getByRole("button", { name: "Send" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(clip);
    // a file that reaches the hidden input anyway is held back by the app, not only by the button
    fireEvent.change(input, { target: { files: [new File(["a,b"], "visits.csv", { type: "text/csv" })] } });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    expect(threadPosts(fetchImpl)).toHaveLength(0);
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(picker).not.toHaveBeenCalled();
  });

  it("with no model, files already staged can still be downloaded and removed", async () => {
    let options: unknown = OPTIONS;
    const fetchImpl = stubServer(PLUG_INFO, undefined, () => options);
    const apiClient = createApiClient({ fetchImpl: fetchImpl as unknown as typeof fetch });
    const view = render(<App apiClient={apiClient} loadConversationHistory={false} providerVersion={0} />);
    const downloadAll = await acceptPlugUpload();
    // the last provider key is removed: the model list reloads empty, the staged files stay
    options = NO_MODEL_OPTIONS;
    view.rerender(<App apiClient={apiClient} loadConversationHistory={false} providerVersion={1} />);
    await screen.findByText(NO_MODEL_NOTE);
    expect((screen.getByRole("button", { name: "Attach a study ZIP" }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole("button", { name: "Send" }) as HTMLButtonElement).disabled).toBe(true);
    for (const attachment of PASSED) {
      const download = screen.getByRole("button", { name: `Download ${attachment.filename}` }) as HTMLButtonElement;
      const remove = screen.getByRole("button", { name: `Remove ${attachment.filename}` }) as HTMLButtonElement;
      expect(download.disabled).toBe(false);
      expect(remove.disabled).toBe(false);
    }
    expect(downloadAll.disabled).toBe(false);
    const saved = captureDownloads();
    fireEvent.click(downloadAll);
    await waitFor(() => expect(saved).toEqual(["passed_files.zip"]));
  });
});

describe("Upload checker required but not configured", () => {
  it("says uploads are off and keeps the picker disabled", () => {
    renderComposer({ checkerRequired: true, attachDisabled: true });
    expect(screen.getByText(MESSAGE).getAttribute("role")).toBe("status");
    expect(screen.queryByText("PHI checker: off")).toBeNull();
    expect(
      (screen.getByRole("button", { name: "Attach files" }) as HTMLButtonElement).disabled,
    ).toBe(true);
    expect(
      (screen.getByTestId("attachment-file-input") as HTMLInputElement).disabled,
    ).toBe(true);
  });

  it("is not shown when the checker is simply off", () => {
    renderComposer({ checkerOff: true });
    expect(screen.queryByText(MESSAGE)).toBeNull();
    expect(screen.getByText("PHI checker: off")).toBeTruthy();
  });

  it("tells the required-but-missing answer apart from plug info and from no plug", async () => {
    expect(isUploadPlugUnconfigured({ required: true, configured: false })).toBe(true);
    expect(isUploadPlugUnconfigured(null)).toBe(false);
    expect(
      isUploadPlugUnconfigured({ origin: "http://127.0.0.1:8090", contract: "6", caps: {} }),
    ).toBe(false);
    expect(isUploadPlugUnconfigured({ required: "true", configured: false })).toBe(false);
    const fetchImpl = vi.fn(
      async () =>
        new Response(JSON.stringify({ required: true, configured: false }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
    );
    const answer = await getUploadPlug(fetchImpl as unknown as typeof fetch);
    expect(isUploadPlugUnconfigured(answer)).toBe(true);
  });
});

describe("Uploaded file names from the upload checker", () => {
  it("shows a name with spaces and parentheses as it was uploaded", () => {
    renderComposer({
      staged: [
        {
          id: "attachment-" + "2".repeat(32),
          filename: "Riverbend Heart (v2)_DATA.csv",
          kind: "tabular",
          mime: "text/csv",
          byte_size: 120,
          status: "staged",
          deidentified: true,
        },
      ],
    });
    expect(screen.getByText("Riverbend Heart (v2)_DATA.csv")).toBeTruthy();
    expect(
      screen.getByRole("button", { name: "Remove Riverbend Heart (v2)_DATA.csv" }),
    ).toBeTruthy();
  });
});
