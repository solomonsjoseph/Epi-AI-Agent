import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { AppForTesting } from "./App";
import { afterEach, describe, expect, it, vi } from "vitest";
import AttachmentComposer from "./AttachmentComposer";
import { getUploadPlug, isUploadPlugUnconfigured } from "./apiClient";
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
  contract: "5",
  caps: { max_files: 10, max_file_bytes: 1, max_total_bytes: 1, max_table_rows: 1, max_table_columns: 1, max_table_cells: 1 },
};

const PASSED = [
  { id: "attachment-" + "a".repeat(32), filename: "visits.csv", kind: "tabular", mime: "text/csv", byte_size: 9, status: "staged", deidentified: true },
  { id: "attachment-" + "b".repeat(32), filename: "Data Dictionary.txt", kind: "document", mime: "text/plain", byte_size: 9, status: "staged", deidentified: true },
];

function renderApp(plug: unknown, archive?: () => Promise<Response>) {
  const json = (body: unknown) =>
    new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
  const fetchImpl = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
    const path = new URL(String(input), "http://app.test").pathname;
    if (path === "/api/runtime/options") return json(OPTIONS);
    if (path === "/api/runtime") return json(SETTINGS);
    if (path === "/api/upload-plug") return json(plug);
    if (path === "/api/threads") return json({ thread_id: "t1" });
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
  render(<AppForTesting fetchImpl={fetchImpl as unknown as typeof fetch} loadConversationHistory={false} />);
  return fetchImpl;
}

describe("The paperclip in the app", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("with a checker configured, opens the checker's window empty and no file picker", async () => {
    const picker = vi.spyOn(HTMLInputElement.prototype, "click").mockImplementation(() => undefined);
    renderApp(PLUG_INFO);
    const clip = await screen.findByRole("button", { name: "Attach a study ZIP" });
    await waitFor(() => expect((clip as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(clip);
    const dialog = await screen.findByRole("dialog", { name: "Study upload check" });
    expect(dialog.querySelector("iframe")?.getAttribute("src")).toBe(
      "http://127.0.0.1:8090/embed?thread_id=t1&contract=5",
    );
    expect(picker).not.toHaveBeenCalled();
  });

  async function acceptedApp(archive?: () => Promise<Response>) {
    const fetchImpl = renderApp(PLUG_INFO, archive);
    const clip = await screen.findByRole("button", { name: "Attach a study ZIP" });
    await waitFor(() => expect((clip as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(clip);
    const frame = (await screen.findByRole("dialog")).querySelector("iframe") as HTMLIFrameElement;
    const source = frame.contentWindow as Window;
    vi.spyOn(source, "postMessage").mockImplementation(() => undefined);
    const send = (data: unknown) =>
      act(() => {
        window.dispatchEvent(new MessageEvent("message", { data, origin: PLUG_INFO.origin, source }));
      });
    send({ type: "ready", contract: "5" });
    send({ type: "done", contract: "5", thread_id: "t1", handle: "h".repeat(32) });
    const button = (await screen.findByRole("button", { name: "Download passed files" })) as HTMLButtonElement;
    const saved: string[] = [];
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) {
      saved.push(this.download);
    });
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: vi.fn(() => "blob:passed"), revokeObjectURL: vi.fn() }));
    const archiveCalls = () => fetchImpl.mock.calls.filter(([url]) => String(url).endsWith("/plug-attachments/archive"));
    return { button, saved, archiveCalls };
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

  it("after Accept, downloads the passed files as one ZIP from this app", async () => {
    const { button, saved, archiveCalls } = await acceptedApp();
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
      isUploadPlugUnconfigured({ origin: "http://127.0.0.1:8090", contract: "5", caps: {} }),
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
