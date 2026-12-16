import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "./apiClient";
import UploadPlugModal, { parsePlugMessage, plugErrorMessage } from "./UploadPlugModal";

const HANDLE = "a".repeat(32);

describe("parsePlugMessage", () => {
  it("accepts the four message types for the right contract", () => {
    expect(parsePlugMessage({ type: "ready", contract: "1" }, "1")).toEqual({
      type: "ready",
      contract: "1",
    });
    expect(
      parsePlugMessage(
        { type: "done", contract: "1", thread_id: "t1", handle: HANDLE },
        "1",
      ),
    ).toEqual({ type: "done", contract: "1", thread_id: "t1", handle: HANDLE });
    expect(parsePlugMessage({ type: "cancel", contract: "1" }, "1")?.type).toBe(
      "cancel",
    );
    expect(
      parsePlugMessage({ type: "error", contract: "1", code: "PHI_BLOCKED" }, "1"),
    ).toEqual({ type: "error", contract: "1", code: "PHI_BLOCKED" });
  });

  it("ignores wrong contracts, unknown types and non-objects", () => {
    expect(parsePlugMessage({ type: "ready", contract: "2" }, "1")).toBeNull();
    expect(parsePlugMessage({ type: "file", contract: "1" }, "1")).toBeNull();
    expect(parsePlugMessage("ready", "1")).toBeNull();
    expect(parsePlugMessage(null, "1")).toBeNull();
  });

  it("rejects done without a valid handle or thread", () => {
    expect(
      parsePlugMessage({ type: "done", contract: "1", thread_id: "t1", handle: "../x" }, "1"),
    ).toBeNull();
    expect(
      parsePlugMessage({ type: "done", contract: "1", handle: HANDLE }, "1"),
    ).toBeNull();
  });

  it("reports a plug on another contract version instead of timing out", () => {
    expect(parsePlugMessage({ type: "error", contract: "2", code: "PLUG_REJECTED" }, "1")).toEqual({
      type: "error",
      contract: "2",
      code: "PLUG_CONTRACT_MISMATCH",
    });
    expect(parsePlugMessage({ type: "done", contract: "2", thread_id: "t1", handle: HANDLE }, "1")).toBeNull();
  });

  it("never passes free text through an error code", () => {
    expect(
      parsePlugMessage(
        { type: "error", contract: "1", code: "Jane Doe, born 1950" },
        "1",
      ),
    ).toEqual({ type: "error", contract: "1", code: "PLUG_REJECTED" });
  });
});

describe("plugErrorMessage", () => {
  it("says a contract mismatch the same way whether the checker page or the app server found it", () => {
    const mismatch =
      "the upload checker speaks a different version of the upload contract; nothing was uploaded";
    expect(plugErrorMessage("PLUG_CONTRACT_MISMATCH")).toBe(mismatch);
    expect(plugErrorMessage("CONTRACT_MISMATCH")).toBe(mismatch);
  });

  it("keeps one fixed message per kind of failure", () => {
    expect(plugErrorMessage("PLUG_UNREACHABLE")).toBe(
      "the upload checker could not be reached; nothing was uploaded",
    );
    expect(plugErrorMessage("FILE_TOO_LARGE")).toBe(
      "the prepared files exceed this app's attachment limits; nothing was uploaded",
    );
    expect(plugErrorMessage("PLUG_REJECTED")).toBe(
      "the upload checker did not release the files; nothing was uploaded",
    );
  });

  it("says which key the checker needs when the conversation has none it can use", () => {
    expect(plugErrorMessage("LEASE_PROVIDER_UNSUPPORTED")).toBe(
      "The PHI checker can use only an Anthropic or Amazon Bedrock key. Add one in User > Add API key.",
    );
    expect(plugErrorMessage("LEASE_NO_KEY")).toBe(
      "Add an Anthropic or Amazon Bedrock key in User > Add API key first.",
    );
  });
});

const PLUG = {
  origin: "http://127.0.0.1:8090",
  contract: "1",
  caps: { max_files: 10, max_file_bytes: 1, max_total_bytes: 1 },
};

// Lets the lease promise chain settle; works under fake timers too (microtasks are not faked).
async function settle() {
  await act(async () => {
    for (let turn = 0; turn < 10; turn += 1) {
      await Promise.resolve();
    }
  });
}

function mountModal(lease: () => Promise<void> = async () => undefined, threadId = "t1") {
  const callbacks = { onDone: vi.fn(), onCancel: vi.fn(), onError: vi.fn() };
  const calls: string[] = [];
  const leaseFn = vi.fn(async (id: string) => {
    calls.push(`lease ${id}`);
    return lease();
  });
  const release = vi.fn(async (id: string, keepalive: boolean) => {
    calls.push(`release ${id}${keepalive ? " keepalive" : ""}`);
  });
  const view = render(
    <UploadPlugModal
      plug={PLUG as never}
      threadId={threadId}
      lease={leaseFn}
      release={release}
      {...callbacks}
    />,
  );
  return { callbacks, calls, lease: leaseFn, release, view };
}

async function renderModal() {
  const mounted = mountModal();
  await settle();
  const frame = screen.getByTitle("Study upload preparation") as HTMLIFrameElement;
  const target = frame.contentWindow as Window;
  const posted = vi.spyOn(target, "postMessage").mockImplementation(() => undefined);
  const send = (data: unknown, origin = PLUG.origin, source: unknown = target) =>
    act(() => {
      window.dispatchEvent(new MessageEvent("message", { data, origin, source: source as Window }));
    });
  return { ...mounted, frame, posted, send };
}

describe("UploadPlugModal message gate", () => {
  afterEach(() => vi.useRealTimers());

  it("lets the checker page save its record and nothing more", async () => {
    const { frame } = await renderModal();
    expect(frame.getAttribute("sandbox")).toBe(
      "allow-scripts allow-same-origin allow-forms allow-downloads",
    );
  });

  it("waits for the researcher on the checker page without a time limit once it is ready", async () => {
    vi.useFakeTimers();
    const { callbacks, send } = await renderModal();
    send({ type: "ready", contract: "1" });
    act(() => {
      vi.advanceTimersByTime(20 * 60 * 1000);
    });
    expect(callbacks.onError).not.toHaveBeenCalled();
    send({ type: "done", contract: "1", thread_id: "t1", handle: HANDLE });
    expect(callbacks.onDone).toHaveBeenCalledWith(HANDLE);
  });

  it("opens empty: a fixed title, no file and no file name", async () => {
    await renderModal();
    expect(screen.getByRole("dialog").getAttribute("aria-label")).toBe("Study upload check");
    expect(screen.getByText("Study upload check")).toBeTruthy();
    expect(screen.queryByText(/Preparing|\.zip/)).toBeNull();
  });

  it("posts the caps only, to the plug origin, after a ready from the frame", async () => {
    const { posted, send, frame } = await renderModal();
    expect(frame.getAttribute("src")).toBe("http://127.0.0.1:8090/embed?thread_id=t1&contract=1");
    send({ type: "ready", contract: "1" });
    expect(posted).toHaveBeenCalledTimes(1);
    const [message, origin] = posted.mock.calls[0] as [Record<string, unknown>, string];
    expect(origin).toBe(PLUG.origin);
    expect(message).toEqual({ type: "caps", contract: "1", thread_id: "t1", caps: PLUG.caps });
    send({ type: "ready", contract: "1" });
    expect(posted).toHaveBeenCalledTimes(1);
  });

  it("ignores messages from another origin or another window", async () => {
    const { callbacks, posted, send } = await renderModal();
    send({ type: "ready", contract: "1" }, "http://evil.example");
    send({ type: "ready", contract: "1" }, PLUG.origin, window);
    send({ type: "done", contract: "1", thread_id: "t1", handle: HANDLE }, "http://evil.example");
    expect(posted).not.toHaveBeenCalled();
    expect(callbacks.onDone).not.toHaveBeenCalled();
  });

  it("hands back the handle once", async () => {
    const first = await renderModal();
    first.send({ type: "done", contract: "1", thread_id: "t1", handle: HANDLE });
    first.send({ type: "done", contract: "1", thread_id: "t1", handle: HANDLE });
    expect(first.callbacks.onDone).toHaveBeenCalledTimes(1);
    expect(first.callbacks.onDone).toHaveBeenCalledWith(HANDLE);
  });

  it("treats a done for another thread as a rejection", async () => {
    const { callbacks, send } = await renderModal();
    send({ type: "done", contract: "1", thread_id: "other", handle: HANDLE });
    expect(callbacks.onDone).not.toHaveBeenCalled();
    expect(callbacks.onError).toHaveBeenCalledWith("PLUG_REJECTED");
  });

  it("reports unreachable when the frame never says ready", async () => {
    vi.useFakeTimers();
    const { callbacks } = await renderModal();
    act(() => {
      vi.advanceTimersByTime(20_000);
    });
    expect(callbacks.onError).toHaveBeenCalledWith("PLUG_UNREACHABLE");
  });
});

// The key lease: the app server lends the checker the conversation's model key before the
// checker's page loads, and the lease ends when the window closes. The browser only ever
// asks for it by conversation id; the key is never in this page.
describe("UploadPlugModal key lease", () => {
  afterEach(() => vi.useRealTimers());

  it("asks for the lease first and loads the checker's page only once it is held", async () => {
    let grant: () => void = () => undefined;
    const held = new Promise<void>((resolve) => {
      grant = resolve;
    });
    const { lease } = mountModal(() => held, "t-held");
    await settle();
    expect(lease).toHaveBeenCalledWith("t-held");
    expect(screen.getByRole("status").textContent).toBe("Starting the upload checker...");
    expect(screen.queryByTitle("Study upload preparation")).toBeNull();
    grant();
    await settle();
    expect(screen.getByTitle("Study upload preparation").getAttribute("src")).toBe(
      "http://127.0.0.1:8090/embed?thread_id=t-held&contract=1",
    );
    expect(screen.queryByRole("status")).toBeNull();
  });

  it.each([
    ["LEASE_PROVIDER_UNSUPPORTED", new ApiError(422, "LEASE_PROVIDER_UNSUPPORTED: The PHI checker can use only an Anthropic or Amazon Bedrock key. Add one in User > Add API key.")],
    ["LEASE_NO_KEY", new ApiError(422, "LEASE_NO_KEY: Add an Anthropic or Amazon Bedrock key in User > Add API key first.")],
    ["PLUG_UNREACHABLE", new ApiError(502, "PLUG_UNREACHABLE: the upload plug could not be reached")],
    ["CONTRACT_MISMATCH", new ApiError(422, "CONTRACT_MISMATCH: the upload plug uses a different contract version")],
    ["PLUG_REJECTED", new ApiError(403, { code: "REQUEST_NOT_LOCAL", message: "Provider keys can only be changed from this computer." })],
    ["PLUG_UNREACHABLE", new TypeError("Failed to fetch")],
  ])("on a refused lease reports %s and never loads the checker's page", async (code, error) => {
    const { callbacks } = mountModal(() => Promise.reject(error));
    await settle();
    expect(callbacks.onError).toHaveBeenCalledTimes(1);
    expect(callbacks.onError).toHaveBeenCalledWith(code);
    expect(screen.queryByTitle("Study upload preparation")).toBeNull();
  });

  it("does not start the ready timer before the checker's page loads", async () => {
    vi.useFakeTimers();
    let grant: () => void = () => undefined;
    const { callbacks } = mountModal(
      () =>
        new Promise<void>((resolve) => {
          grant = resolve;
        }),
      "t-slow",
    );
    await settle();
    act(() => {
      vi.advanceTimersByTime(60_000);
    });
    expect(callbacks.onError).not.toHaveBeenCalled();
    grant();
    await settle();
    act(() => {
      vi.advanceTimersByTime(20_000);
    });
    expect(callbacks.onError).toHaveBeenCalledWith("PLUG_UNREACHABLE");
  });

  it("releases the lease once on done, before handing back the handle", async () => {
    const { callbacks, calls, release, send, view } = await renderModal();
    send({ type: "done", contract: "1", thread_id: "t1", handle: HANDLE });
    expect(calls).toEqual(["lease t1"]);
    await settle();
    expect(calls).toEqual(["lease t1", "release t1"]);
    expect(callbacks.onDone).toHaveBeenCalledWith(HANDLE);
    view.unmount();
    await settle();
    expect(release).toHaveBeenCalledTimes(1);
  });

  it("releases the lease once on the page's cancel", async () => {
    const { callbacks, release, send, view } = await renderModal();
    send({ type: "cancel", contract: "1" });
    view.unmount();
    await settle();
    expect(callbacks.onCancel).toHaveBeenCalledTimes(1);
    expect(release).toHaveBeenCalledTimes(1);
    expect(release).toHaveBeenCalledWith("t1", false);
  });

  it("releases the lease once on the window's Cancel button", async () => {
    const { callbacks, release, view } = await renderModal();
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    view.unmount();
    await settle();
    expect(callbacks.onCancel).toHaveBeenCalledTimes(1);
    expect(release).toHaveBeenCalledTimes(1);
  });

  it("releases the lease when the window closes any other way", async () => {
    const { release, send, view } = await renderModal();
    send({ type: "error", contract: "1", code: "PLUG_REJECTED" });
    view.unmount();
    await settle();
    expect(release).toHaveBeenCalledTimes(1);
    expect(release).toHaveBeenCalledWith("t1", false);
  });

  it("releases with keepalive when the page is unloaded, and only once", async () => {
    const { release, view } = await renderModal();
    act(() => {
      window.dispatchEvent(new Event("pagehide"));
    });
    view.unmount();
    await settle();
    expect(release).toHaveBeenCalledTimes(1);
    expect(release).toHaveBeenCalledWith("t1", true);
  });

  it("releases a lease still in flight only after it settles, and the next lease waits for that", async () => {
    let grant: () => void = () => undefined;
    const first = mountModal(
      () =>
        new Promise<void>((resolve) => {
          grant = resolve;
        }),
      "t-race",
    );
    first.view.unmount();
    await settle();
    expect(first.release).not.toHaveBeenCalled();
    const second = mountModal(async () => undefined, "t-race");
    await settle();
    expect(second.lease).not.toHaveBeenCalled();
    grant();
    await settle();
    expect([...first.calls, ...second.calls]).toEqual(["lease t-race", "release t-race", "lease t-race"]);
    expect(screen.getByTitle("Study upload preparation")).toBeTruthy();
  });
});
