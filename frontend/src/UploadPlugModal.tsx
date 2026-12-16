import { useEffect, useRef, useState } from "react";
import { ApiError } from "./apiClient";
import type { UploadPlugInfo } from "./types";

// Messages from the plug page. Anything else is ignored.
type PlugMessage =
  | { type: "ready"; contract: string }
  | { type: "done"; contract: string; thread_id: string; handle: string }
  | { type: "cancel"; contract: string }
  | { type: "error"; contract: string; code: string };

const READY_TIMEOUT_MS = 20_000;
const HANDLE_PATTERN = /^[A-Za-z0-9_-]{16,128}$/;
const CODE_PATTERN = /^[A-Z_]{1,64}$/;
const TITLE = "Study upload check";

const PLUG_LIMIT_CODES = new Set([
  "TOO_MANY_FILES",
  "FILE_TOO_LARGE",
  "MESSAGE_ATTACHMENTS_TOO_LARGE",
]);
const CONTRACT_MISMATCH_CODES = new Set(["PLUG_CONTRACT_MISMATCH", "CONTRACT_MISMATCH"]);

// One fixed sentence per kind of failure. A contract mismatch reads the same whether the checker
// page reported it in the window or the app server got it when pulling the files.
export function plugErrorMessage(code: string): string {
  if (code === "PLUG_UNREACHABLE") {
    return "the upload checker could not be reached; nothing was uploaded";
  }
  if (CONTRACT_MISMATCH_CODES.has(code)) {
    return "the upload checker speaks a different version of the upload contract; nothing was uploaded";
  }
  if (PLUG_LIMIT_CODES.has(code)) {
    return "the prepared files exceed this app's attachment limits; nothing was uploaded";
  }
  if (code === "LEASE_PROVIDER_UNSUPPORTED") {
    return "The PHI checker can use only an Anthropic or Amazon Bedrock key. Add one in User > Add API key.";
  }
  if (code === "LEASE_NO_KEY") {
    return "Add an Anthropic or Amazon Bedrock key in User > Add API key first.";
  }
  return "the upload checker did not release the files; nothing was uploaded";
}

// The fixed code at the start of an app server's plug error ("CODE: message"); anything else is a
// rejection. Never passes server text on.
export function plugErrorCode(detail: unknown): string {
  const match =
    typeof detail === "string" ? /^([A-Z_]{1,64}):/.exec(detail) : null;
  return match ? match[1] : "PLUG_REJECTED";
}

// A failed lease: the app server's code, or unreachable when no answer came back at all.
function leaseErrorCode(error: unknown): string {
  return error instanceof ApiError ? plugErrorCode(error.detail) : "PLUG_UNREACHABLE";
}

// Lease and release calls for one conversation run one after another, so a release from a window
// that just closed never lands after the lease for the next window (the interface has no lease id).
const leaseSteps = new Map<string, Promise<unknown>>();

function inTurn<T>(threadId: string, step: () => Promise<T>): Promise<T> {
  const previous = leaseSteps.get(threadId) ?? Promise.resolve();
  const result = previous.then(step);
  const settled = result.then(
    () => undefined,
    () => undefined,
  );
  leaseSteps.set(threadId, settled);
  void settled.then(() => {
    if (leaseSteps.get(threadId) === settled) {
      leaseSteps.delete(threadId);
    }
  });
  return result;
}

interface Props {
  plug: UploadPlugInfo;
  threadId: string;
  // Opens the key lease for this window (resolves on 204); the key never reaches the browser.
  lease(threadId: string): Promise<void>;
  // Ends it; keepalive is set when the page is being unloaded.
  release(threadId: string, keepalive: boolean): Promise<void>;
  onDone(handle: string): void;
  onCancel(): void;
  onError(code: string): void;
}

export function parsePlugMessage(
  data: unknown,
  contract: string,
): PlugMessage | null {
  if (typeof data !== "object" || data === null) {
    return null;
  }
  const message = data as Record<string, unknown>;
  if (message.contract !== contract) {
    // A plug on another contract version says so with an error; report that instead of
    // waiting for the ready timeout. Any other message from it is ignored.
    if (message.type === "error" && typeof message.contract === "string") {
      return { type: "error", contract: message.contract, code: "PLUG_CONTRACT_MISMATCH" };
    }
    return null;
  }
  switch (message.type) {
    case "ready":
    case "cancel":
      return { type: message.type, contract };
    case "done":
      if (
        typeof message.thread_id === "string" &&
        typeof message.handle === "string" &&
        HANDLE_PATTERN.test(message.handle)
      ) {
        return {
          type: "done",
          contract,
          thread_id: message.thread_id,
          handle: message.handle,
        };
      }
      return null;
    case "error":
      return {
        type: "error",
        contract,
        code:
          typeof message.code === "string" && CODE_PATTERN.test(message.code)
            ? message.code
            : "PLUG_REJECTED",
      };
    default:
      return null;
  }
}

// Before the checker's window loads, the app server lends the checker the conversation's model key
// (the key lease); if that fails, the window never loads and the reason is shown. The lease ends on
// done, cancel, close or page unload. The window then opens empty: the researcher picks the study
// ZIP inside the checker page. After the page's ready, the app sends its upload limits only
// ({type: "caps"}), never a file. A refusal stays in the page, which lets the researcher pick another
// ZIP; only done, cancel or an error close this.
export default function UploadPlugModal({
  plug,
  threadId,
  lease,
  release,
  onDone,
  onCancel,
  onError,
}: Props) {
  const frameRef = useRef<HTMLIFrameElement>(null);
  const finishedRef = useRef(false);
  const [leased, setLeased] = useState(false);
  const callbacksRef = useRef({ lease, release, onDone, onCancel, onError });
  callbacksRef.current = { lease, release, onDone, onCancel, onError };
  // Ends this window's lease, at most once.
  const releaseRef = useRef<() => void>(() => undefined);
  // Held in a ref so a new caps object never re-arms the ready timer mid-upload.
  const capsRef = useRef(plug.caps);
  capsRef.current = plug.caps;
  const src = `${plug.origin}/embed?thread_id=${encodeURIComponent(
    threadId,
  )}&contract=${encodeURIComponent(plug.contract)}`;

  // One lease per window open, released once when the window closes for any reason.
  useEffect(() => {
    finishedRef.current = false;
    setLeased(false);
    let open = true;
    let released = false;
    const callbacks = () => callbacksRef.current;
    // In turn with the lease: a release asked for while the lease is in flight goes after it.
    releaseRef.current = () => {
      if (!released) {
        released = true;
        void inTurn(threadId, () => callbacks().release(threadId, false)).catch(() => undefined);
      }
    };
    // The page is going away: send now, with keepalive; no next window follows in this page.
    function handlePageHide() {
      if (!released) {
        released = true;
        void callbacks().release(threadId, true).catch(() => undefined);
      }
    }
    inTurn(threadId, () => callbacks().lease(threadId)).then(
      () => {
        if (open) {
          setLeased(true);
        }
      },
      (error: unknown) => {
        if (open && !finishedRef.current) {
          finishedRef.current = true;
          callbacks().onError(leaseErrorCode(error));
        }
      },
    );
    window.addEventListener("pagehide", handlePageHide);
    return () => {
      open = false;
      window.removeEventListener("pagehide", handlePageHide);
      releaseRef.current();
    };
  }, [threadId]);

  useEffect(() => {
    if (!leased) {
      return;
    }
    let isReady = false;
    const finish = (action: () => void) => {
      if (!finishedRef.current) {
        finishedRef.current = true;
        action();
      }
    };
    const callbacks = () => callbacksRef.current;
    // Counted from when the checker's page starts loading, not from the lease.
    const readyTimer = window.setTimeout(() => {
      if (!isReady) {
        finish(() => callbacks().onError("PLUG_UNREACHABLE"));
      }
    }, READY_TIMEOUT_MS);

    function handleMessage(event: MessageEvent) {
      const frameWindow = frameRef.current?.contentWindow;
      if (event.origin !== plug.origin || !frameWindow || event.source !== frameWindow) {
        return;
      }
      const message = parsePlugMessage(event.data, plug.contract);
      if (!message) {
        return;
      }
      if (message.type === "ready") {
        if (!isReady) {
          isReady = true;
          window.clearTimeout(readyTimer);
          frameWindow.postMessage(
            {
              type: "caps",
              contract: plug.contract,
              thread_id: threadId,
              caps: capsRef.current,
            },
            plug.origin,
          );
        }
      } else if (message.type === "done") {
        releaseRef.current();
        if (message.thread_id === threadId) {
          finish(() => callbacks().onDone(message.handle));
        } else {
          finish(() => callbacks().onError("PLUG_REJECTED"));
        }
      } else if (message.type === "cancel") {
        releaseRef.current();
        finish(() => callbacks().onCancel());
      } else {
        finish(() => callbacks().onError(message.code));
      }
    }

    window.addEventListener("message", handleMessage);
    return () => {
      window.clearTimeout(readyTimer);
      window.removeEventListener("message", handleMessage);
    };
  }, [leased, plug.origin, plug.contract, threadId]);

  return (
    <div className="upload-plug-backdrop">
      <div
        aria-label={TITLE}
        aria-modal="true"
        className="upload-plug-dialog"
        role="dialog"
      >
        <div className="upload-plug-header">
          <span>{TITLE}</span>
          <button
            onClick={() => {
              releaseRef.current();
              if (!finishedRef.current) {
                finishedRef.current = true;
                callbacksRef.current.onCancel();
              }
            }}
            type="button"
          >
            Cancel
          </button>
        </div>
        {leased ? (
          <iframe
            className="upload-plug-frame"
            ref={frameRef}
            referrerPolicy="no-referrer"
            sandbox="allow-scripts allow-same-origin allow-forms allow-downloads"
            src={src}
            title="Study upload preparation"
          />
        ) : (
          <p aria-live="polite" className="upload-plug-status" role="status">
            Starting the upload checker...
          </p>
        )}
      </div>
    </div>
  );
}
