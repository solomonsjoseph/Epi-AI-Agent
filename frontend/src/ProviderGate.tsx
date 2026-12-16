import { Component, useCallback, useEffect, useId, useRef, useState } from "react";
import type { ErrorInfo, ReactNode } from "react";
import { providerErrorDetail } from "./ProviderKeyForm";
import ProviderSettings from "./ProviderSettings";
import type { ProviderApi } from "./ProviderSettings";
import SidebarUserMenu from "./SidebarUserMenu";
import type { ProviderStatus } from "./types";

interface Props {
  apiClient: ProviderApi;
  // Renders the app once and keeps it mounted. sidebarFooter is the user menu
  // that opens the API key dialog; providerVersion goes up after each change
  // so the app reloads its model list without losing a draft or a conversation.
  renderApp: (sidebarFooter: ReactNode, providerVersion: number) => ReactNode;
}

const RESTART_LINE = "Restart the app to use the key menu.";

// A server older than this page sends no providers or compatible lists;
// rendering the key menu from that status would throw.
export function hasKeyMenuStatus(status: ProviderStatus): boolean {
  const value = status as Partial<ProviderStatus>;
  return (
    typeof value.providers === "object" &&
    value.providers !== null &&
    typeof value.compatible === "object" &&
    value.compatible !== null
  );
}

// Keeps a render error in the key menu from unmounting the chat.
class KeyMenuBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    // Status data only; no key is ever part of what this menu renders.
    console.error("The key menu failed to render.", error.name, info.componentStack);
  }

  render() {
    return this.state.failed ? (
      <p className="provider-key-error" role="alert">
        The key menu could not be shown. {RESTART_LINE}
      </p>
    ) : (
      this.props.children
    );
  }
}

function KeyMenu(props: Parameters<typeof ProviderSettings>[0]) {
  if (!hasKeyMenuStatus(props.status)) {
    return (
      <p className="provider-key-error" role="alert">
        {RESTART_LINE}
      </p>
    );
  }
  return (
    <KeyMenuBoundary>
      <ProviderSettings {...props} />
    </KeyMenuBoundary>
  );
}

function SetupPage({
  apiClient,
  status,
  onChanged,
}: {
  apiClient: ProviderApi;
  status: ProviderStatus;
  onChanged: (status: ProviderStatus) => void;
}) {
  return (
    <main className="provider-setup-page">
      <section className="provider-setup-card" aria-labelledby="provider-setup-title">
        <h1 id="provider-setup-title">Connect an AI provider</h1>
        {status.web_setup_available ? (
          <p>
            No AI model is ready yet. Add an API key for one provider below. The app checks each
            key before saving it.
          </p>
        ) : (
          <p>No AI model is ready yet.</p>
        )}
        <KeyMenu api={apiClient} onChanged={onChanged} status={status} />
      </section>
    </main>
  );
}

export default function ProviderGate({ apiClient, renderApp }: Props) {
  const [status, setStatus] = useState<ProviderStatus | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [providerVersion, setProviderVersion] = useState(0);
  const [isDialogOpen, setIsDialogOpen] = useState(false);
  const [notice, setNotice] = useState<{ kind: "status" | "alert"; text: string } | null>(null);
  const dialogRef = useRef<HTMLDialogElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const isDialogOpenRef = useRef(false);
  isDialogOpenRef.current = isDialogOpen;
  const titleId = useId();

  const loadStatus = useCallback(() => {
    setLoadError(null);
    apiClient
      .getProviderStatus()
      .then(setStatus)
      .catch(() =>
        setLoadError(
          "The app server could not be reached. Check that it is running, then try again.",
        ),
      );
  }, [apiClient]);

  useEffect(loadStatus, [loadStatus]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (isDialogOpen && dialog && !dialog.open) {
      dialog.showModal();
      // Move focus into the dialog: its first control.
      dialog.querySelector<HTMLElement>("button:not([disabled]), input, select")?.focus();
    }
  }, [isDialogOpen]);

  function changed(updated: ProviderStatus) {
    setStatus(updated);
    // Browsers fire "close" later; the dialog may be gone by then (setup page).
    setIsDialogOpen(false);
    dialogRef.current?.close();
    setProviderVersion((version) => version + 1);
  }

  // If the dialog was closed (Esc) while a request ran, its form is gone, so
  // report the outcome here instead of losing it.
  async function reportIfClosed(work: Promise<ProviderStatus>, success: string) {
    try {
      const updated = await work;
      if (!isDialogOpenRef.current) {
        setNotice({ kind: "status", text: success });
      }
      return updated;
    } catch (error) {
      if (!isDialogOpenRef.current) {
        setNotice({ kind: "alert", text: `Error: ${providerErrorDetail(error).message}` });
      }
      throw error;
    }
  }

  function dialogClosed() {
    setIsDialogOpen(false);
    triggerRef.current?.focus();
  }

  if (loadError) {
    return (
      <main className="provider-setup-page">
        <section className="provider-setup-card">
          <h1>Epidemiology Research Agent</h1>
          <p role="alert">Error: {loadError}</p>
          <button className="provider-key-save" onClick={loadStatus} type="button">
            Try again
          </button>
        </section>
      </main>
    );
  }
  if (!status) {
    return (
      <main className="provider-setup-page">
        <p role="status">Loading.</p>
      </main>
    );
  }
  if (status.setup_required) {
    return <SetupPage apiClient={apiClient} onChanged={changed} status={status} />;
  }

  const sidebarFooter = (
    <SidebarUserMenu
      buttonRef={triggerRef}
      onAddApiKey={() => {
        setNotice(null);
        setIsDialogOpen(true);
      }}
    />
  );

  return (
    <>
      {renderApp(sidebarFooter, providerVersion)}
      {notice ? (
        <div className="provider-key-notice">
          <p role={notice.kind}>{notice.text}</p>
          <button onClick={() => setNotice(null)} type="button">
            Dismiss
          </button>
        </div>
      ) : null}
      <dialog
        aria-labelledby={titleId}
        className="provider-key-dialog"
        onClose={dialogClosed}
        ref={dialogRef}
      >
        <h1 id={titleId}>API keys</h1>
        {/* The list only exists while the dialog is open, so a typed key is
            dropped from memory when the dialog closes. */}
        {isDialogOpen ? (
          <KeyMenu
            api={apiClient}
            onChanged={changed}
            report={reportIfClosed}
            status={status}
          />
        ) : null}
        <button
          className="provider-key-close"
          onClick={() => dialogRef.current?.close()}
          type="button"
        >
          Close
        </button>
      </dialog>
    </>
  );
}
