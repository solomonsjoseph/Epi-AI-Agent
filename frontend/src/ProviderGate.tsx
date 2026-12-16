import { useCallback, useEffect, useId, useRef, useState } from "react";
import type { ReactNode } from "react";
import type { ApiClient } from "./apiClient";
import ProviderKeyForm, { providerErrorDetail } from "./ProviderKeyForm";
import type { ProviderStatus } from "./types";

type ProviderApi = Pick<
  ApiClient,
  "getProviderStatus" | "saveBedrockKey" | "removeBedrockKey"
>;

interface Props {
  apiClient: ProviderApi;
  // Renders the app once and keeps it mounted. providerButton opens the key
  // dialog; providerVersion goes up after each key change so the app reloads
  // its model list without losing a draft or an open conversation.
  renderApp: (providerButton: ReactNode, providerVersion: number) => ReactNode;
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
        <h1 id="provider-setup-title">Connect Amazon Bedrock</h1>
        {status.web_setup_available ? (
          <>
            <p>
              No AI model is ready yet. Paste your Amazon Bedrock API key and choose its region.
              The app checks the key before saving it.
            </p>
            <ProviderKeyForm
              onChanged={onChanged}
              onSave={(apiKey, region) => apiClient.saveBedrockKey(apiKey, region)}
              status={status}
            />
          </>
        ) : (
          <p>
            No AI model is ready yet. This app runs in a container, so set BEDROCK_API_KEY and
            BEDROCK_REGION in the container environment, then restart it.
          </p>
        )}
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

  const providerButton = status.web_setup_available ? (
    <button
      className="provider-key-button"
      onClick={() => {
        setNotice(null);
        setIsDialogOpen(true);
      }}
      ref={triggerRef}
      type="button"
    >
      {status.bedrock.configured ? "Bedrock key: saved" : "Bedrock key: not set"}
    </button>
  ) : null;

  return (
    <>
      {renderApp(providerButton, providerVersion)}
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
        <h1 id={titleId}>Amazon Bedrock key</h1>
        {/* The form only exists while the dialog is open, so a typed key is
            dropped from memory when the dialog closes. */}
        {isDialogOpen ? (
          <ProviderKeyForm
            onChanged={changed}
            onRemove={() =>
              reportIfClosed(apiClient.removeBedrockKey(), "The saved Amazon Bedrock key was removed.")
            }
            onSave={(apiKey, region) =>
              reportIfClosed(
                apiClient.saveBedrockKey(apiKey, region),
                "The Amazon Bedrock key was checked and saved. The model list is updated.",
              )
            }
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
