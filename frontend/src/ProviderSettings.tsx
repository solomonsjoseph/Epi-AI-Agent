import { useId, useRef, useState } from "react";
import type { ApiClient } from "./apiClient";
import ProviderKeyForm, { PROVIDER_LABELS, providerErrorDetail } from "./ProviderKeyForm";
import type { FormProvider } from "./ProviderKeyForm";
import type { KeySource, ProviderState, ProviderStatus, StoreLocation } from "./types";

export type ProviderApi = Pick<
  ApiClient,
  | "getProviderStatus"
  | "saveBedrockKey"
  | "removeBedrockKey"
  | "saveProviderKey"
  | "removeProviderKey"
  | "moveKeyToKeychain"
  | "setCompatibleEndpoint"
>;

// Wraps each change so its outcome is reported outside the dialog, which
// closes on success (see ProviderGate). success builds the confirmation from
// the status the server returned; it never holds key text. Without a report
// the work is passed through.
export type ReportChange = (
  work: Promise<ProviderStatus>,
  success: (updated: ProviderStatus) => string,
) => Promise<ProviderStatus>;

interface Props {
  api: ProviderApi;
  status: ProviderStatus;
  onChanged: (status: ProviderStatus) => void;
  report?: ReportChange;
}

// The terminal menu's order: OpenAI, Anthropic, OpenRouter, then Bedrock.
const KEY_ROWS: FormProvider[] = ["openai", "anthropic", "openrouter", "bedrock"];

const passThrough: ReportChange = (work) => work;

function rowStatus(status: ProviderStatus, provider: FormProvider) {
  if (provider === "bedrock") {
    return { ...status.bedrock, hint: null };
  }
  return { hint: null, ...status.providers[provider] };
}

const SAVED_IN: Record<StoreLocation, string> = {
  keychain: "Saved in your computer's keychain",
  file: "Saved in a protected file",
};

const SAVED_TO: Record<StoreLocation, string> = {
  keychain: " in your computer's keychain",
  file: " in a protected file",
};

// The confirmation after a save, naming where the server says the key is.
export function savedText(provider: FormProvider, updated: ProviderStatus): string {
  const storedIn = rowStatus(updated, provider).stored_in;
  return `${PROVIDER_LABELS[provider]} key saved${storedIn ? SAVED_TO[storedIn] : ""}.`;
}

export function sourceText(
  source: KeySource,
  state: ProviderState,
  storedIn?: StoreLocation | null,
): string {
  if (source === "none") {
    return "Not set";
  }
  const where =
    source === "app store"
      ? (storedIn ? SAVED_IN[storedIn] : "Saved in this app")
      : "Set in the environment, read-only";
  return `${where}. ${state === "working" ? "Works." : "Did not work."}`;
}

function KeyRow({
  provider,
  status,
  isOpen,
  onToggle,
  onClose,
  onChanged,
  api,
  report,
}: {
  provider: FormProvider;
  status: ProviderStatus;
  isOpen: boolean;
  onToggle: () => void;
  onClose: () => void;
  onChanged: (status: ProviderStatus) => void;
  api: ProviderApi;
  report: ReportChange;
}) {
  const id = useId();
  const label = PROVIDER_LABELS[provider];
  const row = rowStatus(status, provider);
  const [isConfirmingRemove, setIsConfirmingRemove] = useState(false);
  const [isWorking, setIsWorking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const toggleRef = useRef<HTMLButtonElement>(null);
  const canChange = status.web_setup_available && row.source !== "environment";
  // Only a key this app keeps in the protected file, and only when a keychain works.
  const canMove =
    canChange && row.stored_in === "file" && status.key_store?.keychain_available === true;
  const regionText =
    provider === "bedrock" && row.configured && status.bedrock.region
      ? ` Region ${status.bedrock.region}.`
      : "";

  async function remove() {
    if (isWorking) {
      return;
    }
    setIsWorking(true);
    setError(null);
    try {
      const work =
        provider === "bedrock" ? api.removeBedrockKey() : api.removeProviderKey(provider);
      const updated = await report(work, () => `${label} key removed.`);
      setIsConfirmingRemove(false);
      onChanged(updated);
    } catch (removeError) {
      setError(providerErrorDetail(removeError).message);
    } finally {
      setIsWorking(false);
    }
  }

  async function moveToKeychain() {
    if (isWorking) {
      return;
    }
    setIsWorking(true);
    setError(null);
    try {
      const updated = await report(
        api.moveKeyToKeychain(provider),
        () => `${label} key moved to your computer's keychain.`,
      );
      onChanged(updated);
    } catch (moveError) {
      setError(providerErrorDetail(moveError).message);
    } finally {
      setIsWorking(false);
    }
  }

  // Cancel unmounts the form and its focused button: focus goes back to the
  // row button, which stays.
  function cancel() {
    onClose();
    toggleRef.current?.focus();
  }

  function save(apiKey: string, region: string) {
    const work =
      provider === "bedrock"
        ? api.saveBedrockKey(apiKey, region)
        : api.saveProviderKey(provider, apiKey);
    return report(work, (updated) => savedText(provider, updated));
  }

  return (
    <section aria-labelledby={`${id}-name`} className="provider-row">
      <div className="provider-row-head">
        <h2 id={`${id}-name`}>{label}</h2>
        <p className={`provider-row-state provider-state-${row.state}`}>
          {sourceText(row.source, row.state, row.stored_in)}
          {regionText}
        </p>
      </div>
      {row.configured && row.hint ? <p className="provider-key-hint">{row.hint}</p> : null}
      {status.web_setup_available && row.source === "environment" ? (
        <p className="provider-key-hint">
          Change it where it is set (your shell or the shared config file), then restart the app.
        </p>
      ) : null}
      {canChange ? (
        <div className="provider-key-actions">
          <button
            aria-controls={isOpen ? `${id}-form` : undefined}
            aria-expanded={isOpen}
            className="provider-row-toggle"
            disabled={isWorking}
            onClick={onToggle}
            ref={toggleRef}
            type="button"
          >
            {isOpen ? "Close form" : row.configured ? "Replace key" : "Add key"}
          </button>
          {row.configured && !isConfirmingRemove ? (
            <button
              className="provider-key-remove"
              disabled={isWorking}
              onClick={() => setIsConfirmingRemove(true)}
              type="button"
            >
              Remove saved key
            </button>
          ) : null}
          {canMove && !isConfirmingRemove ? (
            <button
              className="provider-row-toggle"
              disabled={isWorking}
              onClick={() => void moveToKeychain()}
              type="button"
            >
              Move to keychain
            </button>
          ) : null}
        </div>
      ) : null}
      {canChange && isConfirmingRemove ? (
        <div className="provider-key-confirm" role="group" aria-labelledby={`${id}-confirm`}>
          <p id={`${id}-confirm`}>
            Remove the saved key? {label} models stop working until you save a new key. If no
            other provider works, sending stays off until you add a key; your draft is kept.
          </p>
          <button
            autoFocus
            className="provider-key-cancel"
            disabled={isWorking}
            onClick={() => setIsConfirmingRemove(false)}
            type="button"
          >
            Keep the key
          </button>
          <button
            className="provider-key-remove"
            disabled={isWorking}
            onClick={() => void remove()}
            type="button"
          >
            Yes, remove the key
          </button>
        </div>
      ) : null}
      {error ? (
        <p className="provider-key-error" role="alert">
          <span aria-hidden="true">! </span>
          Error: {error}
        </p>
      ) : null}
      {canChange && isOpen ? (
        <div id={`${id}-form`}>
          <ProviderKeyForm
            onCancel={cancel}
            onChanged={onChanged}
            onSave={save}
            provider={provider}
            status={status}
          />
        </div>
      ) : null}
    </section>
  );
}

function CompatibleRow({
  status,
  onChanged,
  api,
  report,
}: {
  status: ProviderStatus;
  onChanged: (status: ProviderStatus) => void;
  api: ProviderApi;
  report: ReportChange;
}) {
  const id = useId();
  const compatible = status.compatible;
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const canChange = status.web_setup_available && compatible.source !== "environment";

  async function toggle(endpointId: string, enable: boolean) {
    if (busyId) {
      return;
    }
    setBusyId(endpointId);
    setError(null);
    try {
      const updated = await report(
        api.setCompatibleEndpoint(endpointId, enable),
        () =>
          enable
            ? "The compatible endpoint was checked and enabled. The model list is updated."
            : "The compatible endpoint was disabled.",
      );
      onChanged(updated);
    } catch (toggleError) {
      setError(providerErrorDetail(toggleError).message);
    } finally {
      setBusyId(null);
    }
  }

  return (
    <section aria-labelledby={`${id}-name`} className="provider-row">
      <div className="provider-row-head">
        <h2 id={`${id}-name`}>Compatible endpoint</h2>
        <p className="provider-row-state">
          {compatible.source === "environment" ? "Chosen in the environment, read-only." : "Beta."}
        </p>
      </div>
      {compatible.endpoints.length === 0 ? (
        <p className="provider-key-hint">{compatible.hint}</p>
      ) : (
        <ul className="provider-endpoint-list">
          {compatible.endpoints.map((endpoint) => (
            <li className="provider-endpoint" key={endpoint.id}>
              <span className="provider-endpoint-name">
                {endpoint.label} <span className="provider-endpoint-id">({endpoint.id})</span>
              </span>
              <span className={`provider-row-state provider-state-${endpoint.state}`}>
                {endpoint.enabled
                  ? endpoint.state === "working"
                    ? "Enabled. Works."
                    : "Enabled. Did not work."
                  : "Not enabled"}
              </span>
              {canChange ? (
                <button
                  aria-label={`${endpoint.enabled ? "Disable" : "Enable"} ${endpoint.label}`}
                  className={endpoint.enabled ? "provider-key-remove" : "provider-row-toggle"}
                  disabled={busyId !== null}
                  onClick={() => void toggle(endpoint.id, !endpoint.enabled)}
                  type="button"
                >
                  {busyId === endpoint.id
                    ? "Checking"
                    : endpoint.enabled
                      ? "Disable"
                      : "Enable"}
                </button>
              ) : null}
            </li>
          ))}
        </ul>
      )}
      {compatible.endpoints.length > 0 ? (
        <p className="provider-key-hint">
          Endpoints come from config/custom_models.json. Enabling one replaces the endpoint in use,
          as the terminal menu does.
        </p>
      ) : null}
      {error ? (
        <p className="provider-key-error" role="alert">
          <span aria-hidden="true">! </span>
          Error: {error}
        </p>
      ) : null}
    </section>
  );
}

export default function ProviderSettings({ api, status, onChanged, report = passThrough }: Props) {
  // One open key form at a time; closing a row drops what was typed in it.
  const [openRow, setOpenRow] = useState<FormProvider | null>(null);

  function changed(updated: ProviderStatus) {
    setOpenRow(null);
    onChanged(updated);
  }

  return (
    <div className="provider-settings">
      {status.web_setup_available ? (
        status.key_store ? (
          <p className="provider-key-hint provider-store-note">
            {status.key_store.message}
            {status.key_store.notice ? ` ${status.key_store.notice}` : null}
          </p>
        ) : null
      ) : (
        <p className="provider-container-note">
          This app reads provider keys from the environment it runs in (a container or a cloud
          platform), so set them there (for example OPENAI_API_KEY, or BEDROCK_API_KEY and
          BEDROCK_REGION), then restart it.
        </p>
      )}
      {KEY_ROWS.map((provider) => (
        <KeyRow
          api={api}
          isOpen={openRow === provider}
          key={provider}
          onChanged={changed}
          onClose={() => setOpenRow(null)}
          onToggle={() => setOpenRow((current) => (current === provider ? null : provider))}
          provider={provider}
          report={report}
          status={status}
        />
      ))}
      <CompatibleRow api={api} onChanged={changed} report={report} status={status} />
    </div>
  );
}
