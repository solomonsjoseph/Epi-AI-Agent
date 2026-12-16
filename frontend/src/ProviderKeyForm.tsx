import { useId, useRef, useState } from "react";
import type { FormEvent } from "react";
import { ApiError } from "./apiClient";
import type { KeyProvider, ProviderErrorDetail, ProviderStatus } from "./types";

// Mirrors utils/provider_setup.py. The server checks again; this only gives
// faster, clearer feedback before a network round trip.
export const BEDROCK_KEY_MAX_LENGTH = 8192;
const KEY_PATTERN = /^[A-Za-z0-9+/=_.~:-]+$/;
const REGION_PATTERN = /^[a-z]{2}(?:-[a-z]+)+-[0-9]+$/;

export const BEDROCK_REGIONS = [
  "us-east-1",
  "us-east-2",
  "us-west-1",
  "us-west-2",
  "us-gov-east-1",
  "us-gov-west-1",
  "ca-central-1",
  "sa-east-1",
  "eu-central-1",
  "eu-central-2",
  "eu-west-1",
  "eu-west-2",
  "eu-west-3",
  "eu-north-1",
  "eu-south-1",
  "eu-south-2",
  "il-central-1",
  "me-central-1",
  "ap-south-1",
  "ap-south-2",
  "ap-northeast-1",
  "ap-northeast-2",
  "ap-northeast-3",
  "ap-southeast-1",
  "ap-southeast-2",
  "ap-southeast-3",
  "ap-southeast-4",
];

export type FormProvider = KeyProvider | "bedrock";

export const PROVIDER_LABELS: Record<FormProvider, string> = {
  openai: "OpenAI",
  anthropic: "Anthropic",
  openrouter: "OpenRouter",
  bedrock: "Amazon Bedrock",
};

type Field = "api_key" | "region";
type FieldErrors = Partial<Record<Field, string>>;

interface Props {
  provider: FormProvider;
  status: ProviderStatus;
  // region is only sent for Amazon Bedrock.
  onSave: (apiKey: string, region: string) => Promise<ProviderStatus>;
  onChanged: (status: ProviderStatus) => void;
  // Closes the form without saving; its typed key goes with it.
  onCancel: () => void;
}

function trimPasted(value: string): string {
  const trimmed = value.trim();
  const quote = trimmed[0];
  if (trimmed.length >= 2 && (quote === '"' || quote === "'") && trimmed.endsWith(quote)) {
    return trimmed.slice(1, -1).trim();
  }
  return trimmed;
}

function checkKey(value: string, label: string): string | null {
  const key = trimPasted(value);
  if (!key) {
    return `Paste your ${label} API key.`;
  }
  if (key.length > BEDROCK_KEY_MAX_LENGTH) {
    return `The key is longer than ${BEDROCK_KEY_MAX_LENGTH} characters. Check that you copied only the key.`;
  }
  if (!KEY_PATTERN.test(key)) {
    return `The key contains characters an ${label} API key never has, such as spaces or control characters. Copy the key again.`;
  }
  return null;
}

// The server ends a public message with " Error: CODE"; every error line here
// already starts with "Error:", so the code suffix is dropped from the text.
// The code itself stays in ProviderErrorDetail.code.
const CODE_SUFFIX = /\s*Error: [A-Z][A-Z0-9_]*\.?\s*$/;

function withoutCodeSuffix(message: string): string {
  const stripped = message.replace(CODE_SUFFIX, "");
  // A message that was only a code keeps it, so the line is never empty.
  return stripped || message;
}

export function providerErrorDetail(error: unknown): ProviderErrorDetail {
  if (error instanceof ApiError) {
    const detail = error.detail;
    if (
      detail &&
      typeof detail === "object" &&
      typeof (detail as ProviderErrorDetail).message === "string"
    ) {
      const { code, field, message } = detail as ProviderErrorDetail;
      return {
        code: typeof code === "string" ? code : "REQUEST_FAILED",
        field: field === "api_key" || field === "region" || field === "endpoint_id" ? field : null,
        message: withoutCodeSuffix(message),
      };
    }
    return {
      code: "REQUEST_FAILED",
      field: null,
      message: `The server answered with status ${error.status}. Try again.`,
    };
  }
  return {
    code: "NETWORK_FAILED",
    field: null,
    message: "The app server could not be reached. Check that it is running, then try again.",
  };
}

function currentKeyText(provider: FormProvider, status: ProviderStatus): string {
  if (provider === "bedrock") {
    const bedrock = status.bedrock;
    const region = bedrock.region ?? "an unknown region";
    if (!bedrock.configured) {
      return "No Amazon Bedrock key is saved yet.";
    }
    return bedrock.state === "working"
      ? `A key is saved for ${region} and works. Paste a new key to replace it.`
      : `The saved key for ${region} did not work. Paste a new key to replace it.`;
  }
  const row = status.providers[provider];
  const label = PROVIDER_LABELS[provider];
  if (!row.configured) {
    return `No ${label} key is saved yet.`;
  }
  return row.state === "working"
    ? "A key is saved and works. Paste a new key to replace it."
    : "The saved key did not work. Paste a new key to replace it.";
}

export default function ProviderKeyForm({ provider, status, onSave, onChanged, onCancel }: Props) {
  const label = PROVIDER_LABELS[provider];
  const isBedrock = provider === "bedrock";
  const id = useId();
  const keyId = `${id}-key`;
  const keyHintId = `${id}-key-hint`;
  const keyErrorId = `${id}-key-error`;
  const regionId = `${id}-region`;
  const regionErrorId = `${id}-region-error`;
  const keyInputRef = useRef<HTMLInputElement>(null);
  const regionSelectRef = useRef<HTMLSelectElement>(null);
  const savedRegion = status.bedrock.region;
  // A region from the shell or the shared config file wins at the next start,
  // so the form uses it as it is.
  const isRegionLocked = status.bedrock.region_source === "environment" && savedRegion !== null;
  const regions =
    savedRegion && !BEDROCK_REGIONS.includes(savedRegion)
      ? [savedRegion, ...BEDROCK_REGIONS]
      : BEDROCK_REGIONS;

  // The typed key lives only in this component, which exists only while its
  // row is open in the dialog or setup page; closing either drops it.
  const [apiKey, setApiKey] = useState("");
  const [isKeyVisible, setIsKeyVisible] = useState(false);
  const [region, setRegion] = useState(savedRegion ?? "us-east-1");
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({});
  const [formError, setFormError] = useState<string | null>(null);
  const [isWorking, setIsWorking] = useState(false);
  const [progress, setProgress] = useState("");

  function focusField(field: Field) {
    (field === "api_key" ? keyInputRef : regionSelectRef).current?.focus();
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (isWorking) {
      return;
    }
    const errors: FieldErrors = {};
    const keyProblem = checkKey(apiKey, label);
    if (keyProblem) {
      errors.api_key = keyProblem;
    }
    if (isBedrock && !REGION_PATTERN.test(region)) {
      errors.region = "Choose the AWS region of the key, such as us-east-1.";
    }
    setFieldErrors(errors);
    setFormError(null);
    if (errors.api_key || errors.region) {
      setProgress("");
      focusField(errors.api_key ? "api_key" : "region");
      return;
    }

    setIsWorking(true);
    setProgress(`Checking the key with ${label}. This takes a few seconds.`);
    try {
      const updated = await onSave(trimPasted(apiKey), region);
      setApiKey("");
      setProgress("Key checked and saved. The model list is updated.");
      onChanged(updated);
    } catch (saveError) {
      const detail = providerErrorDetail(saveError);
      // Drop the rejected key from memory and the field; the user pastes again.
      setApiKey("");
      setProgress("");
      if (detail.field === "api_key" || (detail.field === "region" && isBedrock)) {
        setFieldErrors({ [detail.field]: detail.message });
        focusField(detail.field);
      } else {
        setFormError(detail.message);
      }
    } finally {
      setIsWorking(false);
    }
  }

  const keyDescribedBy = fieldErrors.api_key ? `${keyHintId} ${keyErrorId}` : keyHintId;

  return (
    <form
      action={`/api/providers/${provider}`}
      className="provider-key-form"
      method="post"
      noValidate
      onSubmit={submit}
    >
      <p className="provider-key-current">{currentKeyText(provider, status)}</p>

      <div className="provider-key-field">
        <label htmlFor={keyId}>{label} API key</label>
        <div className="provider-key-input-row">
          <input
            aria-describedby={keyDescribedBy}
            aria-invalid={fieldErrors.api_key ? "true" : "false"}
            autoCapitalize="none"
            autoComplete="new-password"
            autoCorrect="off"
            autoFocus
            className="provider-key-input"
            id={keyId}
            name="api_key"
            onChange={(event) => {
              setApiKey(event.target.value);
              if (fieldErrors.api_key) {
                setFieldErrors((current) => ({ ...current, api_key: undefined }));
              }
            }}
            ref={keyInputRef}
            required
            spellCheck={false}
            type={isKeyVisible ? "text" : "password"}
            value={apiKey}
          />
          <button
            aria-controls={keyId}
            aria-pressed={isKeyVisible}
            className="provider-key-reveal"
            onClick={() => setIsKeyVisible((visible) => !visible)}
            type="button"
          >
            {isKeyVisible ? "Hide key" : "Show key"}
          </button>
        </div>
        <p className="provider-key-hint" id={keyHintId}>
          {isBedrock
            ? `Paste the whole key. Long short-term keys work here (up to ${BEDROCK_KEY_MAX_LENGTH} characters). The key is checked by listing models, then saved in this app.`
            : `Paste the whole key. The key is checked with ${label}, then saved in this app.`}
        </p>
        {fieldErrors.api_key ? (
          <p className="provider-key-error" id={keyErrorId}>
            <span aria-hidden="true">! </span>
            Error: {fieldErrors.api_key}
          </p>
        ) : null}
      </div>

      {isBedrock ? (
        <div className="provider-key-field">
          <label htmlFor={regionId}>AWS region of the key</label>
          <select
            aria-describedby={
              [isRegionLocked ? `${regionId}-locked` : "", fieldErrors.region ? regionErrorId : ""]
                .filter(Boolean)
                .join(" ") || undefined
            }
            disabled={isRegionLocked}
            aria-invalid={fieldErrors.region ? "true" : "false"}
            id={regionId}
            name="region"
            onChange={(event) => {
              setRegion(event.target.value);
              if (fieldErrors.region) {
                setFieldErrors((current) => ({ ...current, region: undefined }));
              }
            }}
            ref={regionSelectRef}
            required
            value={region}
          >
            {regions.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
          {isRegionLocked ? (
            <p className="provider-key-hint" id={`${regionId}-locked`}>
              The region is set in the environment, so the key is checked for {savedRegion}.
              Change the region where it is set.
            </p>
          ) : null}
          {fieldErrors.region ? (
            <p className="provider-key-error" id={regionErrorId}>
              <span aria-hidden="true">! </span>
              Error: {fieldErrors.region}
            </p>
          ) : null}
        </div>
      ) : null}

      {formError ? (
        <p className="provider-key-error" role="alert">
          <span aria-hidden="true">! </span>
          Error: {formError}
        </p>
      ) : null}
      <div className="provider-key-actions">
        <button className="provider-key-save" disabled={isWorking} type="submit">
          Check and save key
        </button>
        {/* Disabled during a check: the row must stay to show a refusal. */}
        <button
          className="provider-key-cancel"
          disabled={isWorking}
          onClick={onCancel}
          type="button"
        >
          Cancel
        </button>
        {/* Beside the button, not a form row of its own: an empty row would
            leave a gap above the button. Always mounted, so it is announced. */}
        <p className="provider-key-progress" role="status">
          {progress}
        </p>
      </div>
    </form>
  );
}
