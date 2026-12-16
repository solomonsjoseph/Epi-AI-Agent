import { useRef, type ReactNode } from "react";
import type {
  AttachmentManifestSummary,
  AttachmentUploadError,
} from "./types";

interface Props {
  action: ReactNode;
  disabled: boolean;
  staged: AttachmentManifestSummary[];
  errors: AttachmentUploadError[];
  isUploading: boolean;
  // Set when an upload checker is configured: the paperclip opens the checker's window, where the
  // study ZIP is picked. No file picker of this app opens then.
  onOpenChecker?: () => void;
  // True when the app checked and no upload checker is configured: shows a visible badge.
  checkerOff?: boolean;
  // True until the app knows whether an upload checker is configured.
  attachDisabled?: boolean;
  // The app could not say whether a checker is configured; attaching stays off.
  checkerUnknown?: boolean;
  // The app requires an upload checker and none is configured; attaching stays off.
  checkerRequired?: boolean;
  // Set when the app can download the staged files that passed the upload checker as one ZIP.
  onDownloadPassed?: () => void;
  // Set when the app can download one staged file that passed the upload checker, on its own.
  onDownloadPassedFile?: (attachmentId: string, filename: string) => void;
  // True while that download runs: the button stays off, so one click makes one request.
  downloadingPassed?: boolean;
  onFilesSelected(files: File[]): void;
  onDismissError(index: number): void;
  onRemove(attachmentId: string): Promise<void>;
}

const ACCEPTED_EXTENSIONS =
  ".csv,.tsv,.xls,.xlsx,.json,.xml,.pdf,.docx,.txt,.md,.png,.jpg,.jpeg";

function formatBytes(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${Math.round(bytes / 1024)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function AttachmentComposer({
  action,
  disabled,
  staged,
  errors,
  isUploading,
  onOpenChecker,
  checkerOff = false,
  attachDisabled = false,
  checkerUnknown = false,
  checkerRequired = false,
  onDownloadPassed,
  onDownloadPassedFile,
  downloadingPassed = false,
  onFilesSelected,
  onDismissError,
  onRemove,
}: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const checkerOn = onOpenChecker !== undefined;

  return (
    <section
      aria-label="Message attachments"
      className="attachment-composer"
    >
      <input
        accept={ACCEPTED_EXTENSIONS}
        aria-hidden="true"
        className="attachment-composer-input"
        data-testid="attachment-file-input"
        disabled={disabled || attachDisabled}
        multiple
        onChange={(event) => {
          const files = Array.from(event.target.files ?? []);
          if (files.length) {
            onFilesSelected(files);
          }
          event.target.value = "";
        }}
        ref={inputRef}
        type="file"
      />
      {isUploading ? (
        <p className="attachment-uploading" aria-live="polite">
          Uploading attachments…
        </p>
      ) : null}
      {staged.length ? (
        <ul className="attachment-composer-list">
          {staged.map((attachment) => (
            <li className="attachment-composer-chip" key={attachment.id}>
              <span>{attachment.filename}</span>
              <span>
                {attachment.kind} · {formatBytes(attachment.byte_size)} ·{" "}
                {attachment.status}
              </span>
              {attachment.deidentified ? (
                <span
                  className="upload-checker-badge deidentified-badge"
                  title="Passed the upload checker, which can miss some identifiers, names especially."
                >
                  Passed upload checker
                </span>
              ) : null}
              <div className="attachment-chip-actions">
                {onDownloadPassedFile && attachment.deidentified ? (
                  <button
                    aria-label={`Download ${attachment.filename}`}
                    className="attachment-download-one"
                    disabled={disabled || downloadingPassed}
                    onClick={() => onDownloadPassedFile(attachment.id, attachment.filename)}
                    title="Download this file, as this app holds it, under its own name."
                    type="button"
                  >
                    <svg
                      aria-hidden="true"
                      focusable="false"
                      height="14"
                      viewBox="0 0 16 16"
                      width="14"
                    >
                      <path
                        d="M8 2v8M4.5 7 8 10.5 11.5 7M3 13.5h10"
                        fill="none"
                        stroke="currentColor"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth="1.6"
                      />
                    </svg>
                  </button>
                ) : null}
                <button
                  aria-label={`Remove ${attachment.filename}`}
                  className="attachment-remove-one"
                  disabled={disabled}
                  onClick={() => void onRemove(attachment.id)}
                  title="Remove this file from the message"
                  type="button"
                >
                  {"\u00d7"}
                </button>
              </div>
            </li>
          ))}
        </ul>
      ) : null}
      {onDownloadPassed && staged.some((attachment) => attachment.deidentified) ? (
        <button
          aria-busy={downloadingPassed}
          className="attachment-download-passed"
          disabled={disabled || downloadingPassed}
          onClick={onDownloadPassed}
          title="Saves the files that passed the upload checker, as this app holds them, as one ZIP."
          type="button"
        >
          Download passed files
        </button>
      ) : null}
      {errors.length ? (
        <ul className="attachment-composer-errors" role="alert">
          {errors.map((uploadError, index) => (
            <li
              className="attachment-status-error"
              key={`${uploadError.filename}-${uploadError.code}-${index}`}
            >
              <span>
                {uploadError.filename}: {uploadError.message}
              </span>
              <button
                aria-label={`Dismiss upload error for ${uploadError.filename}`}
                disabled={disabled}
                onClick={() => onDismissError(index)}
                type="button"
              >
                Dismiss
              </button>
            </li>
          ))}
        </ul>
      ) : null}
      <div className="message-form-actions">
        <div className="message-form-primary-actions">
          <button
            aria-label={checkerOn ? "Attach a study ZIP" : "Attach files"}
            className="attachment-composer-picker"
            disabled={disabled || attachDisabled}
            onClick={() => (onOpenChecker ? onOpenChecker() : inputRef.current?.click())}
            title={checkerOn ? "Attach a study ZIP" : "Attach files"}
            type="button"
          >
            <svg
              aria-hidden="true"
              className="attachment-paperclip-icon"
              fill="none"
              viewBox="0 0 24 24"
            >
              <path
                d="m18.375 12.739-7.318 7.318a4.5 4.5 0 0 1-6.364-6.364l8.025-8.025a3 3 0 1 1 4.243 4.243l-8.025 8.025a1.5 1.5 0 0 1-2.121-2.121l7.318-7.318"
                stroke="currentColor"
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth="1.8"
              />
            </svg>
          </button>
          {checkerOff ? (
            <span
              className="upload-checker-badge"
              role="status"
              title="No PHI checker is configured: attached files are not checked for protected health information before they reach the assistant."
            >
              PHI checker: off
            </span>
          ) : null}
          {checkerUnknown ? (
            <span
              className="upload-checker-badge"
              role="status"
              title="The app could not report its upload settings. Attaching stays off and the check is retried."
            >
              Attaching unavailable, retrying
            </span>
          ) : null}
          {checkerRequired ? (
            <span
              className="upload-checker-badge"
              role="status"
              title="This app requires an upload checker to check files for protected health information, and none is configured yet."
            >
              Uploads are disabled until the upload checker is configured
            </span>
          ) : null}
          {action}
        </div>
      </div>
    </section>
  );
}
