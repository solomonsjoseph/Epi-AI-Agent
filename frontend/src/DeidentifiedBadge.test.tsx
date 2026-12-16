import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import AttachmentComposer from "./AttachmentComposer";
import MessageAttachment from "./MessageAttachment";
import type { AttachmentManifestSummary, ConversationAttachment } from "./types";

function staged(deidentified?: boolean): AttachmentManifestSummary {
  return {
    id: "attachment-" + "0".repeat(32),
    filename: "dataset_1.csv",
    kind: "tabular",
    mime: "text/csv",
    byte_size: 120,
    status: "staged",
    ...(deidentified === undefined ? {} : { deidentified }),
  };
}

function renderComposer(
  attachment: AttachmentManifestSummary,
  onDownloadPassed?: () => void,
  disabled = false,
  downloadingPassed = false,
  onDownloadPassedFile?: (id: string, name: string) => void,
) {
  return render(
    <AttachmentComposer
      action={null}
      disabled={disabled}
      downloadingPassed={downloadingPassed}
      errors={[]}
      isUploading={false}
      onDismissError={vi.fn()}
      onDownloadPassed={onDownloadPassed}
      onDownloadPassedFile={onDownloadPassedFile}
      onFilesSelected={vi.fn()}
      onRemove={vi.fn(async () => undefined)}
      staged={[attachment]}
    />,
  );
}

function sent(deidentified?: boolean): ConversationAttachment {
  return {
    id: "attachment-" + "1".repeat(32),
    kind: "tabular",
    label: "dataset_1.csv",
    filename: "dataset_1.csv",
    mime: "text/csv",
    byte_size: 120,
    relationship: "input",
    origin_message_id: null,
    ...(deidentified === undefined ? {} : { deidentified }),
  };
}

function renderCard(attachment: ConversationAttachment) {
  // The download button loads lazily; a load that never settles keeps the test quiet.
  return render(
    <MessageAttachment
      attachment={attachment}
      fetchAttachmentBlob={vi.fn(() => new Promise<Blob>(() => undefined))}
      getDatasetPreview={vi.fn()}
      getDatasetSchema={vi.fn()}
    />,
  );
}

describe("Passed upload checker badge", () => {
  it("shows on a composer chip for a file from the upload checker", () => {
    renderComposer(staged(true));
    const badge = screen.getByText("Passed upload checker");
    expect(badge.className).toContain("upload-checker-badge");
    expect(badge.getAttribute("title")).toContain("can miss some identifiers");
  });

  it("comes with one Download passed files button for the files from the upload checker", () => {
    const onDownloadPassed = vi.fn();
    renderComposer(staged(true), onDownloadPassed);
    const button = screen.getByRole("button", { name: "Download passed files" });
    expect(button.getAttribute("title")).toContain("as one ZIP");
    fireEvent.click(button);
    expect(onDownloadPassed).toHaveBeenCalledTimes(1);
  });

  it("gives each passed file its own Download button, named for the file, and none to a plain upload", () => {
    const one = vi.fn();
    const passed = renderComposer(staged(true), undefined, false, false, one);
    fireEvent.click(screen.getByRole("button", { name: "Download dataset_1.csv" }));
    expect(one).toHaveBeenCalledWith("attachment-" + "0".repeat(32), "dataset_1.csv");
    passed.unmount();
    const plain = renderComposer(staged(false), undefined, false, false, one);
    expect(screen.queryByRole("button", { name: "Download dataset_1.csv" })).toBeNull();
    plain.unmount();
    const noHandler = renderComposer(staged(true));
    expect(screen.queryByRole("button", { name: "Download dataset_1.csv" })).toBeNull();
    noHandler.unmount();
    renderComposer(staged(true), undefined, false, true, one);  // a download already running
    expect((screen.getByRole("button", { name: "Download dataset_1.csv" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("puts a small download icon and an x side by side in one actions group, so neither hides the other", () => {
    renderComposer(staged(true), undefined, false, false, vi.fn());
    const download = screen.getByRole("button", { name: "Download dataset_1.csv" });
    const remove = screen.getByRole("button", { name: "Remove dataset_1.csv" });
    expect(download.parentElement).toBe(remove.parentElement);
    expect(download.parentElement?.className).toBe("attachment-chip-actions");
    expect(remove.textContent).toBe("\u00d7");
    expect(download.textContent).toBe("");
    expect(download.querySelector("svg")?.getAttribute("aria-hidden")).toBe("true");
  });

  it("offers no download for plain uploads, without a handler, or while the app is busy", () => {
    const plain = renderComposer(staged(false), vi.fn());
    expect(screen.queryByRole("button", { name: "Download passed files" })).toBeNull();
    plain.unmount();
    const noHandler = renderComposer(staged(true));
    expect(screen.queryByRole("button", { name: "Download passed files" })).toBeNull();
    noHandler.unmount();
    const busy = renderComposer(staged(true), vi.fn(), true);
    expect(
      (screen.getByRole("button", { name: "Download passed files" }) as HTMLButtonElement).disabled,
    ).toBe(true);
    busy.unmount();
    renderComposer(staged(true), vi.fn(), false, true);  // a download already running
    const running = screen.getByRole("button", { name: "Download passed files" }) as HTMLButtonElement;
    expect(running.disabled).toBe(true);
    expect(running.getAttribute("aria-busy")).toBe("true");
  });

  it("does not show on a composer chip for a plain upload", () => {
    renderComposer(staged(false));
    expect(screen.queryByText("Passed upload checker")).toBeNull();
    renderComposer(staged());
    expect(screen.queryByText("Passed upload checker")).toBeNull();
  });

  it("shows on the message attachment card for a file from the upload checker", () => {
    renderCard(sent(true));
    expect(screen.getByText("dataset_1.csv")).toBeTruthy();
    expect(screen.getByText("Passed upload checker").className).toContain("upload-checker-badge");
  });

  it("does not show on the message attachment card for a plain upload", () => {
    renderCard(sent(false));
    expect(screen.queryByText("Passed upload checker")).toBeNull();
    renderCard(sent());
    expect(screen.queryByText("Passed upload checker")).toBeNull();
  });
});
