import type {
  ApiThreadState,
  AttachmentUploadResult,
  UploadPlugInfo,
  UploadPlugUnconfigured,
  CompletedAnalysisResult,
  DatasetPreview,
  DatasetProvenance,
  DatasetSchemaResponse,
  ResumeInterruptPayload,
  RuntimeInfo,
  RuntimeOptions,
  RuntimeSettings,
  ConversationSummary,
  KeyProvider,
  ProviderStatus,
  TablePreview,
} from "./types";

type FetchImpl = typeof fetch;

interface CreateThreadResponse {
  thread_id: string;
}

export interface CreateApiClientOptions {
  apiBase?: string;
  fetchImpl?: FetchImpl;
}

export class ApiError extends Error {
  status: number;
  detail?: unknown;

  constructor(status: number, detail?: unknown) {
    super(`API request failed with status ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

function apiUrl(apiBase: string, path: string) {
  return `${apiBase.replace(/\/+$/, "")}${path}`;
}

function pathParam(value: string) {
  return encodeURIComponent(value);
}

async function parseJsonResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    throw new ApiError(response.status, await responseDetail(response));
  }

  return (await response.json()) as T;
}

async function responseDetail(response: Response): Promise<unknown> {
  try {
    const body = (await response.json()) as unknown;
    if (body && typeof body === "object" && "detail" in body) {
      return (body as { detail: unknown }).detail;
    }
  } catch {
    return undefined;
  }

  return undefined;
}

function jsonPostInit(body: unknown): RequestInit {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

export async function createThread(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  modelName?: string,
): Promise<CreateThreadResponse> {
  const init = modelName
    ? jsonPostInit({ model_name: modelName })
    : { method: "POST" };
  const response = await fetchImpl(
    apiUrl(apiBase, "/api/threads"),
    init,
  );
  return parseJsonResponse<CreateThreadResponse>(response);
}

export async function listConversations(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
): Promise<{ items: ConversationSummary[] }> {
  return parseJsonResponse(await fetchImpl(apiUrl(apiBase, "/api/conversations")));
}

export async function renameConversation(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
  title: string,
): Promise<ConversationSummary> {
  return parseJsonResponse(await fetchImpl(
    apiUrl(apiBase, `/api/conversations/${pathParam(threadId)}`),
    { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title }) },
  ));
}

export async function markConversationOpened(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
): Promise<ConversationSummary> {
  return parseJsonResponse(await fetchImpl(
    apiUrl(apiBase, `/api/conversations/${pathParam(threadId)}/open`),
    { method: "POST" },
  ));
}

export async function archiveConversation(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
): Promise<ConversationSummary> {
  return parseJsonResponse(await fetchImpl(
    apiUrl(apiBase, `/api/conversations/${pathParam(threadId)}/archive`),
    { method: "POST" },
  ));
}

export async function restoreConversation(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
): Promise<ConversationSummary> {
  return parseJsonResponse(await fetchImpl(
    apiUrl(apiBase, `/api/conversations/${pathParam(threadId)}/restore`),
    { method: "POST" },
  ));
}

export async function deleteConversation(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
): Promise<void> {
  const response = await fetchImpl(
    apiUrl(apiBase, `/api/conversations/${pathParam(threadId)}`),
    { method: "DELETE" },
  );
  if (!response.ok) {
    throw new ApiError(response.status, await responseDetail(response));
  }
}

export async function getRuntimeInfo(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
): Promise<RuntimeInfo> {
  const response = await fetchImpl(apiUrl(apiBase, "/api/runtime"));
  return parseJsonResponse<RuntimeInfo>(response);
}

export async function getRuntimeOptions(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
): Promise<RuntimeOptions> {
  const response = await fetchImpl(apiUrl(apiBase, "/api/runtime/options"));
  return parseJsonResponse<RuntimeOptions>(response);
}

export async function resetThread(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
): Promise<CreateThreadResponse> {
  const response = await fetchImpl(
    apiUrl(apiBase, `/api/threads/${pathParam(threadId)}/reset`),
    { method: "POST" },
  );
  return parseJsonResponse<CreateThreadResponse>(response);
}

export async function getThreadState(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
): Promise<ApiThreadState> {
  const response = await fetchImpl(
    apiUrl(apiBase, `/api/threads/${pathParam(threadId)}/state`),
  );
  return parseJsonResponse<ApiThreadState>(response);
}

export async function cancelRun(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
): Promise<ApiThreadState> {
  const response = await fetchImpl(
    apiUrl(apiBase, `/api/threads/${pathParam(threadId)}/cancel`),
    { method: "POST" },
  );
  return parseJsonResponse<ApiThreadState>(response);
}

export async function submitMessage(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
  text: string,
  attachmentIds: string[] = [],
  modelName?: string,
): Promise<ApiThreadState> {
  const body = attachmentIds.length
    ? { text, attachment_ids: attachmentIds }
    : { text };
  if (modelName) {
    Object.assign(body, { model_name: modelName });
  }
  const response = await fetchImpl(
    apiUrl(apiBase, `/api/threads/${pathParam(threadId)}/messages`),
    jsonPostInit(body),
  );
  return parseJsonResponse<ApiThreadState>(response);
}

export async function uploadAttachments(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
  files: File[],
): Promise<AttachmentUploadResult> {
  const body = new FormData();
  files.forEach((file) => body.append("files", file));
  const response = await fetchImpl(
    apiUrl(apiBase, `/api/threads/${pathParam(threadId)}/attachments`),
    { method: "POST", body },
  );
  return parseJsonResponse<AttachmentUploadResult>(response);
}

export async function getUploadPlug(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
): Promise<UploadPlugInfo | UploadPlugUnconfigured | null> {
  const response = await fetchImpl(apiUrl(apiBase, "/api/upload-plug"));
  return parseJsonResponse<UploadPlugInfo | UploadPlugUnconfigured | null>(
    response,
  );
}

export function isUploadPlugUnconfigured(
  value: unknown,
): value is UploadPlugUnconfigured {
  return (
    typeof value === "object" &&
    value !== null &&
    (value as Record<string, unknown>).required === true &&
    (value as Record<string, unknown>).configured === false
  );
}

// Opens the key lease for one upload window: the app server lends the upload checker the
// conversation's model key, server to server. The browser gets 204 or an error code, never the key.
export async function leaseUploadPlugKey(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
): Promise<void> {
  const response = await fetchImpl(
    apiUrl(apiBase, "/api/upload-plug/lease"),
    jsonPostInit({ thread_id: threadId }),
  );
  if (!response.ok) {
    throw new ApiError(response.status, await responseDetail(response));
  }
}

// Ends the key lease when the upload window closes. keepalive lets it finish while the page unloads.
export async function releaseUploadPlugKey(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
  keepalive = false,
): Promise<void> {
  const response = await fetchImpl(
    apiUrl(apiBase, `/api/upload-plug/lease/${pathParam(threadId)}`),
    { method: "DELETE", keepalive },
  );
  if (!response.ok) {
    throw new ApiError(response.status, await responseDetail(response));
  }
}

export async function stagePlugAttachments(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
  handle: string,
): Promise<AttachmentUploadResult> {
  const response = await fetchImpl(
    apiUrl(apiBase, `/api/threads/${pathParam(threadId)}/plug-attachments`),
    jsonPostInit({ handle }),
  );
  return parseJsonResponse<AttachmentUploadResult>(response);
}

// The staged files that passed the upload checker, as one ZIP (ids in the body, never in the URL).
export async function downloadPassedFiles(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
  attachmentIds: string[],
): Promise<Blob> {
  const response = await fetchImpl(
    apiUrl(apiBase, `/api/threads/${pathParam(threadId)}/plug-attachments/archive`),
    jsonPostInit({ attachment_ids: attachmentIds }),
  );
  if (!response.ok) {
    throw new ApiError(response.status, await responseDetail(response));
  }
  return response.blob();
}

// One staged file that passed the upload checker, under its staged name (the id is an opaque path part).
export async function downloadPassedFile(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
  attachmentId: string,
): Promise<Blob> {
  const response = await fetchImpl(
    apiUrl(
      apiBase,
      `/api/threads/${pathParam(threadId)}/plug-attachments/${pathParam(attachmentId)}/download`,
    ),
  );
  if (!response.ok) {
    throw new ApiError(response.status, await responseDetail(response));
  }
  return response.blob();
}

export async function discardStagedAttachment(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
  attachmentId: string,
): Promise<void> {
  const response = await fetchImpl(
    apiUrl(
      apiBase,
      `/api/threads/${pathParam(threadId)}/attachments/${pathParam(attachmentId)}`,
    ),
    { method: "DELETE" },
  );
  if (!response.ok) {
    throw new ApiError(response.status, await responseDetail(response));
  }
}

function attachmentUrl(
  apiBase = "",
  threadId: string,
  attachmentId: string,
) {
  return apiUrl(
    apiBase,
    `/api/threads/${pathParam(threadId)}/attachments/${pathParam(attachmentId)}`,
  );
}

export async function resumeInterrupt(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
  interruptId: string,
  payload: ResumeInterruptPayload,
): Promise<ApiThreadState> {
  const response = await fetchImpl(
    apiUrl(
      apiBase,
      `/api/threads/${pathParam(threadId)}/interrupts/${pathParam(interruptId)}/resume`,
    ),
    jsonPostInit(payload),
  );
  return parseJsonResponse<ApiThreadState>(response);
}

export async function getDatasetPreview(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
  datasetId: string,
  limit = 100,
): Promise<DatasetPreview> {
  const response = await fetchImpl(
    apiUrl(
      apiBase,
      `/api/threads/${pathParam(threadId)}/datasets/${pathParam(datasetId)}/preview?limit=${encodeURIComponent(String(limit))}`,
    ),
  );
  return parseJsonResponse<DatasetPreview>(response);
}

export async function getDatasetSchema(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
  datasetId: string,
): Promise<DatasetSchemaResponse> {
  const response = await fetchImpl(
    apiUrl(
      apiBase,
      `/api/threads/${pathParam(threadId)}/datasets/${pathParam(datasetId)}/schema`,
    ),
  );
  return parseJsonResponse<DatasetSchemaResponse>(response);
}

export async function getDatasetProvenance(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
  datasetId: string,
): Promise<DatasetProvenance> {
  const response = await fetchImpl(
    apiUrl(
      apiBase,
      `/api/threads/${pathParam(threadId)}/datasets/${pathParam(datasetId)}/provenance`,
    ),
  );
  return parseJsonResponse<DatasetProvenance>(response);
}

export async function getAnalysisResult(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
  analysisId: string,
): Promise<CompletedAnalysisResult> {
  const response = await fetchImpl(
    apiUrl(
      apiBase,
      `/api/threads/${pathParam(threadId)}/analysis-runs/${pathParam(analysisId)}`,
    ),
  );
  return parseJsonResponse<CompletedAnalysisResult>(response);
}

function datasetDownloadUrl(
  apiBase = "",
  threadId: string,
  datasetId: string,
) {
  return apiUrl(
    apiBase,
    `/api/threads/${pathParam(threadId)}/datasets/${pathParam(datasetId)}/download`,
  );
}

function artifactUrl(apiBase = "", threadId: string, artifactId: string) {
  return apiUrl(
    apiBase,
    `/api/threads/${pathParam(threadId)}/artifacts/${pathParam(artifactId)}`,
  );
}

export async function getTablePreview(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
  artifactId: string,
  limit = 100,
): Promise<TablePreview> {
  const response = await fetchImpl(
    apiUrl(
      apiBase,
      `/api/threads/${pathParam(threadId)}/artifacts/${pathParam(artifactId)}/table-preview?limit=${encodeURIComponent(String(limit))}`,
    ),
  );
  return parseJsonResponse<TablePreview>(response);
}

export async function getArtifactText(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  threadId: string,
  artifactId: string,
): Promise<string> {
  const response = await fetchImpl(artifactUrl(apiBase, threadId, artifactId));
  if (!response.ok) {
    throw new ApiError(response.status, await responseDetail(response));
  }
  return response.text();
}

function threadExportUrl(apiBase = "", threadId: string) {
  return apiUrl(apiBase, `/api/threads/${pathParam(threadId)}/export.zip`);
}

async function fetchBlob(fetchImpl: FetchImpl, url: string): Promise<Blob> {
  const response = await fetchImpl(url);
  if (!response.ok) {
    throw new ApiError(response.status, await responseDetail(response));
  }
  return response.blob();
}

async function fetchAttachmentBlob(
  fetchImpl: FetchImpl,
  apiBase: string,
  threadId: string,
  attachmentId: string,
): Promise<Blob> {
  return fetchBlob(fetchImpl, attachmentUrl(apiBase, threadId, attachmentId));
}

async function fetchArtifactBlob(
  fetchImpl: FetchImpl,
  apiBase: string,
  threadId: string,
  artifactId: string,
): Promise<Blob> {
  return fetchBlob(fetchImpl, artifactUrl(apiBase, threadId, artifactId));
}

async function fetchDatasetBlob(
  fetchImpl: FetchImpl,
  apiBase: string,
  threadId: string,
  datasetId: string,
): Promise<Blob> {
  return fetchBlob(fetchImpl, datasetDownloadUrl(apiBase, threadId, datasetId));
}

async function fetchThreadExportBlob(
  fetchImpl: FetchImpl,
  apiBase: string,
  threadId: string,
): Promise<Blob> {
  return fetchBlob(fetchImpl, threadExportUrl(apiBase, threadId));
}

export async function getProviderStatus(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
): Promise<ProviderStatus> {
  return parseJsonResponse<ProviderStatus>(
    await fetchImpl(apiUrl(apiBase, "/api/providers/status")),
  );
}

// The key travels only in this POST body, never in a URL or header.
export async function saveBedrockKey(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  apiKey: string,
  region: string,
): Promise<ProviderStatus> {
  return parseJsonResponse<ProviderStatus>(
    await fetchImpl(
      apiUrl(apiBase, "/api/providers/bedrock"),
      jsonPostInit({ api_key: apiKey, region }),
    ),
  );
}

export async function removeBedrockKey(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
): Promise<ProviderStatus> {
  return parseJsonResponse<ProviderStatus>(
    await fetchImpl(apiUrl(apiBase, "/api/providers/bedrock"), {
      method: "DELETE",
    }),
  );
}

// The key travels only in this POST body, never in a URL or header.
export async function saveProviderKey(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  provider: KeyProvider,
  apiKey: string,
): Promise<ProviderStatus> {
  return parseJsonResponse<ProviderStatus>(
    await fetchImpl(
      apiUrl(apiBase, `/api/providers/${provider}`),
      jsonPostInit({ api_key: apiKey }),
    ),
  );
}

export async function removeProviderKey(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  provider: KeyProvider,
): Promise<ProviderStatus> {
  return parseJsonResponse<ProviderStatus>(
    await fetchImpl(apiUrl(apiBase, `/api/providers/${provider}`), {
      method: "DELETE",
    }),
  );
}

// Moves a key the app keeps in the protected file into the keychain. The body
// is an empty JSON object: the server needs JSON, which a foreign page cannot
// send without a preflight.
export async function moveKeyToKeychain(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  provider: KeyProvider | "bedrock",
): Promise<ProviderStatus> {
  return parseJsonResponse<ProviderStatus>(
    await fetchImpl(
      apiUrl(apiBase, `/api/providers/${provider}/move-to-keychain`),
      jsonPostInit({}),
    ),
  );
}

export async function setCompatibleEndpoint(
  fetchImpl: FetchImpl = fetch,
  apiBase = "",
  endpointId: string,
  enabled: boolean,
): Promise<ProviderStatus> {
  return parseJsonResponse<ProviderStatus>(
    await fetchImpl(
      apiUrl(apiBase, `/api/providers/compatible/${enabled ? "enable" : "disable"}`),
      jsonPostInit({ endpoint_id: endpointId }),
    ),
  );
}

export function createApiClient({
  apiBase = "",
  fetchImpl = fetch,
}: CreateApiClientOptions = {}) {
  const localFetch: FetchImpl = (input, init = {}) => {
    const headers = new Headers(init.headers);
    return fetchImpl(input, { ...init, headers });
  };

  return {
    createThread(modelName?: string) {
      return createThread(localFetch, apiBase, modelName);
    },
    getRuntimeInfo() {
      return getRuntimeInfo(localFetch, apiBase);
    },
    listConversations() {
      return listConversations(localFetch, apiBase);
    },
    renameConversation(threadId: string, title: string) {
      return renameConversation(localFetch, apiBase, threadId, title);
    },
    markConversationOpened(threadId: string) {
      return markConversationOpened(localFetch, apiBase, threadId);
    },
    archiveConversation(threadId: string) {
      return archiveConversation(localFetch, apiBase, threadId);
    },
    restoreConversation(threadId: string) {
      return restoreConversation(localFetch, apiBase, threadId);
    },
    deleteConversation(threadId: string) {
      return deleteConversation(localFetch, apiBase, threadId);
    },
    getRuntimeOptions() {
      return getRuntimeOptions(localFetch, apiBase);
    },
    getProviderStatus() {
      return getProviderStatus(localFetch, apiBase);
    },
    saveBedrockKey(apiKey: string, region: string) {
      return saveBedrockKey(localFetch, apiBase, apiKey, region);
    },
    removeBedrockKey() {
      return removeBedrockKey(localFetch, apiBase);
    },
    saveProviderKey(provider: KeyProvider, apiKey: string) {
      return saveProviderKey(localFetch, apiBase, provider, apiKey);
    },
    removeProviderKey(provider: KeyProvider) {
      return removeProviderKey(localFetch, apiBase, provider);
    },
    moveKeyToKeychain(provider: KeyProvider | "bedrock") {
      return moveKeyToKeychain(localFetch, apiBase, provider);
    },
    setCompatibleEndpoint(endpointId: string, enabled: boolean) {
      return setCompatibleEndpoint(localFetch, apiBase, endpointId, enabled);
    },
    resetThread(threadId: string) {
      return resetThread(localFetch, apiBase, threadId);
    },
    getThreadState(threadId: string) {
      return getThreadState(localFetch, apiBase, threadId);
    },
    cancelRun(threadId: string) {
      return cancelRun(localFetch, apiBase, threadId);
    },
    submitMessage(
      threadId: string,
      text: string,
      attachmentIds: string[] = [],
      modelName?: string,
    ) {
      return submitMessage(
        localFetch,
        apiBase,
        threadId,
        text,
        attachmentIds,
        modelName,
      );
    },
    uploadAttachments(threadId: string, files: File[]) {
      return uploadAttachments(localFetch, apiBase, threadId, files);
    },
    getUploadPlug() {
      return getUploadPlug(localFetch, apiBase);
    },
    leaseUploadPlugKey(threadId: string) {
      return leaseUploadPlugKey(localFetch, apiBase, threadId);
    },
    releaseUploadPlugKey(threadId: string, keepalive = false) {
      return releaseUploadPlugKey(localFetch, apiBase, threadId, keepalive);
    },
    stagePlugAttachments(threadId: string, handle: string) {
      return stagePlugAttachments(localFetch, apiBase, threadId, handle);
    },
    downloadPassedFile(threadId: string, attachmentId: string) {
      return downloadPassedFile(localFetch, apiBase, threadId, attachmentId);
    },
    downloadPassedFiles(threadId: string, attachmentIds: string[]) {
      return downloadPassedFiles(localFetch, apiBase, threadId, attachmentIds);
    },
    discardStagedAttachment(threadId: string, attachmentId: string) {
      return discardStagedAttachment(
        localFetch,
        apiBase,
        threadId,
        attachmentId,
      );
    },
    fetchAttachmentBlob(threadId: string, attachmentId: string) {
      return fetchAttachmentBlob(
        localFetch,
        apiBase,
        threadId,
        attachmentId,
      );
    },
    resumeInterrupt(
      threadId: string,
      interruptId: string,
      payload: ResumeInterruptPayload,
    ) {
      return resumeInterrupt(localFetch, apiBase, threadId, interruptId, payload);
    },
    getDatasetPreview(threadId: string, datasetId: string, limit = 100) {
      return getDatasetPreview(localFetch, apiBase, threadId, datasetId, limit);
    },
    getDatasetSchema(threadId: string, datasetId: string) {
      return getDatasetSchema(localFetch, apiBase, threadId, datasetId);
    },
    getDatasetProvenance(threadId: string, datasetId: string) {
      return getDatasetProvenance(localFetch, apiBase, threadId, datasetId);
    },
    getAnalysisResult(threadId: string, analysisId: string) {
      return getAnalysisResult(localFetch, apiBase, threadId, analysisId);
    },
    fetchArtifactBlob(threadId: string, artifactId: string) {
      return fetchArtifactBlob(localFetch, apiBase, threadId, artifactId);
    },
    fetchDatasetBlob(threadId: string, datasetId: string) {
      return fetchDatasetBlob(localFetch, apiBase, threadId, datasetId);
    },
    getTablePreview(threadId: string, artifactId: string, limit = 100) {
      return getTablePreview(localFetch, apiBase, threadId, artifactId, limit);
    },
    getArtifactText(threadId: string, artifactId: string) {
      return getArtifactText(localFetch, apiBase, threadId, artifactId);
    },
    fetchThreadExportBlob(threadId: string) {
      return fetchThreadExportBlob(localFetch, apiBase, threadId);
    },
  };
}

export type ApiClient = ReturnType<typeof createApiClient>;
