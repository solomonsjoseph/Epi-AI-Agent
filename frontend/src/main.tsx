import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { createApiClient } from "./apiClient";
import ProviderGate from "./ProviderGate";
import "./styles.css";

const root = document.getElementById("root");

if (root) {
  const apiClient = createApiClient();
  createRoot(root).render(
    <StrictMode>
      <ProviderGate
        apiClient={apiClient}
        renderApp={(sidebarFooter, providerVersion, providerNotice) => (
          <App
            apiClient={apiClient}
            providerNotice={providerNotice}
            providerVersion={providerVersion}
            sidebarFooter={sidebarFooter}
          />
        )}
      />
    </StrictMode>,
  );
}
