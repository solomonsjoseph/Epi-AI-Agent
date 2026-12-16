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
        renderApp={(sidebarFooter, providerVersion) => (
          <App
            apiClient={apiClient}
            providerVersion={providerVersion}
            sidebarFooter={sidebarFooter}
          />
        )}
      />
    </StrictMode>,
  );
}
