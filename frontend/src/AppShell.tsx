import { useEffect, useId, useState } from "react";
import type { CSSProperties, ReactNode } from "react";

const DEFAULT_SIDEBAR_WIDTH = 300;
const MIN_SIDEBAR_WIDTH = 260;
const MAX_SIDEBAR_WIDTH = 640;
const SIDEBAR_WIDTH_STORAGE_KEY = "report-agent.sidebar-width";

function clampSidebarWidth(width: number): number {
  return Math.min(MAX_SIDEBAR_WIDTH, Math.max(MIN_SIDEBAR_WIDTH, width));
}

function loadSidebarWidth(): number {
  const savedWidth = window.localStorage.getItem(SIDEBAR_WIDTH_STORAGE_KEY);
  if (savedWidth === null) {
    return DEFAULT_SIDEBAR_WIDTH;
  }

  const parsedWidth = Number(savedWidth);
  return Number.isFinite(parsedWidth)
    ? clampSidebarWidth(parsedWidth)
    : DEFAULT_SIDEBAR_WIDTH;
}

interface Props {
  sidebar: ReactNode;
  conversation: ReactNode;
  input: ReactNode;
  headerAction?: ReactNode;
  // Pinned to the bottom of the sidebar, below the scrolling content.
  sidebarFooter?: ReactNode;
}

function BurgerIcon() {
  return (
    <svg aria-hidden="true" className="sidebar-toggle-icon" focusable="false" viewBox="0 0 20 20">
      <path d="M3 5h14M3 10h14M3 15h14" />
    </svg>
  );
}

export default function AppShell({
  sidebar,
  conversation,
  input,
  headerAction,
  sidebarFooter,
}: Props) {
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState(false);
  const contentId = useId();
  const footerId = useId();
  const [sidebarWidth, setSidebarWidth] = useState(loadSidebarWidth);
  const shellClassName = isSidebarCollapsed
    ? "report-app-shell sidebar-collapsed"
    : "report-app-shell";

  useEffect(() => {
    window.localStorage.setItem(SIDEBAR_WIDTH_STORAGE_KEY, String(sidebarWidth));
  }, [sidebarWidth]);

  function beginSidebarResize(event: React.MouseEvent<HTMLDivElement>) {
    event.preventDefault();
    const startX = event.clientX;
    const startWidth = sidebarWidth;
    const resize = (moveEvent: MouseEvent) => {
      setSidebarWidth(clampSidebarWidth(startWidth + moveEvent.clientX - startX));
    };
    const stopResize = () => {
      window.removeEventListener("mousemove", resize);
      window.removeEventListener("mouseup", stopResize);
    };

    window.addEventListener("mousemove", resize);
    window.addEventListener("mouseup", stopResize, { once: true });
  }

  return (
    <main
      className={shellClassName}
      style={{ "--sidebar-width": `${sidebarWidth}px` } as CSSProperties}
    >
      <aside className="report-sidebar" aria-label="Saved conversations and tools">
        {/* Disclosure button: one stable name, the state is aria-expanded. */}
        <button
          aria-controls={sidebarFooter ? `${contentId} ${footerId}` : contentId}
          aria-expanded={!isSidebarCollapsed}
          aria-label="Sidebar"
          className="sidebar-toggle"
          onClick={() => setIsSidebarCollapsed((current) => !current)}
          title={isSidebarCollapsed ? "Show sidebar" : "Hide sidebar"}
          type="button"
        >
          <BurgerIcon />
        </button>
        <div className="report-sidebar-content" hidden={isSidebarCollapsed} id={contentId}>
          {sidebar}
        </div>
        {sidebarFooter ? (
          <div className="report-sidebar-footer" hidden={isSidebarCollapsed} id={footerId}>
            {sidebarFooter}
          </div>
        ) : null}
      </aside>
      <div
        aria-label="Resize sidebar"
        aria-orientation="vertical"
        aria-valuemax={MAX_SIDEBAR_WIDTH}
        aria-valuemin={MIN_SIDEBAR_WIDTH}
        aria-valuenow={sidebarWidth}
        className="sidebar-resize-handle"
        onMouseDown={beginSidebarResize}
        role="separator"
      />
      <section className="report-main">
        <header className="report-header">
          <h1>Epidemiology Research Agent</h1>
          {headerAction}
        </header>
        <section className="conversation-section" aria-label="Conversation">
          {conversation}
        </section>
        <section className="input-section">{input}</section>
      </section>
    </main>
  );
}
