import { useEffect, useId, useRef, useState } from "react";
import type { KeyboardEvent, Ref } from "react";

interface MenuItem {
  label: string;
  onSelect: () => void;
}

interface Props {
  // Receives the "User" button, so a dialog opened from the menu can return
  // focus to it when it closes.
  buttonRef: Ref<HTMLButtonElement>;
  onAddApiKey: () => void;
}

// A WAI-ARIA menu button. There are no accounts here: "User" names the local
// person at this computer, and the menu holds app-level settings only.
export default function SidebarUserMenu({ buttonRef, onAddApiKey }: Props) {
  const menuId = useId();
  const buttonId = useId();
  const [isOpen, setIsOpen] = useState(false);
  const wrapperRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const itemRefs = useRef<Array<HTMLButtonElement | null>>([]);
  // Which item to focus once the menu has rendered; null leaves focus alone.
  const pendingFocusRef = useRef<"first" | "last" | null>(null);

  const items: MenuItem[] = [{ label: "Add API key", onSelect: onAddApiKey }];

  function setTrigger(element: HTMLButtonElement | null) {
    triggerRef.current = element;
    if (typeof buttonRef === "function") {
      buttonRef(element);
    } else if (buttonRef) {
      buttonRef.current = element;
    }
  }

  useEffect(() => {
    if (!isOpen) {
      return;
    }
    const target = pendingFocusRef.current;
    pendingFocusRef.current = null;
    if (target === "first") {
      itemRefs.current[0]?.focus();
    } else if (target === "last") {
      itemRefs.current[items.length - 1]?.focus();
    }
    // Pointer down anywhere outside closes the menu without moving focus.
    function closeOnOutsidePointer(event: PointerEvent) {
      if (!wrapperRef.current?.contains(event.target as Node)) {
        setIsOpen(false);
      }
    }
    document.addEventListener("pointerdown", closeOnOutsidePointer);
    return () => document.removeEventListener("pointerdown", closeOnOutsidePointer);
  }, [isOpen, items.length]);

  function open(focus: "first" | "last" | null) {
    pendingFocusRef.current = focus;
    if (isOpen && focus) {
      // Already open (after a pointer open): move into it now.
      (focus === "first" ? itemRefs.current[0] : itemRefs.current[items.length - 1])?.focus();
      pendingFocusRef.current = null;
      return;
    }
    setIsOpen(true);
  }

  function closeAndReturnFocus() {
    setIsOpen(false);
    triggerRef.current?.focus();
  }

  function onTriggerKeyDown(event: KeyboardEvent<HTMLButtonElement>) {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      open("first");
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      open("last");
    } else if (event.key === "Escape" && isOpen) {
      event.preventDefault();
      setIsOpen(false);
    }
  }

  function onMenuKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    const current = itemRefs.current.findIndex((item) => item === document.activeElement);
    const last = items.length - 1;
    const move = (index: number) => {
      event.preventDefault();
      itemRefs.current[index]?.focus();
    };
    switch (event.key) {
      case "ArrowDown":
        move(current >= last ? 0 : current + 1);
        break;
      case "ArrowUp":
        move(current <= 0 ? last : current - 1);
        break;
      case "Home":
        move(0);
        break;
      case "End":
        move(last);
        break;
      case "Escape":
        event.preventDefault();
        closeAndReturnFocus();
        break;
      case "Tab":
        // Tab leaves the menu system; the menu must not stay open behind it.
        setIsOpen(false);
        break;
      default:
        break;
    }
  }

  function select(item: MenuItem) {
    // The chosen action (a dialog) takes focus next, so focus is not returned.
    setIsOpen(false);
    item.onSelect();
  }

  return (
    <div className="sidebar-user-menu" ref={wrapperRef}>
      <button
        aria-controls={isOpen ? menuId : undefined}
        aria-expanded={isOpen}
        aria-haspopup="menu"
        className="sidebar-user-button"
        id={buttonId}
        onClick={(event) => {
          if (isOpen) {
            setIsOpen(false);
            return;
          }
          // Enter and Space also arrive here as a click with detail 0:
          // a keyboard open moves into the menu, a pointer open does not.
          open(event.detail === 0 ? "first" : null);
        }}
        onKeyDown={onTriggerKeyDown}
        ref={setTrigger}
        type="button"
      >
        <span aria-hidden="true" className="sidebar-user-avatar">
          U
        </span>
        <span className="sidebar-user-label">User</span>
      </button>
      {isOpen ? (
        <div
          aria-labelledby={buttonId}
          className="sidebar-user-menu-list"
          id={menuId}
          onKeyDown={onMenuKeyDown}
          role="menu"
        >
          {items.map((item, index) => (
            <button
              className="sidebar-user-menu-item"
              key={item.label}
              onClick={() => select(item)}
              ref={(element) => {
                itemRefs.current[index] = element;
              }}
              role="menuitem"
              tabIndex={-1}
              type="button"
            >
              {item.label}
            </button>
          ))}
        </div>
      ) : null}
    </div>
  );
}
