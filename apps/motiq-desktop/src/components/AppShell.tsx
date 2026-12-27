import { useEffect, useRef, type ReactNode } from "react";
import {
  Cpu,
  FilmSlate,
  FilmStrip,
  List,
  Moon,
  Scan,
  Scissors,
  SidebarSimple,
  Sliders,
  Sun,
  Wrench,
  X,
} from "@phosphor-icons/react";
import type { HardwareProbeResponse, ThemeMode, WorkspaceTab } from "@/types/motiq";

interface AppShellProps {
  activeTab: WorkspaceTab;
  onSelectTab: (tab: WorkspaceTab) => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
  railCollapsed: boolean;
  onToggleRail: () => void;
  mobileNavOpen: boolean;
  onSetMobileNavOpen: (open: boolean) => void;
  hardware: HardwareProbeResponse | null;
  isTauri: boolean;
  children: ReactNode;
}

interface NavItem {
  id: WorkspaceTab;
  label: string;
  group: "Studio" | "System";
  icon: typeof FilmStrip;
}

const NAV_ITEMS: NavItem[] = [
  { id: "studio", label: "Render Studio", group: "Studio", icon: FilmStrip },
  { id: "cutter", label: "Clip Cutter", group: "Studio", icon: Scissors },
  { id: "scenes", label: "Scene Split", group: "Studio", icon: FilmSlate },
  { id: "detect", label: "Detect Frame", group: "Studio", icon: Scan },
  { id: "models", label: "Models & Hardware", group: "System", icon: Cpu },
  { id: "toolbox", label: "Toolbox", group: "System", icon: Wrench },
  { id: "config", label: "Config", group: "System", icon: Sliders },
];

export function AppShell({
  activeTab,
  onSelectTab,
  theme,
  onToggleTheme,
  railCollapsed,
  onToggleRail,
  mobileNavOpen,
  onSetMobileNavOpen,
  hardware,
  isTauri,
  children,
}: AppShellProps) {
  const mobileTriggerRef = useRef<HTMLButtonElement | null>(null);
  const mobileCloseRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!mobileNavOpen) return;
    mobileCloseRef.current?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onSetMobileNavOpen(false);
        mobileTriggerRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileNavOpen, onSetMobileNavOpen]);

  const activeProviderLabel = (() => {
    if (!isTauri) return "Browser Preview";
    if (!hardware) return "Scanning GPU...";
    const ready = hardware.ort.providers.find((p) => p.available && p.name !== "CPU");
    return ready ? `${ready.name} Ready` : "CPU Fallback";
  })();

  const readyGpuActive = Boolean(
    isTauri && hardware?.ort.providers.some((p) => p.available && p.name !== "CPU")
  );

  const renderNavGroups = (collapsed: boolean, onAfterSelect?: () => void) => {
    const groups: Array<"Studio" | "System"> = ["Studio", "System"];
    return (
      <div className="flex flex-1 flex-col gap-5 py-3">
        {groups.map((group) => (
          <div key={group} className="flex flex-col gap-1">
            {!collapsed && (
              <div
                className="px-3 pb-1 text-[11px] font-semibold tracking-wider uppercase"
                style={{ color: "var(--text-muted)" }}
              >
                {group}
              </div>
            )}
            {NAV_ITEMS.filter((item) => item.group === group).map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    onSelectTab(item.id);
                    onAfterSelect?.();
                  }}
                  aria-current={isActive ? "page" : undefined}
                  aria-label={collapsed ? item.label : undefined}
                  title={collapsed ? item.label : undefined}
                  className="nav-item relative flex min-h-[44px] items-center gap-2.5 rounded-[7px] px-3 text-left text-[13px] transition-colors duration-150 md:min-h-[38px]"
                  style={{
                    backgroundColor: isActive ? "var(--bg-active)" : "transparent",
                    color: isActive ? "var(--text-primary)" : "var(--text-secondary)",
                    fontWeight: isActive ? 600 : 400,
                    justifyContent: collapsed ? "center" : "flex-start",
                  }}
                >
                  {isActive && (
                    <span
                      aria-hidden="true"
                      className="absolute top-1.5 bottom-1.5 left-0 w-[2px] rounded-r-[2px]"
                      style={{ backgroundColor: "var(--accent-highlight)" }}
                    />
                  )}
                  <Icon
                    size={18}
                    weight={isActive ? "bold" : "regular"}
                    aria-hidden="true"
                    className="shrink-0"
                    style={{
                      color: isActive ? "var(--text-primary)" : "var(--text-secondary)",
                    }}
                  />
                  {!collapsed && <span className="truncate">{item.label}</span>}
                </button>
              );
            })}
          </div>
        ))}
      </div>
    );
  };

  return (
    <div
      className="flex h-full min-h-0 flex-col md:flex-row"
      style={{ backgroundColor: "var(--bg-canvas)", color: "var(--text-primary)" }}
    >
      {/* Mobile / Narrow Header */}
      <header
        className="flex h-12 shrink-0 items-center justify-between border-b px-3 md:hidden"
        style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
      >
        <div className="flex items-center gap-2">
          <button
            ref={mobileTriggerRef}
            type="button"
            onClick={() => onSetMobileNavOpen(true)}
            aria-label="Open navigation menu"
            aria-expanded={mobileNavOpen}
            className="flex h-11 w-11 items-center justify-center rounded-[6px] transition-colors duration-150"
            style={{ color: "var(--text-primary)" }}
          >
            <List size={20} aria-hidden="true" />
          </button>
          <div className="flex items-center gap-2">
            <img
              src="/motiq-icon.png"
              alt=""
              width={22}
              height={22}
              className="h-[22px] w-[22px] shrink-0 rounded-[5px] object-contain"
              aria-hidden="true"
            />
            <span className="font-display text-[17px] font-bold tracking-[-0.02em]">Motiq</span>
          </div>
        </div>

        <button
          type="button"
          onClick={onToggleTheme}
          aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
          className="flex h-11 w-11 items-center justify-center rounded-[6px] border transition-colors duration-150"
          style={{
            backgroundColor: "var(--bg-elevated)",
            borderColor: "var(--border-subtle)",
            color: "var(--text-primary)",
          }}
        >
          {theme === "dark" ? (
            <Sun size={18} aria-hidden="true" />
          ) : (
            <Moon size={18} aria-hidden="true" />
          )}
        </button>
      </header>

      {/* Mobile Drawer Overlay */}
      {mobileNavOpen && (
        <div
          className="fixed inset-0 z-50 flex md:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="Motiq navigation"
        >
          <button
            type="button"
            aria-label="Close navigation menu"
            onClick={() => {
              onSetMobileNavOpen(false);
              mobileTriggerRef.current?.focus();
            }}
            className="fixed inset-0 bg-black/60"
          />
          <nav
            aria-label="Primary navigation"
            className="relative z-10 flex h-full w-64 flex-col border-r px-3 py-3"
            style={{
              backgroundColor: "var(--bg-surface)",
              borderColor: "var(--border-subtle)",
              boxShadow: "var(--shadow-dialog)",
            }}
          >
            <div
              className="flex items-center justify-between border-b pb-3"
              style={{ borderColor: "var(--border-subtle)" }}
            >
              <div className="flex items-center gap-2 px-1">
                <img
                  src="/motiq-icon.png"
                  alt=""
                  width={22}
                  height={22}
                  className="h-[22px] w-[22px] shrink-0 rounded-[5px] object-contain"
                  aria-hidden="true"
                />
                <span className="font-display text-[18px] font-bold tracking-[-0.02em]">
                  Motiq
                </span>
              </div>
              <button
                ref={mobileCloseRef}
                type="button"
                aria-label="Close menu"
                onClick={() => {
                  onSetMobileNavOpen(false);
                  mobileTriggerRef.current?.focus();
                }}
                className="flex h-11 w-11 items-center justify-center rounded-[6px]"
                style={{ color: "var(--text-secondary)" }}
              >
                <X size={18} aria-hidden="true" />
              </button>
            </div>
            {renderNavGroups(false, () => {
              onSetMobileNavOpen(false);
              mobileTriggerRef.current?.focus();
            })}
            <div
              className="border-t pt-3 text-[12px]"
              style={{ borderColor: "var(--border-subtle)", color: "var(--text-secondary)" }}
            >
              <div className="flex items-center gap-2 px-2">
                <span
                  aria-hidden="true"
                  className="h-2 w-2 shrink-0 rounded-full"
                  style={{
                    backgroundColor: readyGpuActive
                      ? "var(--status-ready)"
                      : "var(--status-warning)",
                  }}
                />
                <span className="truncate">{activeProviderLabel}</span>
              </div>
            </div>
          </nav>
        </div>
      )}

      {/* Desktop Collapsible Navigation Rail */}
      <nav
        aria-label="Primary navigation"
        className="hidden shrink-0 flex-col border-r px-2.5 py-3 transition-[width] duration-150 md:flex"
        style={{
          width: railCollapsed ? "64px" : "208px",
          backgroundColor: "var(--bg-surface)",
          borderColor: "var(--border-subtle)",
        }}
      >
        <div
          className="flex h-9 items-center justify-between border-b pb-3"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          {!railCollapsed && (
            <div className="flex items-center gap-2 px-1">
              <img
                src="/motiq-icon.png"
                alt=""
                width={22}
                height={22}
                className="h-[22px] w-[22px] shrink-0 rounded-[5px] object-contain"
                aria-hidden="true"
              />
              <span className="font-display text-[17px] font-bold tracking-[-0.02em]">Motiq</span>
            </div>
          )}
          <button
            type="button"
            onClick={onToggleRail}
            aria-expanded={!railCollapsed}
            aria-label={railCollapsed ? "Expand navigation rail" : "Collapse navigation rail"}
            title={railCollapsed ? "Expand navigation" : "Collapse navigation"}
            className="flex h-8 w-8 items-center justify-center rounded-[6px] transition-colors duration-150"
            style={{
              color: "var(--text-secondary)",
              marginInline: railCollapsed ? "auto" : undefined,
            }}
          >
            <SidebarSimple size={18} aria-hidden="true" />
          </button>
        </div>

        {renderNavGroups(railCollapsed)}

        <div
          className="flex flex-col gap-2 border-t pt-3"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <div
            className="flex items-center gap-2 rounded-[6px] px-2 py-1.5 text-[12px]"
            style={{
              backgroundColor: "var(--bg-elevated)",
              color: "var(--text-secondary)",
              justifyContent: railCollapsed ? "center" : "flex-start",
            }}
            title={activeProviderLabel}
          >
            <span
              aria-hidden="true"
              className="h-2 w-2 shrink-0 rounded-full"
              style={{
                backgroundColor: readyGpuActive
                  ? "var(--status-ready)"
                  : "var(--status-warning)",
              }}
            />
            {!railCollapsed && <span className="truncate">{activeProviderLabel}</span>}
          </div>

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
            title={theme === "dark" ? "Light Mode" : "Dark Mode"}
            className="btn-quiet flex h-9 items-center gap-2 rounded-[7px] px-2.5 text-[12px] font-medium"
            style={{
              justifyContent: railCollapsed ? "center" : "flex-start",
            }}
          >
            {theme === "dark" ? (
              <Sun size={16} aria-hidden="true" />
            ) : (
              <Moon size={16} aria-hidden="true" />
            )}
            {!railCollapsed && <span>{theme === "dark" ? "Light Mode" : "Dark Mode"}</span>}
          </button>
        </div>
      </nav>

      <main className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">{children}</main>
    </div>
  );
}
