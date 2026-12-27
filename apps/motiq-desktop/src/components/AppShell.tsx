import { useEffect, useRef, useState, type ReactNode } from "react";
import {
  ArrowSquareOut,
  Cpu,
  DownloadSimple,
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
import type {
  HardwareProbeResponse,
  ThemeMode,
  UpdateCheckResult,
  WorkspaceTab,
} from "@/types/motiq";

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
  appVersion: string;
  updateInfo: UpdateCheckResult | null;
  updateBannerDismissed: boolean;
  onDismissUpdateBanner: () => void;
  onOpenExternalUrl: (url: string) => void;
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
  appVersion,
  updateInfo,
  updateBannerDismissed,
  onDismissUpdateBanner,
  onOpenExternalUrl,
  isTauri,
  children,
}: AppShellProps) {
  const mobileTriggerRef = useRef<HTMLButtonElement | null>(null);
  const mobileCloseRef = useRef<HTMLButtonElement | null>(null);
  const [updateDialogOpen, setUpdateDialogOpen] = useState(false);

  useEffect(() => {
    if (!updateDialogOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setUpdateDialogOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [updateDialogOpen]);

  const hasUpdate = Boolean(updateInfo?.updateAvailable);
  const showUpdateBar = Boolean(hasUpdate && !updateBannerDismissed);
  const primaryDownloadUrl =
    updateInfo?.installerUrl ?? updateInfo?.portableUrl ?? updateInfo?.releaseUrl ?? "";
  const formattedReleaseDate = (() => {
    if (!updateInfo?.publishedAt) return null;
    const parsed = new Date(updateInfo.publishedAt);
    if (Number.isNaN(parsed.getTime())) return null;
    return parsed.toLocaleDateString(undefined, {
      year: "numeric",
      month: "short",
      day: "numeric",
    });
  })();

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
              className="flex flex-col gap-2 border-t pt-3 text-[12px]"
              style={{ borderColor: "var(--border-subtle)", color: "var(--text-secondary)" }}
            >
              {hasUpdate && updateInfo && (
                <button
                  type="button"
                  onClick={() => {
                    onSetMobileNavOpen(false);
                    setUpdateDialogOpen(true);
                  }}
                  className="btn-secondary flex h-9 items-center gap-2 rounded-[7px] px-2.5 text-[12px] font-medium"
                  style={{
                    borderColor: "var(--accent-highlight)",
                    color: "var(--text-primary)",
                  }}
                >
                  <DownloadSimple
                    size={15}
                    aria-hidden="true"
                    style={{ color: "var(--accent-highlight)" }}
                  />
                  <span className="truncate">Update v{updateInfo.latestVersion}</span>
                </button>
              )}
              <div className="flex items-center justify-between gap-2 px-2">
                <div className="flex min-w-0 items-center gap-2">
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
                <span
                  className="font-mono-tabular shrink-0 text-[11px]"
                  style={{ color: "var(--text-muted)" }}
                >
                  v{appVersion}
                </span>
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
          {hasUpdate && updateInfo && (
            <button
              type="button"
              onClick={() => setUpdateDialogOpen(true)}
              aria-label={`Update available: Motiq v${updateInfo.latestVersion}`}
              title={`Update available: v${updateInfo.latestVersion}`}
              className="btn-secondary flex h-9 items-center gap-2 rounded-[7px] px-2.5 text-[12px] font-medium"
              style={{
                borderColor: "var(--accent-highlight)",
                color: "var(--text-primary)",
                justifyContent: railCollapsed ? "center" : "flex-start",
              }}
            >
              <DownloadSimple
                size={15}
                aria-hidden="true"
                className="shrink-0"
                style={{ color: "var(--accent-highlight)" }}
              />
              {!railCollapsed && (
                <span className="truncate">Update v{updateInfo.latestVersion}</span>
              )}
            </button>
          )}

          <div
            className="flex items-center gap-2 rounded-[6px] px-2 py-1.5 text-[12px]"
            style={{
              backgroundColor: "var(--bg-elevated)",
              color: "var(--text-secondary)",
              justifyContent: railCollapsed ? "center" : "space-between",
            }}
            title={`${activeProviderLabel} (v${appVersion})`}
          >
            <div className="flex min-w-0 items-center gap-2">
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
            {!railCollapsed && (
              <span
                className="font-mono-tabular shrink-0 text-[10px]"
                style={{ color: "var(--text-muted)" }}
              >
                v{appVersion}
              </span>
            )}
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

      <main className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
        {showUpdateBar && updateInfo && (
          <div
            role="status"
            aria-live="polite"
            className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b px-4 py-2 text-[12px]"
            style={{
              backgroundColor: "var(--bg-surface)",
              borderColor: "var(--border-subtle)",
            }}
          >
            <div className="flex min-w-0 items-center gap-2">
              <DownloadSimple
                size={15}
                aria-hidden="true"
                className="shrink-0"
                style={{ color: "var(--accent-highlight)" }}
              />
              <span className="truncate font-medium" style={{ color: "var(--text-primary)" }}>
                Motiq v{updateInfo.latestVersion} is available
              </span>
              <span
                className="font-mono-tabular hidden text-[11px] sm:inline"
                style={{ color: "var(--text-muted)" }}
              >
                (installed v{updateInfo.currentVersion})
              </span>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setUpdateDialogOpen(true)}
                className="btn-quiet h-7 rounded-[5px] px-2.5 text-[11px] font-medium"
              >
                What's New
              </button>
              <button
                type="button"
                onClick={() => onOpenExternalUrl(primaryDownloadUrl)}
                className="btn-primary flex h-7 items-center gap-1.5 rounded-[5px] px-2.5 text-[11px] font-semibold"
              >
                <DownloadSimple size={13} aria-hidden="true" />
                <span>Download Update</span>
              </button>
              <button
                type="button"
                onClick={onDismissUpdateBanner}
                aria-label="Dismiss update notification"
                title="Dismiss for this version"
                className="flex h-7 w-7 items-center justify-center rounded-[5px] transition-colors duration-150"
                style={{ color: "var(--text-muted)" }}
              >
                <X size={14} aria-hidden="true" />
              </button>
            </div>
          </div>
        )}
        {children}
      </main>

      {updateDialogOpen && updateInfo && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="motiq-update-dialog-title"
        >
          <button
            type="button"
            aria-label="Close update details"
            onClick={() => setUpdateDialogOpen(false)}
            className="fixed inset-0 bg-black/65"
          />
          <div
            className="relative z-10 flex w-full max-w-lg flex-col gap-4 rounded-[10px] border p-5"
            style={{
              backgroundColor: "var(--bg-surface)",
              borderColor: "var(--border-subtle)",
              boxShadow: "var(--shadow-dialog)",
            }}
          >
            <div className="flex items-start justify-between gap-3">
              <div>
                <h2
                  id="motiq-update-dialog-title"
                  className="font-display text-[17px] font-semibold tracking-[-0.015em]"
                >
                  {updateInfo.releaseName || `Motiq v${updateInfo.latestVersion}`}
                </h2>
                <p
                  className="font-mono-tabular mt-1 text-[12px]"
                  style={{ color: "var(--text-secondary)" }}
                >
                  v{updateInfo.currentVersion} -&gt; v{updateInfo.latestVersion}
                  {formattedReleaseDate ? ` · Released ${formattedReleaseDate}` : ""}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setUpdateDialogOpen(false)}
                aria-label="Close update dialog"
                className="flex h-8 w-8 items-center justify-center rounded-[6px]"
                style={{ color: "var(--text-secondary)" }}
              >
                <X size={16} aria-hidden="true" />
              </button>
            </div>

            <div
              className="max-h-60 overflow-y-auto rounded-[6px] border px-3.5 py-3 text-[12px] leading-relaxed whitespace-pre-wrap"
              style={{
                backgroundColor: "var(--bg-canvas)",
                borderColor: "var(--border-subtle)",
                color: "var(--text-secondary)",
              }}
            >
              {updateInfo.releaseNotes || "See full changelog on the GitHub Releases page."}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
              <button
                type="button"
                onClick={() => onOpenExternalUrl(updateInfo.releaseUrl)}
                className="btn-quiet flex h-9 items-center gap-1.5 rounded-[6px] px-3 text-[12px] font-medium"
              >
                <ArrowSquareOut size={14} aria-hidden="true" />
                <span>View on GitHub</span>
              </button>

              <div className="flex flex-wrap items-center gap-2">
                {updateInfo.portableUrl && (
                  <button
                    type="button"
                    onClick={() => onOpenExternalUrl(updateInfo.portableUrl!)}
                    className="btn-secondary flex h-9 items-center gap-1.5 rounded-[6px] px-3 text-[12px] font-medium"
                  >
                    <DownloadSimple size={14} aria-hidden="true" />
                    <span>Portable ZIP</span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => onOpenExternalUrl(primaryDownloadUrl)}
                  className="btn-primary flex h-9 items-center gap-1.5 rounded-[6px] px-3.5 text-[12px] font-semibold"
                >
                  <DownloadSimple size={14} aria-hidden="true" />
                  <span>{updateInfo.installerUrl ? "Download Installer" : "Open Release"}</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
