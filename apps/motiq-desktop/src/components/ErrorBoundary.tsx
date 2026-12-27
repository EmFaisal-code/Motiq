import { Component, type ErrorInfo, type ReactNode } from "react";

interface ErrorBoundaryProps {
  resetKey?: string;
  children: ReactNode;
}

interface ErrorBoundaryState {
  error: Error | null;
}

export class ViewErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps) {
    if (prevProps.resetKey !== this.props.resetKey && this.state.error !== null) {
      this.setState({ error: null });
    }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("Motiq view render error:", error, info.componentStack);
  }

  render() {
    if (this.state.error) {
      return (
        <div className="flex flex-1 flex-col items-center justify-center p-6 text-center">
          <div
            role="alert"
            className="flex max-w-md flex-col items-center gap-3 rounded-[8px] border p-5"
            style={{
              backgroundColor: "var(--bg-surface)",
              borderColor: "var(--status-error)",
            }}
          >
            <h2 className="font-display text-[15px] font-semibold">
              Something went wrong in this view
            </h2>
            <p
              className="font-mono-tabular text-[12px] break-all"
              style={{ color: "var(--text-secondary)" }}
            >
              {this.state.error.message}
            </p>
            <button
              type="button"
              onClick={() => this.setState({ error: null })}
              className="btn-secondary h-8 rounded-[6px] px-3 text-[12px] font-medium"
            >
              Retry View
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
