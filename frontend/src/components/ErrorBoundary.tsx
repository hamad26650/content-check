import { Component } from "react";
import type { ErrorInfo, ReactNode } from "react";

type Props = { children: ReactNode };
type State = { failed: boolean };

/** Keeps rendering failures within the product and offers a safe recovery path. */
export class ErrorBoundary extends Component<Props, State> {
  state: State = { failed: false };

  static getDerivedStateFromError(): State {
    return { failed: true };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error("Frontend rendering failed", error.name, info.componentStack);
  }

  render(): ReactNode {
    if (this.state.failed) {
      return <main className="container page-main"><section className="empty-state" role="alert"><h1>This page could not be displayed.</h1><p>Reload the page to continue. Submitted content is not included in this error message.</p><button className="button button-primary" onClick={() => window.location.assign("/")}>Return home</button></section></main>;
    }
    return this.props.children;
  }
}
