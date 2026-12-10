import { Component, type ErrorInfo, type ReactNode } from "react";

export interface SpatialErrorBoundaryProps {
  readonly children: ReactNode;
  readonly fallback: ReactNode;
  readonly onError?: () => void;
}

interface SpatialErrorBoundaryState {
  readonly failed: boolean;
}

/**
 * Local safety net for the WebGL viewport: a shader compile error, a lost
 * context or a missing GPU must never blank out the surrounding application.
 */
export class SpatialErrorBoundary extends Component<
  SpatialErrorBoundaryProps,
  SpatialErrorBoundaryState
> {
  override state: SpatialErrorBoundaryState = { failed: false };

  static getDerivedStateFromError(): SpatialErrorBoundaryState {
    return { failed: true };
  }

  override componentDidCatch(error: Error, info: ErrorInfo): void {
    console.warn(
      "[Parallax] 三维视口已降级为平面视图：",
      error.message,
      info.componentStack,
    );
    this.props.onError?.();
  }

  override render(): ReactNode {
    if (this.state.failed) {
      return this.props.fallback;
    }
    return this.props.children;
  }
}
