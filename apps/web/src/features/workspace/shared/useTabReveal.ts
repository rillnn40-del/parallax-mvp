import { useState } from "react";

/**
 * Returns `false` on initial mount and latches to `true` as soon as `activeTab`
 * diverges from its initial value. Prevents sub-tab reveal animations from
 * double-stacking with an outer stage's `.oa-stage-enter` on initial view entry.
 */
export function useHasTabSwitched(activeTab: string): boolean {
  const [state, setState] = useState<{
    readonly initialTab: string;
    readonly switched: boolean;
  }>(() => ({ initialTab: activeTab, switched: false }));

  if (!state.switched && activeTab !== state.initialTab) {
    setState({ initialTab: state.initialTab, switched: true });
  }
  return state.switched;
}
