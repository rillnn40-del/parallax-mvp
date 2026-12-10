export const queryKeys = {
  bootstrap: () => ["bootstrap"] as const,
  sessionDetail: (sessionId: string | null) =>
    ["session-detail", sessionId] as const,
  sessionMemories: (sessionId: string | null) =>
    ["session-memories", sessionId] as const,
  sessionMemoryGraph: (sessionId: string | null) =>
    ["session-memory-graph", sessionId] as const,
  sessionSceneBrief: (sessionId: string | null) =>
    ["session-scene-brief", sessionId] as const,
  lorebooksRoot: () => ["lorebooks"] as const,
  lorebooks: (characterId: string | null) =>
    ["lorebooks", characterId] as const,
  presets: () => ["prompt-presets"] as const,
  preset: (presetId: string | null) => ["prompt-presets", presetId] as const,
  promptInspectorRoot: () => ["prompt-inspector"] as const,
  promptInspectorSession: (sessionId: string | null) =>
    ["prompt-inspector", sessionId] as const,
  promptInspector: (sessionId: string | null, directorsNote: string) =>
    ["prompt-inspector", sessionId, directorsNote] as const,
} as const;
