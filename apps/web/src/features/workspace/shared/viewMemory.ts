import type { ProviderKind } from "@parallax/shared";
import {
  LOREBOOK_PAGE_SIZE,
  type LoreEnabledFilter,
  type LoreEntryStatusFilter,
  type LorebookScopeFilter,
} from "../lorebooks/useLorebooks.ts";
import type { MemoryPhaseFilter } from "../memory/useMemoryStage.ts";
import type { ProviderSubTab } from "../navigation.ts";
import type { SearchScope } from "./ScopedSearchInput.tsx";

export type CharacterStatusFilter = "all" | "started" | "unstarted";
export type ProviderProtocolFilter = "all" | ProviderKind;

export interface CharacterGalleryMemory {
  query: string;
  searchScope: SearchScope;
  statusFilter: CharacterStatusFilter;
  scrollTop: number;
}

export interface LorebookLibraryMemory {
  query: string;
  searchScope: SearchScope;
  scopeFilter: LorebookScopeFilter;
  enabledFilter: LoreEnabledFilter;
  scrollTop: number;
}

export interface LorebookDetailMemory {
  scrollTop: number;
  visibleCount: number;
  statusFilter: LoreEntryStatusFilter;
  enabledFilter: LoreEnabledFilter;
  compactOverride: boolean | null;
  searchScope: SearchScope;
}

export interface SimpleListMemory {
  query: string;
  searchScope: SearchScope;
  scrollTop: number;
}

export interface ProviderOverviewMemory {
  lastTab: ProviderSubTab;
  endpointQuery: string;
  protocolFilter: ProviderProtocolFilter;
  scrollTopByTab: Record<ProviderSubTab, number>;
}

export interface MemoryStageMemory {
  query: string;
  phaseFilter: MemoryPhaseFilter;
  showSuperseded: boolean;
  ledgerScrollTop: number;
}

export interface CharacterEditMemory {
  activeTab: "basic" | "greetings" | "advanced" | "lorebooks";
  scrollTop: number;
}

export interface WorkspaceViewMemory {
  readonly characters: CharacterGalleryMemory;
  readonly lorebooks: LorebookLibraryMemory;
  readonly personas: SimpleListMemory;
  readonly presets: SimpleListMemory;
  readonly providers: ProviderOverviewMemory;
  readonly memory: MemoryStageMemory;
  readonly chatScrollTopBySession: Map<string, number>;
  readonly getLorebookDetail: (lorebookId: string) => LorebookDetailMemory;
  readonly patchLorebookDetail: (
    lorebookId: string,
    patch: Partial<LorebookDetailMemory>,
  ) => void;
  readonly clearLorebookDetail: (lorebookId: string) => void;
  readonly getCharacterEdit: (characterId: string) => CharacterEditMemory;
  readonly patchCharacterEdit: (
    characterId: string,
    patch: Partial<CharacterEditMemory>,
  ) => void;
  readonly clearCharacterEdit: (characterId: string) => void;
}

function defaultLorebookDetailMemory(): LorebookDetailMemory {
  return {
    scrollTop: 0,
    visibleCount: LOREBOOK_PAGE_SIZE,
    statusFilter: "all",
    enabledFilter: "all",
    compactOverride: null,
    searchScope: "all",
  };
}

function defaultCharacterEditMemory(): CharacterEditMemory {
  return {
    activeTab: "basic",
    scrollTop: 0,
  };
}

/**
 * Shell-scoped in-memory snapshot keeping parent scroll offset, search query/scope,
 * filter chips, and pagination intact across drill-down and browser back/forward navigation.
 */
export function createWorkspaceViewMemory(): WorkspaceViewMemory {
  const lorebookDetails = new Map<string, LorebookDetailMemory>();
  const characterEdits = new Map<string, CharacterEditMemory>();

  return {
    characters: {
      query: "",
      searchScope: "all",
      statusFilter: "all",
      scrollTop: 0,
    },
    lorebooks: {
      query: "",
      searchScope: "all",
      scopeFilter: "all",
      enabledFilter: "all",
      scrollTop: 0,
    },
    personas: {
      query: "",
      searchScope: "all",
      scrollTop: 0,
    },
    presets: {
      query: "",
      searchScope: "all",
      scrollTop: 0,
    },
    providers: {
      lastTab: "slots",
      endpointQuery: "",
      protocolFilter: "all",
      scrollTopByTab: {
        slots: 0,
        endpoints: 0,
      },
    },
    memory: {
      query: "",
      phaseFilter: "all",
      showSuperseded: false,
      ledgerScrollTop: 0,
    },
    chatScrollTopBySession: new Map<string, number>(),
    getLorebookDetail(lorebookId) {
      return lorebookDetails.get(lorebookId) ?? defaultLorebookDetailMemory();
    },
    patchLorebookDetail(lorebookId, patch) {
      const current =
        lorebookDetails.get(lorebookId) ?? defaultLorebookDetailMemory();
      lorebookDetails.set(lorebookId, { ...current, ...patch });
    },
    clearLorebookDetail(lorebookId) {
      lorebookDetails.delete(lorebookId);
    },
    getCharacterEdit(characterId) {
      return characterEdits.get(characterId) ?? defaultCharacterEditMemory();
    },
    patchCharacterEdit(characterId, patch) {
      const current =
        characterEdits.get(characterId) ?? defaultCharacterEditMemory();
      characterEdits.set(characterId, { ...current, ...patch });
    },
    clearCharacterEdit(characterId) {
      characterEdits.delete(characterId);
    },
  };
}
