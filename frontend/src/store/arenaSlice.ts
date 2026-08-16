// frontend/src/store/arenaSlice.ts
//
// Persists the active Arena run id and view-control state across page
// navigations. Kept intentionally small — heavy data (decisions, pairs)
// stays in component state.

import { create } from "zustand";

// Matches the backend ArenaRunRequest bound (playback_multiplier 1..1000).
// 1000 is surfaced as "MAX"; each value is distinct (no aliasing).
export type PlaybackMultiplier = 1 | 10 | 100 | 1000;

interface ArenaState {
  activeRunId: string | null;
  setActiveRunId: (id: string | null) => void;
  playbackMultiplier: PlaybackMultiplier;
  setPlaybackMultiplier: (m: PlaybackMultiplier) => void;
  selectedTrajectoryId: number | null;
  setSelectedTrajectoryId: (id: number | null) => void;
}

export const useArenaStore = create<ArenaState>((set) => ({
  activeRunId: null,
  setActiveRunId: (id) => set({ activeRunId: id }),
  playbackMultiplier: 1,
  setPlaybackMultiplier: (m) => set({ playbackMultiplier: m }),
  selectedTrajectoryId: null,
  setSelectedTrajectoryId: (id) => set({ selectedTrajectoryId: id }),
}));
