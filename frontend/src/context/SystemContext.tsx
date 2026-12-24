import { createContext, useContext, type ReactNode } from "react";
import { useSystemStatus, type SystemSnapshot } from "@/hooks/useSystemStatus";

const SystemContext = createContext<SystemSnapshot | null>(null);

export function SystemProvider({ children }: { children: ReactNode }) {
  const snapshot = useSystemStatus(30000);
  return <SystemContext.Provider value={snapshot}>{children}</SystemContext.Provider>;
}

export function useSystem(): SystemSnapshot {
  const ctx = useContext(SystemContext);
  if (!ctx) {
    throw new Error("useSystem must be used inside SystemProvider");
  }
  return ctx;
}
