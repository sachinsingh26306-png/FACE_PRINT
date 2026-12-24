import { useCallback, useEffect, useState } from "react";
import { getHealth, getModelsStatus, getSystemInfo } from "@/services/api";
import type {
  HealthResponse,
  ModelsStatusResponse,
  SystemInfoResponse,
} from "@/types/api";

export type ConnectionState = "connecting" | "online" | "degraded" | "offline";

export interface SystemSnapshot {
  connection: ConnectionState;
  health: HealthResponse | null;
  system: SystemInfoResponse | null;
  models: ModelsStatusResponse | null;
  error: string | null;
  lastCheckedAt: Date | null;
  isRefreshing: boolean;
  refresh: (forceModelRefresh?: boolean) => Promise<void>;
}

export function useSystemStatus(pollIntervalMs = 30000): SystemSnapshot {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [system, setSystem] = useState<SystemInfoResponse | null>(null);
  const [models, setModels] = useState<ModelsStatusResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [connection, setConnection] = useState<ConnectionState>("connecting");
  const [lastCheckedAt, setLastCheckedAt] = useState<Date | null>(null);
  const [isRefreshing, setIsRefreshing] = useState<boolean>(false);

  const fetchHealthOnly = useCallback(async (signal?: AbortSignal) => {
    try {
      const healthData = await getHealth(signal);
      setHealth(healthData);
      setError(null);
      setConnection(healthData.status === "ok" ? "online" : "degraded");
      setLastCheckedAt(new Date());
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      setHealth(null);
      setConnection("offline");
      setError(err instanceof Error ? err.message : "Backend unreachable");
      setLastCheckedAt(new Date());
    }
  }, []);

  const fetchAll = useCallback(async (forceModelRefresh = false, signal?: AbortSignal) => {
    setIsRefreshing(true);
    try {
      const [healthData, systemData, modelsData] = await Promise.all([
        getHealth(signal),
        getSystemInfo(signal),
        getModelsStatus(forceModelRefresh, signal),
      ]);

      setHealth(healthData);
      setSystem(systemData);
      setModels(modelsData);
      setError(null);
      setConnection(healthData.status === "ok" ? "online" : "degraded");
      setLastCheckedAt(new Date());
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      setHealth(null);
      setSystem(null);
      setModels(null);
      setConnection("offline");
      setError(err instanceof Error ? err.message : "Backend unreachable");
      setLastCheckedAt(new Date());
    } finally {
      setIsRefreshing(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void fetchHealthOnly(controller.signal);

    // Background polling uses only the lightweight /api/health endpoint
    // so camera workflows are never slowed down by system diagnostics or model checks.
    const timer = window.setInterval(() => {
      void fetchHealthOnly();
    }, pollIntervalMs);

    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, [fetchHealthOnly, pollIntervalMs]);

  const refresh = useCallback(
    async (forceModelRefresh = false) => {
      await fetchAll(forceModelRefresh);
    },
    [fetchAll],
  );

  return {
    connection,
    health,
    system,
    models,
    error,
    lastCheckedAt,
    isRefreshing,
    refresh,
  };
}
