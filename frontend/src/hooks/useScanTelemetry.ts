"use client";

import { useEffect, useRef, useState } from "react";
import {
  getCase,
  getProgressWebSocketUrl,
  type Case,
  type ScanProgressEvent,
} from "@/lib/api";

export type TelemetryConnectionState =
  | "connecting"
  | "live"
  | "reconnecting"
  | "polling";

interface UseScanTelemetryResult {
  progress: ScanProgressEvent | null;
  connectionState: TelemetryConnectionState;
  lastUpdatedAt: number | null;
}

/**
 * Streams real-time case scan progress over WebSocket with automatic
 * exponential-backoff reconnect and HTTP polling fallback.
 */
export function useScanTelemetry(
  caseId: number,
  initialCase: Case | null
): UseScanTelemetryResult {
  const [progress, setProgress] = useState<ScanProgressEvent | null>(() =>
    initialCase
      ? {
          case_id: initialCase.id,
          status: initialCase.status,
          total_files_scanned: initialCase.total_files_scanned,
          total_flagged: initialCase.total_flagged,
          skipped_existing: 0,
          current_file: null,
          throughput_fps: 0,
          active_provider: initialCase.provider,
          requested_provider: initialCase.provider,
          provider_fallback: false,
          stage2_active: Boolean(initialCase.stage2_active),
          stage2_model_sha256: initialCase.stage2_model_sha256 ?? null,
          error: null,
          timestamp: initialCase.completed_at || initialCase.created_at,
        }
      : null
  );
  const [connectionState, setConnectionState] =
    useState<TelemetryConnectionState>("connecting");
  const [lastUpdatedAt, setLastUpdatedAt] = useState<number | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const retryCountRef = useRef<number>(0);

  // Sync baseline counters when initialCase arrives or changes externally (e.g. scan/start response)
  useEffect(() => {
    if (!initialCase) return;
    setProgress((prev) => {
      if (!prev) {
        return {
          case_id: initialCase.id,
          status: initialCase.status,
          total_files_scanned: initialCase.total_files_scanned,
          total_flagged: initialCase.total_flagged,
          skipped_existing: 0,
          current_file: null,
          throughput_fps: 0,
          active_provider: initialCase.provider,
          requested_provider: initialCase.provider,
          provider_fallback: false,
          stage2_active: Boolean(initialCase.stage2_active),
          stage2_model_sha256: initialCase.stage2_model_sha256 ?? null,
          error: null,
          timestamp: initialCase.completed_at || initialCase.created_at,
        };
      }
      return {
        ...prev,
        status: initialCase.status,
        active_provider: prev.active_provider || initialCase.provider,
        stage2_active: prev.stage2_active ?? Boolean(initialCase.stage2_active),
        stage2_model_sha256:
          prev.stage2_model_sha256 ?? initialCase.stage2_model_sha256 ?? null,
        total_files_scanned: Math.max(
          prev.total_files_scanned,
          initialCase.total_files_scanned
        ),
        total_flagged: Math.max(prev.total_flagged, initialCase.total_flagged),
      };
    });
  }, [initialCase]);

  useEffect(() => {
    if (!Number.isFinite(caseId) || caseId <= 0) return;

    let unmounted = false;

    const clearReconnectTimer = () => {
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
    };

    const clearPollTimer = () => {
      if (pollTimerRef.current !== null) {
        window.clearInterval(pollTimerRef.current);
        pollTimerRef.current = null;
      }
    };

    const pollOnce = async () => {
      if (unmounted) return;
      try {
        const snapshot = await getCase(caseId);
        if (unmounted) return;
        setProgress((prev) => ({
          case_id: snapshot.id,
          status: snapshot.status,
          total_files_scanned: snapshot.total_files_scanned,
          total_flagged: snapshot.total_flagged,
          skipped_existing: prev?.skipped_existing ?? 0,
          current_file:
            snapshot.status === "running" ? (prev?.current_file ?? null) : null,
          throughput_fps:
            snapshot.status === "running" ? (prev?.throughput_fps ?? 0) : 0,
          active_provider: snapshot.provider,
          requested_provider: prev?.requested_provider ?? snapshot.provider,
          provider_fallback:
            prev?.provider_fallback ||
            (prev?.requested_provider != null &&
              prev.requested_provider !== snapshot.provider),
          stage2_active: Boolean(snapshot.stage2_active ?? prev?.stage2_active),
          stage2_model_sha256:
            snapshot.stage2_model_sha256 ?? prev?.stage2_model_sha256 ?? null,
          error: prev?.error ?? null,
          timestamp: new Date().toISOString(),
        }));
        setLastUpdatedAt(Date.now());
      } catch {
        // Keep last known snapshot until next retry
      }
    };

    const startPollingFallback = () => {
      if (pollTimerRef.current !== null || unmounted) return;
      setConnectionState("polling");
      void pollOnce();
      pollTimerRef.current = window.setInterval(() => {
        void pollOnce();
      }, 2000);
    };

    const connectWebSocket = () => {
      if (unmounted) return;
      clearReconnectTimer();

      const wsUrl = getProgressWebSocketUrl(caseId);
      let ws: WebSocket;
      try {
        ws = new WebSocket(wsUrl);
      } catch {
        startPollingFallback();
        scheduleReconnect();
        return;
      }

      wsRef.current = ws;
      if (retryCountRef.current === 0) {
        setConnectionState("connecting");
      }

      ws.onopen = () => {
        if (unmounted) {
          ws.close();
          return;
        }
        retryCountRef.current = 0;
        clearPollTimer();
        setConnectionState("live");
      };

      ws.onmessage = (event: MessageEvent<string>) => {
        if (unmounted) return;
        try {
          const payload = JSON.parse(event.data) as ScanProgressEvent;
          if (payload && typeof payload.case_id === "number") {
            setProgress(payload);
            setLastUpdatedAt(Date.now());
          }
        } catch {
          // Ignore malformed frame
        }
      };

      ws.onerror = () => {
        // Browser will invoke onclose right after onerror
      };

      ws.onclose = (event: CloseEvent) => {
        if (unmounted) return;
        wsRef.current = null;

        // 4404 = Case not found from FastAPI WebSocket router; stop reconnecting
        if (event.code === 4404) {
          clearPollTimer();
          return;
        }

        // Start polling immediately so live progress never stalls while reconnecting
        startPollingFallback();
        scheduleReconnect();
      };
    };

    const scheduleReconnect = () => {
      if (unmounted) return;
      clearReconnectTimer();
      const attempt = retryCountRef.current;
      retryCountRef.current = Math.min(attempt + 1, 6);
      const delayMs = Math.min(1000 * Math.pow(1.75, attempt), 10_000);
      setConnectionState((prev) => (prev === "polling" ? "polling" : "reconnecting"));
      reconnectTimerRef.current = window.setTimeout(() => {
        connectWebSocket();
      }, delayMs);
    };

    connectWebSocket();

    return () => {
      unmounted = true;
      clearReconnectTimer();
      clearPollTimer();
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, [caseId]);

  return {
    progress,
    connectionState,
    lastUpdatedAt,
  };
}
