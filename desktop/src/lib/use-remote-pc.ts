import { useCallback, useEffect, useState } from "react";
import { engineClient } from "@/lib/engine-client";
import type {
  DiscoveredPcs,
  HostAccessEvent,
  HostJobEvent,
  PairedPc,
  ReceivedReport,
  SharingInfo,
} from "@/lib/types";

const SHARE_KEY = "ruby-ai.share-pc";
const USE_KEY = "ruby-ai.use-remote-pc";

const NO_ACCESS: HostAccessEvent = {
  type: "host_access",
  allowed: [],
  requests: [],
  firewall_blocked: false,
};

const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

/** Sharing this PC's graphics card, and using the one of a paired PC. */
export function useRemotePc(engineReady: boolean) {
  const [sharing, setSharing] = useState<SharingInfo | null>(null);
  const [sharingBusy, setSharingBusy] = useState(false);
  const [sharingError, setSharingError] = useState<string | null>(null);
  const [hostJobs, setHostJobs] = useState<HostJobEvent[]>([]);
  const [access, setAccess] = useState(NO_ACCESS);
  const [reports, setReports] = useState<ReceivedReport[]>([]);
  const [found, setFound] = useState<DiscoveredPcs | null>(null);
  const [searching, setSearching] = useState(false);
  const [peer, setPeer] = useState<PairedPc | null>(null);
  const [pairing, setPairing] = useState(false);
  const [pairError, setPairError] = useState<string | null>(null);
  const [wanted, setWanted] = useState(() => localStorage.getItem(USE_KEY) === "1");

  const loadReports = useCallback(async () => {
    setReports(await engineClient.listReports().catch(() => []));
  }, []);

  const share = useCallback(async (newCode = false) => {
    setSharingBusy(true);
    setSharingError(null);
    try {
      setSharing(await engineClient.startSharing(newCode));
      localStorage.setItem(SHARE_KEY, "1");
      await engineClient.manageDevice("list");
    } catch (err) {
      setSharing(null);
      setSharingError(message(err));
    } finally {
      setSharingBusy(false);
      if (newCode) setHostJobs([]);
    }
  }, []);

  const stopSharing = useCallback(async () => {
    localStorage.removeItem(SHARE_KEY);
    setSharingBusy(true);
    try {
      await engineClient.stopSharing();
      setSharing(null);
      setHostJobs([]);
      setAccess(NO_ACCESS);
    } catch (err) {
      setSharingError(message(err));
    } finally {
      setSharingBusy(false);
    }
  }, []);

  // Continue sharing after a restart, so that the other PC does not need this one's owner.
  useEffect(() => {
    if (!engineReady) return;
    if (localStorage.getItem(SHARE_KEY) === "1") void share();
    void loadReports();
    engineClient
      .pairPc()
      .then(setPeer)
      .catch(() => {});
  }, [engineReady, share, loadReports]);

  useEffect(() => {
    let mounted = true;
    let unlisten: (() => void) | undefined;
    void engineClient
      .subscribeHostEvents((event) => {
        if (event.type === "host_access") {
          setAccess(event);
          return;
        }
        if (event.type === "host_report") {
          void loadReports();
          return;
        }
        setHostJobs((prev) => {
          const others = prev.filter((item) => item.id !== event.id);
          const active = event.state === "waiting" || event.state === "running";
          return active ? [...others, event] : others;
        });
      })
      .then((fn) => {
        if (mounted) unlisten = fn;
        else fn();
      })
      .catch(() => {});
    return () => {
      mounted = false;
      unlisten?.();
    };
  }, [loadReports]);

  const setUseRemote = useCallback((use: boolean) => {
    localStorage.setItem(USE_KEY, use ? "1" : "0");
    setWanted(use);
  }, []);

  const search = useCallback(async () => {
    setSearching(true);
    try {
      setFound(await engineClient.discoverPcs());
    } catch {
      setFound(null);
    } finally {
      setSearching(false);
    }
  }, []);

  const manageDevice = useCallback(
    async (action: "allow" | "deny" | "remove", ip: string, name?: string) => {
      setSharingError(null);
      try {
        await engineClient.manageDevice(action, ip, name);
      } catch (err) {
        setSharingError(message(err));
      }
    },
    []
  );

  const connect = useCallback(
    async (target: { code: string } | { device: string }) => {
      setPairing(true);
      setPairError(null);
      try {
        setPeer(await engineClient.pairPc(target));
        setUseRemote(true);
        return true;
      } catch (err) {
        setPairError(message(err));
        return false;
      } finally {
        setPairing(false);
      }
    },
    [setUseRemote]
  );

  const disconnect = useCallback(async () => {
    setPairError(null);
    try {
      setPeer(await engineClient.pairPc({ forget: true }));
      setUseRemote(false);
    } catch (err) {
      setPairError(message(err));
    }
  }, [setUseRemote]);

  return {
    sharing,
    sharingBusy,
    sharingError,
    hostJobs,
    access,
    reports,
    loadReports,
    manageDevice,
    found,
    searching,
    search,
    share,
    stopSharing,
    peer,
    pairing,
    pairError,
    connect,
    disconnect,
    useRemote: wanted && peer !== null,
    setUseRemote,
  };
}

export type RemotePc = ReturnType<typeof useRemotePc>;
