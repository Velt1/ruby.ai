import { useCallback, useEffect, useState } from "react";
import { engineClient } from "@/lib/engine-client";
import type { HostJobEvent, PairedPc, SharingInfo } from "@/lib/types";

const SHARE_KEY = "ruby-ai.share-pc";
const USE_KEY = "ruby-ai.use-remote-pc";

const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

/** Sharing this PC's graphics card, and using the one of a paired PC. */
export function useRemotePc(engineReady: boolean) {
  const [sharing, setSharing] = useState<SharingInfo | null>(null);
  const [sharingBusy, setSharingBusy] = useState(false);
  const [sharingError, setSharingError] = useState<string | null>(null);
  const [hostJobs, setHostJobs] = useState<HostJobEvent[]>([]);
  const [peer, setPeer] = useState<PairedPc | null>(null);
  const [pairing, setPairing] = useState(false);
  const [pairError, setPairError] = useState<string | null>(null);
  const [wanted, setWanted] = useState(() => localStorage.getItem(USE_KEY) === "1");

  const share = useCallback(async (newCode = false) => {
    setSharingBusy(true);
    setSharingError(null);
    try {
      setSharing(await engineClient.startSharing(newCode));
      localStorage.setItem(SHARE_KEY, "1");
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
    engineClient
      .pairPc()
      .then(setPeer)
      .catch(() => {});
  }, [engineReady, share]);

  useEffect(() => {
    let mounted = true;
    let unlisten: (() => void) | undefined;
    void engineClient
      .subscribeHostEvents((job) =>
        setHostJobs((prev) => {
          const others = prev.filter((item) => item.id !== job.id);
          return job.state === "waiting" || job.state === "running" ? [...others, job] : others;
        })
      )
      .then((fn) => {
        if (mounted) unlisten = fn;
        else fn();
      })
      .catch(() => {});
    return () => {
      mounted = false;
      unlisten?.();
    };
  }, []);

  const setUseRemote = useCallback((use: boolean) => {
    localStorage.setItem(USE_KEY, use ? "1" : "0");
    setWanted(use);
  }, []);

  const connect = useCallback(
    async (code: string) => {
      setPairing(true);
      setPairError(null);
      try {
        setPeer(await engineClient.pairPc({ code }));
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
