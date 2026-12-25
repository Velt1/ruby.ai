//! Keeps the worker alive that lets a paired PC use this graphics card.

use crate::engine::EngineLocator;
use crate::jobs::kill_process_tree;
use serde_json::Value;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;
use tauri::{AppHandle, Emitter};

struct Host {
    child: Child,
    // The worker stops by itself once this pipe closes, even if the app crashes.
    stdin: Option<ChildStdin>,
    info: Value,
}

#[derive(Default, Clone)]
pub struct Sharing {
    host: Arc<Mutex<Option<Host>>>,
}

impl Sharing {
    /// Start sharing, or return the existing pairing code when it is already running.
    pub fn start(
        &self,
        app: &AppHandle,
        engine: &EngineLocator,
        new_code: bool,
    ) -> Result<Value, String> {
        let mut guard = self
            .host
            .lock()
            .map_err(|_| "Sharing state lock poisoned".to_string())?;
        if let Some(host) = guard.as_mut() {
            if !new_code && matches!(host.child.try_wait(), Ok(None)) {
                return Ok(host.info.clone());
            }
        }
        stop_host(guard.take());

        let mut child = engine.spawn_host(new_code)?;
        let stdin = child.stdin.take();
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Failed to attach stdout pipe".to_string())?;
        let (sender, receiver) = mpsc::channel();
        let app = app.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                let Ok(event) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                match event.get("type").and_then(Value::as_str) {
                    Some("host_job" | "host_access" | "host_report") => {
                        let _ = app.emit("ruby://host-event", event);
                    }
                    _ => {
                        let _ = sender.send(event);
                    }
                }
            }
        });

        let failure = match receiver.recv_timeout(Duration::from_secs(40)) {
            Ok(info) if info.get("type").and_then(Value::as_str) == Some("host_ready") => {
                *guard = Some(Host {
                    child,
                    stdin,
                    info: info.clone(),
                });
                return Ok(info);
            }
            Ok(event) => event
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("Die Freigabe konnte nicht starten.")
                .to_string(),
            Err(_) => "Die Freigabe konnte nicht starten.".to_string(),
        };
        kill_process_tree(child.id());
        let _ = child.wait();
        Err(failure)
    }

    /// Pass on which devices may compute here.
    pub fn send(&self, order: &Value) -> Result<(), String> {
        let mut guard = self
            .host
            .lock()
            .map_err(|_| "Sharing state lock poisoned".to_string())?;
        let stdin = guard
            .as_mut()
            .and_then(|host| host.stdin.as_mut())
            .ok_or_else(|| "Die Freigabe ist nicht eingeschaltet.".to_string())?;
        writeln!(stdin, "{order}")
            .and_then(|()| stdin.flush())
            .map_err(|err| format!("Die Freigabe antwortet nicht: {err}"))
    }

    pub fn stop(&self) {
        if let Ok(mut guard) = self.host.lock() {
            stop_host(guard.take());
        }
    }
}

fn stop_host(host: Option<Host>) {
    if let Some(mut host) = host {
        kill_process_tree(host.child.id());
        let _ = host.child.wait();
    }
}
