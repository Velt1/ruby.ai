//! fal.ai API key storage (Windows Credential Manager) and cancellation of paid cloud requests.

use std::time::Duration;

const SERVICE: &str = "ai.ruby.desktop";
const ACCOUNT: &str = "fal-api-key";
const QUEUE_PREFIX: &str = "https://queue.fal.run/";
const KEY_CHECK_URL: &str =
    "https://api.fal.ai/v1/models/pricing?endpoint_id=fal-ai/pixverse/v6/transition";

fn entry() -> Result<keyring::Entry, String> {
    keyring::Entry::new(SERVICE, ACCOUNT)
        .map_err(|err| format!("Windows-Tresor nicht erreichbar: {err}"))
}

pub fn load_key() -> Result<Option<String>, String> {
    match entry()?.get_password() {
        Ok(key) => Ok(Some(key)),
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(err) => Err(format!("Schlüssel konnte nicht gelesen werden: {err}")),
    }
}

pub fn delete_key() -> Result<(), String> {
    match entry()?.delete_credential() {
        Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
        Err(err) => Err(format!("Schlüssel konnte nicht gelöscht werden: {err}")),
    }
}

/// fal.ai keys look like `<id>:<secret>`.
fn normalize_key(raw: &str) -> Result<String, String> {
    let key = raw.trim();
    let valid = key.len() <= 300
        && key.chars().all(|c| c.is_ascii_graphic())
        && key
            .split_once(':')
            .is_some_and(|(id, secret)| !id.is_empty() && !secret.is_empty());
    if valid {
        Ok(key.to_string())
    } else {
        Err("Das sieht nicht nach einem fal.ai-Schlüssel aus. Bitte komplett kopieren, inklusive Doppelpunkt.".to_string())
    }
}

/// Check the key with a free request, then store it in the credential vault.
pub async fn verify_and_store_key(raw: &str) -> Result<(), String> {
    let key = normalize_key(raw)?;
    let response = client()?
        .get(KEY_CHECK_URL)
        .header("Authorization", format!("Key {key}"))
        .send()
        .await
        .map_err(|_| "fal.ai ist nicht erreichbar. Bitte Internetverbindung prüfen.".to_string())?;
    if response.status().as_u16() == 401 {
        return Err("fal.ai kennt diesen Schlüssel nicht. Bitte neu kopieren.".to_string());
    }
    entry()?
        .set_password(&key)
        .map_err(|err| format!("Schlüssel konnte nicht gespeichert werden: {err}"))
}

fn client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .user_agent("ruby-ai-studio")
        .timeout(Duration::from_secs(10))
        .build()
        .map_err(|err| format!("HTTP-Client-Fehler: {err}"))
}

pub fn is_cancel_url(url: &str) -> bool {
    url.starts_with(QUEUE_PREFIX) && url.ends_with("/cancel")
}

/// Ask fal.ai to stop a request, so an aborted transition does not keep costing money.
pub async fn cancel_request(url: String) {
    if !is_cancel_url(&url) {
        return;
    }
    let (Ok(Some(key)), Ok(client)) = (load_key(), client()) else {
        return;
    };
    let _ = client
        .put(url)
        .header("Authorization", format!("Key {key}"))
        .header("Content-Length", "0")
        .send()
        .await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_key_shape_and_cancel_host() {
        assert_eq!(normalize_key("  abc:def \n").unwrap(), "abc:def");
        for bad in ["", "abc", "abc:", ":def", "a b:c"] {
            assert!(normalize_key(bad).is_err(), "{bad}");
        }
        assert!(is_cancel_url("https://queue.fal.run/kling/v4/requests/1/cancel"));
        assert!(!is_cancel_url("https://queue.fal.run.evil.test/x/cancel"));
        assert!(!is_cancel_url("https://queue.fal.run/kling/v4/requests/1"));
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn credential_vault_round_trip() {
        let entry = keyring::Entry::new("ai.ruby.desktop.test", "round-trip").unwrap();
        entry.set_password("id:secret").unwrap();
        assert_eq!(entry.get_password().unwrap(), "id:secret");
        entry.delete_credential().unwrap();
        assert!(matches!(entry.get_password(), Err(keyring::Error::NoEntry)));
    }
}
