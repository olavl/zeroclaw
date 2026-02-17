use crate::providers::traits::{ChatResponse as ProviderChatResponse, Provider};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub struct AnthropicProvider {
    credential: Option<String>,
    base_url: String,
    client: Client,
}

#[derive(Debug, Serialize)]
struct ChatRequest {
    model: String,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    metadata: Option<RequestMetadata>,
}

#[derive(Debug, Serialize)]
struct RequestMetadata {
    user_id: String,
}

#[derive(Debug, Serialize)]
struct Message {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct ApiChatResponse {
    content: Vec<ContentBlock>,
}

#[derive(Debug, Deserialize)]
struct ContentBlock {
    text: String,
}

/// Returns the path to `~/.claude/` (Claude Code's config directory).
fn claude_config_dir() -> Option<PathBuf> {
    directories::UserDirs::new().map(|u| u.home_dir().join(".claude"))
}

/// Matches the shape of `~/.claude/.credentials.json`.
#[derive(Debug, Deserialize)]
struct ClaudeCodeCredentials {
    #[serde(rename = "claudeAiOauth")]
    claude_ai_oauth: Option<ClaudeAiOAuth>,
}

#[derive(Debug, Deserialize)]
struct ClaudeAiOAuth {
    #[serde(rename = "accessToken")]
    access_token: String,
    #[serde(rename = "refreshToken")]
    refresh_token: String,
    /// Unix timestamp in milliseconds.
    #[serde(rename = "expiresAt")]
    expires_at: i64,
}

/// Shape of `~/.claude.json` (only the fields we need).
#[derive(Debug, Deserialize)]
struct ClaudeConfig {
    #[serde(rename = "userID")]
    user_id: Option<String>,
}

/// Response from the Anthropic OAuth token refresh endpoint.
#[derive(Debug, Deserialize)]
struct OAuthTokenResponse {
    access_token: String,
}

impl AnthropicProvider {
    pub fn new(api_key: Option<&str>) -> Self {
        Self::with_base_url(api_key, None)
    }

    pub fn with_base_url(api_key: Option<&str>, base_url: Option<&str>) -> Self {
        let base_url = base_url
            .map(|u| u.trim_end_matches('/'))
            .unwrap_or("https://api.anthropic.com")
            .to_string();

        let credential = api_key
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .map(ToString::to_string)
            .or_else(Self::try_load_claude_code_token);

        Self {
            credential,
            base_url,
            client: Client::builder()
                .timeout(std::time::Duration::from_secs(120))
                .connect_timeout(std::time::Duration::from_secs(10))
                .build()
                .unwrap_or_else(|_| Client::new()),
        }
    }

    fn is_oauth_token(token: &str) -> bool {
        token.contains("sk-ant-oat")
    }

    /// Try to load a valid OAuth token from Claude Code's credentials file.
    fn try_load_claude_code_token() -> Option<String> {
        let path = Self::credentials_path()?;
        let data = std::fs::read_to_string(&path).ok()?;
        let creds: ClaudeCodeCredentials = serde_json::from_str(&data).ok()?;
        let oauth = creds.claude_ai_oauth?;

        // expires_at is a Unix timestamp in milliseconds.
        let now_ms = chrono::Utc::now().timestamp_millis();
        if oauth.expires_at > now_ms {
            return Some(oauth.access_token);
        }

        // Token expired — attempt refresh.
        Self::refresh_token(&oauth.refresh_token)
    }

    /// Refresh an expired OAuth token using the Anthropic token endpoint.
    fn refresh_token(refresh: &str) -> Option<String> {
        const TOKEN_URL: &str = "https://console.anthropic.com/v1/oauth/token";
        const CLIENT_ID: &str = "9d1c250a-e61b-44d9-88ed-5944d1962f5e";

        let client = reqwest::blocking::Client::new();
        let resp = client
            .post(TOKEN_URL)
            .form(&[
                ("grant_type", "refresh_token"),
                ("refresh_token", refresh),
                ("client_id", CLIENT_ID),
            ])
            .send()
            .ok()?;

        if !resp.status().is_success() {
            return None;
        }

        let body: OAuthTokenResponse = resp.json().ok()?;
        Some(body.access_token)
    }

    /// Path to Claude Code's credentials file.
    fn credentials_path() -> Option<PathBuf> {
        claude_config_dir().map(|p| p.join(".credentials.json"))
    }

    /// Load the user ID from `~/.claude.json`.
    fn load_claude_user_id() -> Option<String> {
        let home = directories::UserDirs::new()?;
        let path = home.home_dir().join(".claude.json");
        let data = std::fs::read_to_string(path).ok()?;
        let config: ClaudeConfig = serde_json::from_str(&data).ok()?;
        config.user_id
    }
}

#[async_trait]
impl Provider for AnthropicProvider {
    async fn chat_with_system(
        &self,
        system_prompt: Option<&str>,
        message: &str,
        model: &str,
        temperature: f64,
    ) -> anyhow::Result<ProviderChatResponse> {
        let credential = self.credential.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "Anthropic credentials not set. Set ANTHROPIC_API_KEY or ANTHROPIC_OAUTH_TOKEN."
            )
        })?;

        let is_oauth = Self::is_oauth_token(credential);

        // For OAuth tokens, prepend the Claude Code identity to the system prompt.
        let effective_system = if is_oauth {
            const CLAUDE_CODE_IDENTITY: &str =
                "You are Claude Code, Anthropic's official CLI for Claude.";
            Some(match system_prompt {
                Some(sp) => format!("{CLAUDE_CODE_IDENTITY}\n\n{sp}"),
                None => CLAUDE_CODE_IDENTITY.to_string(),
            })
        } else {
            system_prompt.map(ToString::to_string)
        };

        let body = ChatRequest {
            model: model.to_string(),
            max_tokens: 4096,
            system: effective_system,
            messages: vec![Message {
                role: "user".to_string(),
                content: message.to_string(),
            }],
            temperature: if is_oauth { None } else { Some(temperature) },
            metadata: if is_oauth {
                Self::load_claude_user_id().map(|uid| RequestMetadata { user_id: uid })
            } else {
                None
            },
        };

        let mut request = self
            .client
            .post(format!("{}/v1/messages", self.base_url))
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .json(&body);

        if is_oauth {
            request = request
                .header("Authorization", format!("Bearer {credential}"))
                .header(
                    "anthropic-beta",
                    "interleaved-thinking-2025-05-14,oauth-2025-04-20",
                )
                .header("user-agent", "claude-cli/2.1.2 (external, cli)")
                .header("x-app", "cli")
                .header("anthropic-dangerous-direct-browser-access", "true");
        } else {
            request = request.header("x-api-key", credential);
        }

        let response = request.send().await?;

        if !response.status().is_success() {
            return Err(super::api_error("Anthropic", response).await);
        }

        let chat_response: ApiChatResponse = response.json().await?;

        chat_response
            .content
            .into_iter()
            .next()
            .map(|c| ProviderChatResponse::with_text(c.text))
            .ok_or_else(|| anyhow::anyhow!("No response from Anthropic"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_with_key() {
        let p = AnthropicProvider::new(Some("sk-ant-test123"));
        assert!(p.credential.is_some());
        assert_eq!(p.credential.as_deref(), Some("sk-ant-test123"));
        assert_eq!(p.base_url, "https://api.anthropic.com");
    }

    #[test]
    fn creates_without_key() {
        let p = AnthropicProvider::new(None);
        assert!(p.credential.is_none());
        assert_eq!(p.base_url, "https://api.anthropic.com");
    }

    #[test]
    fn creates_with_empty_key() {
        let p = AnthropicProvider::new(Some(""));
        assert!(p.credential.is_none());
    }

    #[test]
    fn creates_with_whitespace_key() {
        let p = AnthropicProvider::new(Some("  sk-ant-test123  "));
        assert!(p.credential.is_some());
        assert_eq!(p.credential.as_deref(), Some("sk-ant-test123"));
    }

    #[test]
    fn creates_with_custom_base_url() {
        let p =
            AnthropicProvider::with_base_url(Some("sk-ant-test"), Some("https://api.example.com"));
        assert_eq!(p.base_url, "https://api.example.com");
        assert_eq!(p.credential.as_deref(), Some("sk-ant-test"));
    }

    #[test]
    fn custom_base_url_trims_trailing_slash() {
        let p = AnthropicProvider::with_base_url(None, Some("https://api.example.com/"));
        assert_eq!(p.base_url, "https://api.example.com");
    }

    #[test]
    fn default_base_url_when_none_provided() {
        let p = AnthropicProvider::with_base_url(None, None);
        assert_eq!(p.base_url, "https://api.anthropic.com");
    }

    #[tokio::test]
    async fn chat_fails_without_key() {
        let p = AnthropicProvider::new(None);
        let result = p
            .chat_with_system(None, "hello", "claude-3-opus", 0.7)
            .await;
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("credentials not set"),
            "Expected key error, got: {err}"
        );
    }

    #[test]
    fn oauth_token_detection_works() {
        assert!(AnthropicProvider::is_oauth_token("sk-ant-oat01-abcdef"));
        assert!(AnthropicProvider::is_oauth_token("prefix-sk-ant-oat-suffix"));
        assert!(!AnthropicProvider::is_oauth_token("sk-ant-api03-key"));
    }

    #[tokio::test]
    async fn chat_with_system_fails_without_key() {
        let p = AnthropicProvider::new(None);
        let result = p
            .chat_with_system(Some("You are ZeroClaw"), "hello", "claude-3-opus", 0.7)
            .await;
        assert!(result.is_err());
    }

    #[test]
    fn chat_request_serializes_without_system() {
        let req = ChatRequest {
            model: "claude-3-opus".to_string(),
            max_tokens: 4096,
            system: None,
            messages: vec![Message {
                role: "user".to_string(),
                content: "hello".to_string(),
            }],
            temperature: Some(0.7),
            metadata: None,
        };
        let json = serde_json::to_string(&req).unwrap();
        assert!(
            !json.contains("system"),
            "system field should be skipped when None"
        );
        assert!(json.contains("claude-3-opus"));
        assert!(json.contains("hello"));
    }

    #[test]
    fn chat_request_serializes_with_system() {
        let req = ChatRequest {
            model: "claude-3-opus".to_string(),
            max_tokens: 4096,
            system: Some("You are ZeroClaw".to_string()),
            messages: vec![Message {
                role: "user".to_string(),
                content: "hello".to_string(),
            }],
            temperature: Some(0.7),
            metadata: None,
        };
        let json = serde_json::to_string(&req).unwrap();
        assert!(json.contains("\"system\":\"You are ZeroClaw\""));
    }

    #[test]
    fn chat_response_deserializes() {
        let json = r#"{"content":[{"type":"text","text":"Hello there!"}]}"#;
        let resp: ApiChatResponse = serde_json::from_str(json).unwrap();
        assert_eq!(resp.content.len(), 1);
        assert_eq!(resp.content[0].text, "Hello there!");
    }

    #[test]
    fn chat_response_empty_content() {
        let json = r#"{"content":[]}"#;
        let resp: ApiChatResponse = serde_json::from_str(json).unwrap();
        assert!(resp.content.is_empty());
    }

    #[test]
    fn chat_response_multiple_blocks() {
        let json =
            r#"{"content":[{"type":"text","text":"First"},{"type":"text","text":"Second"}]}"#;
        let resp: ApiChatResponse = serde_json::from_str(json).unwrap();
        assert_eq!(resp.content.len(), 2);
        assert_eq!(resp.content[0].text, "First");
        assert_eq!(resp.content[1].text, "Second");
    }

    #[test]
    fn temperature_range_serializes() {
        for temp in [0.0, 0.5, 1.0, 2.0] {
            let req = ChatRequest {
                model: "claude-3-opus".to_string(),
                max_tokens: 4096,
                system: None,
                messages: vec![],
                temperature: Some(temp),
                metadata: None,
            };
            let json = serde_json::to_string(&req).unwrap();
            assert!(json.contains(&format!("{temp}")));
        }
    }
}
