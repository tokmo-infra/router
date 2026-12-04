//! DeepSeek's shared HTTP frontend for a single pool of coupled workers.
use super::response_history::ResponseHistory;
use crate::config::HistoryBackend;
use std::sync::Arc;

#[derive(Debug)]
pub(super) struct CoupledDeepseek {
    default_ds_model: bool,
    pub history: Option<Arc<ResponseHistory>>,
}

impl CoupledDeepseek {
    pub async fn from_env(history: HistoryBackend) -> Result<Option<Self>, String> {
        match std::env::var("VLLM_ROUTER_DS41_COUPLED_FRONTEND").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => return Ok(None),
            Ok("1") => {}
            _ => return Err("VLLM_ROUTER_DS41_COUPLED_FRONTEND must be 0 or 1".into()),
        }
        let history =
            matches!(history, HistoryBackend::Memory).then(|| Arc::new(ResponseHistory::default()));
        Ok(Some(Self {
            default_ds_model: std::env::var("VLLM_ROUTER_DS41_IMAGE_DEFAULT_MODEL").as_deref()
                == Ok("deepseek-v4.1-flash-1017"),
            history,
        }))
    }

    pub fn matches_model(&self, model: Option<&str>) -> bool {
        model.map(crate::protocols::spec::is_ds41_flash).unwrap_or(self.default_ds_model)
    }
}
