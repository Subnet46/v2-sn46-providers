//! The compiled-in provider table (P4, ADR 0019, ADR 0022): for every [`Provider`], whether it is
//! whitelisted in this release and, if it is, everything the proxy needs to call it.
//!
//! Nothing here is configuration. A miner supplies keys and a hotkey, never an endpoint, a model
//! id or a limit (Niki's rule): a different table is a different image with a different compose
//! hash. Every number of a whitelisted entry comes from a provider check (30 Nov,
//! `campaigns/providers-20261130/`; 1 Dec for Cheaper Inference,
//! `campaigns/v2-phala-20261201/provider-check-2/`, and RedPill,
//! `campaigns/v2-phala-20261201/provider-check-redpill/`; all copied into `tests/`), and a test
//! holds the two together.
//!
//! [`listing`] is a `match` over the closed provider list, so a new provider cannot be added
//! without deciding its listing here.
#![forbid(unsafe_code)]

use sn46_types::ids::{Model, Provider};
use sn46_types::request::ServingMode;
use sn46_types::snapshot::Lacks;
use sn46_wire::clean::{OPENAI_FIELDS, StripRule, THINKING_OFF_FIELDS};
use sn46_wire::rewrite::{CHAT_FIELDS, LimitKey, ROUTING_KEYS, ThinkingOn};

pub mod price;

use price::{Catalogue, Shape};

/// One mebibyte.
const MIB: u32 = 1024 * 1024;
/// The largest body the provider check sends (RouterPlus sends up to 13.5 MB); a provider that took
/// it may take more, but nothing above it has been seen to work.
pub const CHECKED_BODY_BYTES_MAX: u32 = 27 * MIB / 2;
/// Most requests in flight one key group may ever be given, whatever the proxy learns (GRILL Q1).
pub const CAPACITY_CEILING: u16 = 512;

sn46_types::static_check!(
    CHECKED_BODY_BYTES_MAX as usize <= sn46_types::request::BODY_BYTES_MAX,
    "no provider limit above what the router accepts"
);

/// How a key is presented.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Auth {
    /// `Authorization: Bearer <key>`.
    Bearer,
}

/// One model a provider serves, with what differs per model (ADR 0028). The serving mode is the
/// model's own (`Model::mode`); the rewrite writes its one form (`"reasoning":{"enabled":..}`,
/// honoured by every row, probe of 4 Dec) and removes every other reasoning field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelEntry {
    pub model: Model,
    /// The model id the provider is asked for.
    pub upstream_model: &'static str,
    /// The model id its answers name (OpenScale is asked for dated DeepSeek and answers with the
    /// undated id). The tap compares every answer's model with it.
    pub returned_model: &'static str,
    /// Output tokens it gives for an output limit of 1; above 1, the proxy cuts the stream at the
    /// customer's limit (ADR 0005: Surplus raises anything under 16 to 16).
    pub output_floor: u32,
    /// The provider's context window for the model when below the model's own.
    pub context_tokens: Option<u32>,
    /// Request features the provider refuses for the model: routing never sends them here.
    pub lacks: Lacks,
    /// The request allow list (S2): the only other top-level keys the provider gets. Sampling
    /// fields it refuses for the model are left out, so they are dropped (ADR 0028, decision 17).
    pub request_allow: &'static [&'static str],
}

/// A row served with nothing particular: every chat field, no lacks, the model's own context.
const fn served(
    model: Model,
    upstream_model: &'static str,
    returned_model: &'static str,
    output_floor: u32,
) -> ModelEntry {
    ModelEntry {
        model,
        upstream_model,
        returned_model,
        output_floor,
        context_tokens: None,
        lacks: Lacks::NONE,
        request_allow: CHAT_FIELDS,
    }
}

/// How a thinking-on request asks the provider for reasoning (forms probe of 4 Dec,
/// `campaigns/multimodel-20261204/probe/forms.jsonl`): GLM must ask (Surplus serves it without
/// reasoning by default); Kimi and Qwen think by default, and asking changes how DeepInfra and
/// RedPill render Qwen's prompt.
pub const fn thinking_on(model: Model) -> ThinkingOn {
    match model {
        Model::Glm53Flash => ThinkingOn::Ask,
        Model::DeepSeekV41Flash | Model::KimiK31Pro | Model::Qwen38_27b => {
            ThinkingOn::ProviderDefault
        }
    }
}

/// The response allow list (S3) for a serving mode: thinking off never lets `reasoning_content`
/// reach a customer (ADR 0005); thinking on lets it, and nothing else of reasoning (ADR 0028).
pub const fn response_allow(mode: ServingMode) -> &'static [StripRule] {
    match mode {
        ServingMode::ThinkingOff => THINKING_OFF_FIELDS,
        ServingMode::ThinkingOn => OPENAI_FIELDS,
    }
}

/// Everything the proxy needs to call one provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    pub provider: Provider,
    /// The chat completions URL, https only.
    pub url: &'static str,
    pub auth: Auth,
    /// The models whitelisted at this provider, in `Model` order.
    pub models: &'static [ModelEntry],
    /// Largest request body it takes, in bytes: routing skips it for larger ones (O13).
    pub body_bytes_max: u32,
    pub limit_key: LimitKey,
    /// Top-level request keys removed besides the reasoning ones.
    pub remove: &'static [&'static str],
    /// In-flight requests per model a key group may carry: its documented limit, else the ceiling.
    /// Every group starts here and is cut by congestion (a 429 or a late first token), so only the
    /// provider limits what a miner carries.
    pub capacity_max: u16,
    /// Where the inference key reads its account's balance, if the provider offers it (ADR
    /// 0027); without it a key is known to be dry only by a 402.
    pub balance: Option<BalanceApi>,
    /// Where control reads its prices (`price`); none: its cost rows are loaded by hand.
    pub catalogue: Option<Catalogue>,
}

/// A provider's balance endpoint: `GET` with the inference key, as the chat URL takes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BalanceApi {
    /// https only, on the chat URL's host.
    pub url: &'static str,
    pub form: BalanceForm,
}

/// How a balance answer reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BalanceForm {
    /// `credit_balance_usdc`: spendable micro-USD as an integer string, holds taken out
    /// (Surplus). The answer names no account (its documented `deposit_address` is not sent, 3
    /// Dec), so each key is read as its own account.
    MicroUsdString,
    /// `available_usd`: spendable USD as a JSON number, holds taken out; the account is
    /// `workspace_name` (Cheaper Inference; the key needs `account:read`).
    UsdNumber,
}

use serde_json::value::RawValue;

/// The largest balance answer read.
pub const BALANCE_BYTES_MAX: usize = 16 * 1024;

/// One balance read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Balance {
    pub micro_usd: u64,
    /// The account's id, hashed (FNV-1a): keys of one account read the same; never shown. None
    /// when the answer names no account. Runway is the balance's fall, so a key read alone still
    /// gets its shared account's runway; the id only saves duplicate reads.
    pub account: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BalanceError {
    #[error("the balance answer is not the documented shape")]
    Shape,
    #[error("the balance answer is larger than a balance")]
    Size,
}

impl BalanceForm {
    /// Reads a balance answer. A negative balance reads as 0.
    pub fn parse(self, body: &[u8]) -> Result<Balance, BalanceError> {
        if body.len() > BALANCE_BYTES_MAX {
            return Err(BalanceError::Size);
        }
        // Each field's text as sent: a USD number never goes through an f64, where
        // 9.999999999999999e-7 reads 1e-6, a micro-USD an empty account does not have.
        type Fields<'a> = std::collections::BTreeMap<String, &'a RawValue>;
        let raw: Fields<'_> = serde_json::from_slice(body).map_err(|_| BalanceError::Shape)?;
        let text = |name: &str| -> Option<String> {
            serde_json::from_str::<String>(raw.get(name)?.get()).ok()
        };
        let micro_usd = match self {
            Self::MicroUsdString => {
                let micro = text("credit_balance_usdc").and_then(|m| m.parse::<i128>().ok());
                let micro = micro.ok_or(BalanceError::Shape)?;
                let micro = u64::try_from(micro.max(0)).unwrap_or(u64::MAX);
                return Ok(Balance { micro_usd: micro, account: None });
            }
            Self::UsdNumber => {
                let usd = raw.get("available_usd").map(|v| v.get());
                usd.and_then(usd_to_micro).ok_or(BalanceError::Shape)?
            }
        };
        let account = text("workspace_name").ok_or(BalanceError::Shape)?;
        Ok(Balance { micro_usd, account: Some(fnv1a(account.as_bytes())) })
    }
}

/// A JSON number's text (`-12.5`, `3`, `0.000123`, `1e-6`) in whole micro-USD, rounded down,
/// exactly; a negative one is 0. Anything else (a string, `null`) is not a number: `None`.
fn usd_to_micro(text: &str) -> Option<u64> {
    if let Some(negative) = text.strip_prefix('-') {
        return plain_decimal(negative).map(|_| 0);
    }
    let plain = plain_decimal(text)?;
    let (whole, fraction) = plain.split_once('.').unwrap_or((&plain, ""));
    let micro: String = fraction.chars().chain(std::iter::repeat('0')).take(6).collect();
    let whole = whole.parse::<u64>().ok()?.checked_mul(1_000_000)?;
    whole.checked_add(micro.parse::<u64>().ok()?)
}

/// The most an exponent may shift the point: further is no balance (and no long string).
const EXPONENT_MAX: i64 = 40;

/// `digits[.digits][e[+-]digits]` without its exponent: `1.5e-3` is `0.0015`.
fn plain_decimal(text: &str) -> Option<String> {
    let (mantissa, exponent) = match text.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.strip_prefix('+').unwrap_or(e).parse::<i64>().ok()?),
        None => (text, 0),
    };
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(whole) || !(fraction.is_empty() || digits(fraction)) {
        return None;
    }
    if exponent.unsigned_abs() > EXPONENT_MAX.unsigned_abs() {
        return None;
    }
    let all = format!("{whole}{fraction}");
    let point = i64::try_from(whole.len()).ok()?.checked_add(exponent)?;
    let len = i64::try_from(all.len()).ok()?;
    if point <= 0 {
        let zeros = usize::try_from(point.checked_neg()?).ok()?;
        return Some(format!("0.{}{all}", "0".repeat(zeros)));
    }
    if point >= len {
        let zeros = usize::try_from(point.checked_sub(len)?).ok()?;
        return Some(format!("{all}{}", "0".repeat(zeros)));
    }
    let (head, tail) = all.split_at(usize::try_from(point).ok()?);
    Some(format!("{head}.{tail}"))
}

/// FNV-1a, 64 bits: names an account without keeping its id.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, b| {
        (hash ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Whether, and how, a provider is called in this release.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Listing {
    Whitelisted(Entry),
    /// Known, never called: no funded key passed the check yet (ADR 0022). Keys given for it are
    /// ignored and logged by name.
    NotWhitelisted,
}

/// DeepSeek's ids: Hugging Face's, the providers' own, and the gateways' `vendor/` spelling.
const DS_HF: &str = "deepseek-ai/DeepSeek-V4.1-Flash-1017";
const DS: &str = "deepseek-v4.1-flash-1017";
const DS_SLASH: &str = "deepseek/deepseek-v4.1-flash-1017";

/// Engy's Kimi refuses these sampling fields with a 400: `top_p`, `min_p` and the two penalties
/// (probe of 4 Dec), and since 7 Dec any `temperature` but 1 (gamma loop): dropped there, so Kimi
/// on Engy runs at its default temperature.
const CHAT_FIELDS_LESS_SAMPLING: &[&str] = &[
    "top_k",
    "repetition_penalty",
    "seed",
    "stop",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "functions",
    "function_call",
    "response_format",
];

/// RedPill's GLM refuses `min_p` and `logit_bias` with a 400 (probe of 4 Dec): dropped there.
const CHAT_FIELDS_LESS_MIN_P_LOGIT_BIAS: &[&str] = &[
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "stop",
    "logprobs",
    "top_logprobs",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "functions",
    "function_call",
    "response_format",
];

const DEEPINFRA: Entry = Entry {
    provider: Provider::DeepInfra,
    url: "https://api.deepinfra.com/v1/openai/chat/completions",
    auth: Auth::Bearer,
    models: &[
        served(Model::DeepSeekV41Flash, DS_HF, DS_HF, 1),
        served(Model::Glm53Flash, "zai-org/GLM-5.3-Flash", "zai-org/GLM-5.3-Flash", 1),
        served(Model::KimiK31Pro, "moonshotai/Kimi-K3.1-Pro", "moonshotai/Kimi-K3.1-Pro", 1),
        served(Model::Qwen38_27b, "Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B", 1),
    ],
    body_bytes_max: CHECKED_BODY_BYTES_MAX,
    limit_key: LimitKey::MaxTokens,
    remove: ROUTING_KEYS,
    // Its documented limit: 200 in flight per model per account.
    capacity_max: 200,
    balance: None,
    catalogue: Some(Catalogue {
        url: "https://api.deepinfra.com/v1/openai/models",
        keyed: false,
        shape: Shape::DeepInfra,
    }),
};

const CHEAPER_INFERENCE: Entry = Entry {
    provider: Provider::CheaperInference,
    url: "https://api.cheaperinference.com/v1/chat/completions",
    auth: Auth::Bearer,
    models: &[
        // An output limit of 1 gives 16 tokens, as Surplus does.
        served(Model::DeepSeekV41Flash, DS, DS, 16),
        // GLM is left out: its reasoning arrives only as `reasoning`, which the allow list drops
        // (probe of 4 Dec, `fields`).
        served(Model::KimiK31Pro, "kimi-k3.1-pro", "kimi-k3.1-pro", 16),
        // Qwen is left out: it renders with effort "medium", 38 to 42 prompt tokens below the
        // template's count, under our billing floor (tokenizer experiment of 4 Dec).
    ],
    // Takes 1 MiB, refuses 4.5 MiB with 413 (FUNCTION_PAYLOAD_TOO_LARGE): the smallest limit of
    // release one, so routing sends it only small bodies.
    body_bytes_max: MIB,
    limit_key: LimitKey::MaxTokens,
    remove: ROUTING_KEYS,
    capacity_max: CAPACITY_CEILING,
    balance: Some(BalanceApi {
        url: "https://api.cheaperinference.com/v1/account/balance",
        form: BalanceForm::UsdNumber,
    }),
    catalogue: Some(Catalogue {
        url: "https://api.cheaperinference.com/v1/models",
        keyed: true,
        shape: Shape::CheaperInference,
    }),
};

const SURPLUS: Entry = Entry {
    provider: Provider::Surplus,
    url: "https://api.surplusintelligence.ai/v1/chat/completions",
    auth: Auth::Bearer,
    models: &[
        served(Model::DeepSeekV41Flash, DS, DS, 16),
        served(Model::Glm53Flash, "glm-5.3-flash", "glm-5.3-flash", 16),
        served(Model::KimiK31Pro, "kimi-k3.1-pro", "kimi-k3.1-pro", 16),
    ],
    // Takes 10 MiB, refuses 13.5 MiB with 413 ("10 MB").
    body_bytes_max: 10 * MIB,
    limit_key: LimitKey::MaxTokens,
    remove: ROUTING_KEYS,
    capacity_max: CAPACITY_CEILING,
    balance: Some(BalanceApi {
        url: "https://api.surplusintelligence.ai/v1/payments/balance",
        form: BalanceForm::MicroUsdString,
    }),
    catalogue: Some(Catalogue {
        url: "https://api.surplusintelligence.ai/v1/models",
        keyed: false,
        shape: Shape::UsdPerToken,
    }),
};

const OPENSCALE: Entry = Entry {
    provider: Provider::OpenScale,
    url: "https://api.openscale.so/v1/chat/completions",
    auth: Auth::Bearer,
    models: &[
        // Asked by dated id: since 15 Dec 2026 the undated ids name newer checkpoints. Answers
        // name the undated DeepSeek id whatever the id asked.
        served(Model::DeepSeekV41Flash, DS_SLASH, "deepseek/deepseek-v4.1-flash", 1),
        served(Model::Glm53Flash, "z-ai/glm-5.3-flash-0828", "z-ai/glm-5.3-flash-0828", 1),
        ModelEntry {
            lacks: Lacks { functions: true, ..Lacks::NONE },
            ..served(Model::KimiK31Pro, "moonshotai/kimi-k3.1-pro", "moonshotai/kimi-k3.1-pro", 1)
        },
        ModelEntry {
            lacks: Lacks { functions: true, ..Lacks::NONE },
            ..served(Model::Qwen38_27b, "qwen/qwen3.8-27b", "qwen/qwen3.8-27b", 1)
        },
    ],
    body_bytes_max: CHECKED_BODY_BYTES_MAX,
    limit_key: LimitKey::MaxTokens,
    remove: ROUTING_KEYS,
    capacity_max: CAPACITY_CEILING,
    balance: None,
    catalogue: Some(Catalogue {
        url: "https://api.openscale.so/v1/models",
        keyed: false,
        shape: Shape::OpenScale,
    }),
};

const ENGY: Entry = Entry {
    provider: Provider::Engy,
    url: "https://api.engy.ai/v1/chat/completions",
    auth: Auth::Bearer,
    models: &[
        served(Model::DeepSeekV41Flash, DS, DS, 1),
        ModelEntry {
            context_tokens: Some(327_680),
            lacks: Lacks { images: true, ..Lacks::NONE },
            ..served(Model::Glm53Flash, "glm-5.3-flash", "glm-5.3-flash", 1)
        },
        ModelEntry {
            request_allow: CHAT_FIELDS_LESS_SAMPLING,
            ..served(Model::KimiK31Pro, "kimi-k3.1-pro", "kimi-k3.1-pro", 1)
        },
        ModelEntry {
            lacks: Lacks { images: true, ..Lacks::NONE },
            ..served(Model::Qwen38_27b, "qwen3.8-27b", "qwen3.8-27b", 1)
        },
    ],
    body_bytes_max: CHECKED_BODY_BYTES_MAX,
    limit_key: LimitKey::MaxTokens,
    remove: ROUTING_KEYS,
    capacity_max: CAPACITY_CEILING,
    balance: None,
    catalogue: Some(Catalogue {
        url: "https://api.engy.ai/v1/models",
        keyed: false,
        shape: Shape::UsdPerToken,
    }),
};

const RED_PILL: Entry = Entry {
    provider: Provider::RedPill,
    url: "https://api.redpill.ai/v1/chat/completions",
    auth: Auth::Bearer,
    models: &[
        served(Model::DeepSeekV41Flash, DS_SLASH, DS_SLASH, 1),
        ModelEntry {
            request_allow: CHAT_FIELDS_LESS_MIN_P_LOGIT_BIAS,
            ..served(Model::Glm53Flash, "z-ai/glm-5.3-flash", "z-ai/glm-5.3-flash", 1)
        },
        served(Model::KimiK31Pro, "moonshotai/kimi-k3.1-pro", "moonshotai/kimi-k3.1-pro", 1),
        served(Model::Qwen38_27b, "qwen/qwen3.8-27b", "qwen/qwen3.8-27b", 1),
    ],
    body_bytes_max: CHECKED_BODY_BYTES_MAX,
    limit_key: LimitKey::MaxTokens,
    remove: ROUTING_KEYS,
    capacity_max: CAPACITY_CEILING,
    balance: None,
    catalogue: None,
};

/// The dev image's fake provider. Its URL is a placeholder: the dev proxy reads `SN46_FAKE_URL`
/// instead. 4.5 MB, so the size scenario routes past it on the dev stack (X10).
#[cfg(feature = "dev")]
const FAKE: Entry = Entry {
    provider: Provider::Fake,
    url: "http://fake.invalid/v1/chat/completions",
    auth: Auth::Bearer,
    models: &[
        served(Model::DeepSeekV41Flash, DS, DS, 1),
        served(Model::Glm53Flash, "glm-5.3-flash", "glm-5.3-flash", 1),
        served(Model::KimiK31Pro, "kimi-k3.1-pro", "kimi-k3.1-pro", 1),
        served(Model::Qwen38_27b, "qwen3.8-27b", "qwen3.8-27b", 1),
    ],
    body_bytes_max: 9 * MIB / 2,
    limit_key: LimitKey::MaxTokens,
    remove: ROUTING_KEYS,
    capacity_max: CAPACITY_CEILING,
    // The fake provider's balance (dev image): the loop drains it to test the runway close.
    balance: Some(BalanceApi {
        url: "http://fake.invalid/v1/payments/balance",
        form: BalanceForm::MicroUsdString,
    }),
    catalogue: None,
};

/// The release-one allowlist (ADR 0022; Cheaper Inference and RedPill added 1 Dec), in the order
/// of [`Provider::ALL`].
pub const WHITELISTED: [Provider; 6] = [
    Provider::DeepInfra,
    Provider::CheaperInference,
    Provider::Surplus,
    Provider::OpenScale,
    Provider::Engy,
    Provider::RedPill,
];

/// Whether, and how, `provider` is called.
pub const fn listing(provider: Provider) -> Listing {
    match provider {
        Provider::DeepInfra => Listing::Whitelisted(DEEPINFRA),
        Provider::Surplus => Listing::Whitelisted(SURPLUS),
        Provider::OpenScale => Listing::Whitelisted(OPENSCALE),
        Provider::Engy => Listing::Whitelisted(ENGY),
        Provider::CheaperInference => Listing::Whitelisted(CHEAPER_INFERENCE),
        Provider::RedPill => Listing::Whitelisted(RED_PILL),
        Provider::LibertAi
        | Provider::Fireworks
        | Provider::InferenceNet
        | Provider::Telnyx
        | Provider::NearAi
        | Provider::PrimeIntellect
        | Provider::OpenCode
        | Provider::NanoGpt
        | Provider::Gm => Listing::NotWhitelisted,
        #[cfg(feature = "dev")]
        Provider::Fake => Listing::Whitelisted(FAKE),
    }
}

/// The entry of a whitelisted provider.
pub const fn entry(provider: Provider) -> Option<Entry> {
    match listing(provider) {
        Listing::Whitelisted(entry) => Some(entry),
        Listing::NotWhitelisted => None,
    }
}

impl ModelEntry {
    /// What every row must be.
    pub fn debug_check(&self) {
        debug_assert!(!self.upstream_model.is_empty() && !self.returned_model.is_empty());
        debug_assert!(self.output_floor >= 1);
        debug_assert!(self.context_tokens.is_none_or(|c| c < self.model.context_tokens()));
        debug_assert!(!self.request_allow.is_empty(), "S2: every row has a request allow list");
        debug_assert!(self.request_allow.iter().all(|k| CHAT_FIELDS.contains(k)));
    }
}

impl Entry {
    /// The row of `model` at this provider, when it is whitelisted for it.
    pub fn model(&self, model: Model) -> Option<&'static ModelEntry> {
        self.models.iter().find(|m| m.model == model)
    }
}

impl Entry {
    /// What every entry must be. Run by the tests over the whole table, and in debug builds by
    /// whoever builds a rewrite or a cleaner from an entry.
    pub fn debug_check(&self) {
        debug_assert!(self.url.starts_with("https://") || cfg!(feature = "dev"));
        debug_assert!(self.url.ends_with("/chat/completions"));
        debug_assert!(self.body_bytes_max >= MIB, "a provider must take 1 MiB to be usable");
        debug_assert!(self.body_bytes_max <= CHECKED_BODY_BYTES_MAX);
        debug_assert!(!self.models.is_empty(), "a whitelisted provider serves a model");
        debug_assert!(
            self.models.windows(2).all(|w| w.first().map(|m| m.model) < w.get(1).map(|m| m.model)),
            "one row per model, in Model order"
        );
        self.models.iter().for_each(ModelEntry::debug_check);
        debug_assert!(
            THINKING_OFF_FIELDS.iter().all(|rule| !rule.key.starts_with("reasoning")
                || rule.scope != sn46_wire::classify::Scope::Delta),
            "ADR 0005: no reasoning text reaches a customer with thinking off"
        );
        debug_assert!(self.capacity_max > 0);
        debug_assert!(self.capacity_max <= CAPACITY_CEILING);
        debug_assert!(
            self.balance.is_none_or(|b| {
                let host = |url: &str| url.split('/').nth(2).map(str::to_owned);
                (b.url.starts_with("https://") || cfg!(feature = "dev"))
                    && host(b.url) == host(self.url)
            }),
            "a balance endpoint on the chat host, so the egress allows nothing new"
        );
        debug_assert!(
            self.catalogue
                .is_none_or(|c| c.url.starts_with("https://") && c.url.ends_with("/models")),
            "a catalogue is an https model list"
        );
    }
}
