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

use sn46_types::ids::Provider;
use sn46_wire::clean::{StripRule, THINKING_OFF_FIELDS};
use sn46_wire::rewrite::{CHAT_FIELDS, LimitKey, ROUTING_KEYS};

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

/// How thinking is switched off. One form for every launch provider (experiment J, ADR 0005): the
/// rewrite writes it and removes every other reasoning field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingOff {
    /// `"reasoning":{"enabled":false}`.
    ReasoningDisabled,
}

/// Everything the proxy needs to call one provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    pub provider: Provider,
    /// The chat completions URL, https only.
    pub url: &'static str,
    pub auth: Auth,
    /// The model id the provider is asked for.
    pub upstream_model: &'static str,
    /// The model id its answers name (OpenScale is asked without the date suffix and answers
    /// with it). The tap compares every answer's model with it.
    pub returned_model: &'static str,
    /// Largest request body it takes, in bytes: routing skips it for larger ones (O13).
    pub body_bytes_max: u32,
    /// Output tokens it gives for an output limit of 1; above 1, the proxy cuts the stream at the
    /// customer's limit (ADR 0005: Surplus raises anything under 16 to 16).
    pub output_floor: u32,
    pub limit_key: LimitKey,
    pub thinking_off: ThinkingOff,
    /// Top-level request keys removed besides the reasoning ones.
    pub remove: &'static [&'static str],
    /// The request allow list (S2): the only other top-level keys the provider gets.
    pub request_allow: &'static [&'static str],
    /// The response allow list (S3): the only members that reach a customer. Thinking is off
    /// (ADR 0005), so it never names `reasoning_content` or `reasoning`.
    pub keep_only: &'static [StripRule],
    /// In-flight requests a new key group starts with: the parallel streams the check saw it
    /// carry. A lower bound; the proxy learns the rest.
    pub capacity_start: u16,
    /// The most a group may ever be given.
    pub capacity_max: u16,
    /// Where the inference key reads its account's balance, if the provider offers it (ADR
    /// 0027); without it a key is known to be dry only by a 402.
    pub balance: Option<BalanceApi>,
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

const DEEPINFRA: Entry = Entry {
    provider: Provider::DeepInfra,
    url: "https://api.deepinfra.com/v1/openai/chat/completions",
    auth: Auth::Bearer,
    upstream_model: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    returned_model: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    body_bytes_max: CHECKED_BODY_BYTES_MAX,
    output_floor: 1,
    limit_key: LimitKey::MaxTokens,
    thinking_off: ThinkingOff::ReasoningDisabled,
    remove: ROUTING_KEYS,
    request_allow: CHAT_FIELDS,
    keep_only: THINKING_OFF_FIELDS,
    capacity_start: 32,
    // Its documented limit: 200 in flight per model per account.
    capacity_max: 200,
    balance: None,
};

const CHEAPER_INFERENCE: Entry = Entry {
    provider: Provider::CheaperInference,
    url: "https://api.cheaperinference.com/v1/chat/completions",
    auth: Auth::Bearer,
    upstream_model: "deepseek-v4.1-flash-1017",
    returned_model: "deepseek-v4.1-flash-1017",
    // Takes 1 MiB, refuses 4.5 MiB with 413 (FUNCTION_PAYLOAD_TOO_LARGE): the smallest limit of
    // release one, so routing sends it only small bodies.
    body_bytes_max: MIB,
    // An output limit of 1 gives 16 tokens, as Surplus does.
    output_floor: 16,
    limit_key: LimitKey::MaxTokens,
    thinking_off: ThinkingOff::ReasoningDisabled,
    remove: ROUTING_KEYS,
    request_allow: CHAT_FIELDS,
    keep_only: THINKING_OFF_FIELDS,
    capacity_start: 32,
    capacity_max: CAPACITY_CEILING,
    balance: Some(BalanceApi {
        url: "https://api.cheaperinference.com/v1/account/balance",
        form: BalanceForm::UsdNumber,
    }),
};

const SURPLUS: Entry = Entry {
    provider: Provider::Surplus,
    url: "https://api.surplusintelligence.ai/v1/chat/completions",
    auth: Auth::Bearer,
    upstream_model: "deepseek-v4.1-flash-1017",
    returned_model: "deepseek-v4.1-flash-1017",
    // Takes 10 MiB, refuses 13.5 MiB with 413 ("10 MB").
    body_bytes_max: 10 * MIB,
    output_floor: 16,
    limit_key: LimitKey::MaxTokens,
    thinking_off: ThinkingOff::ReasoningDisabled,
    remove: ROUTING_KEYS,
    request_allow: CHAT_FIELDS,
    keep_only: THINKING_OFF_FIELDS,
    capacity_start: 32,
    capacity_max: CAPACITY_CEILING,
    balance: Some(BalanceApi {
        url: "https://api.surplusintelligence.ai/v1/payments/balance",
        form: BalanceForm::MicroUsdString,
    }),
};

const OPENSCALE: Entry = Entry {
    provider: Provider::OpenScale,
    url: "https://api.openscale.so/v1/chat/completions",
    auth: Auth::Bearer,
    upstream_model: "deepseek/deepseek-v4.1-flash",
    returned_model: "deepseek/deepseek-v4.1-flash-1017",
    body_bytes_max: CHECKED_BODY_BYTES_MAX,
    output_floor: 1,
    limit_key: LimitKey::MaxTokens,
    thinking_off: ThinkingOff::ReasoningDisabled,
    remove: ROUTING_KEYS,
    request_allow: CHAT_FIELDS,
    keep_only: THINKING_OFF_FIELDS,
    // 14 of 16 parallel streams succeeded: 4 is the level it carried whole.
    capacity_start: 4,
    capacity_max: CAPACITY_CEILING,
    balance: None,
};

const ENGY: Entry = Entry {
    provider: Provider::Engy,
    url: "https://api.engy.ai/v1/chat/completions",
    auth: Auth::Bearer,
    upstream_model: "deepseek-v4.1-flash-1017",
    returned_model: "deepseek-v4.1-flash-1017",
    body_bytes_max: CHECKED_BODY_BYTES_MAX,
    output_floor: 1,
    limit_key: LimitKey::MaxTokens,
    thinking_off: ThinkingOff::ReasoningDisabled,
    remove: ROUTING_KEYS,
    request_allow: CHAT_FIELDS,
    keep_only: THINKING_OFF_FIELDS,
    capacity_start: 32,
    capacity_max: CAPACITY_CEILING,
    balance: None,
};

const RED_PILL: Entry = Entry {
    provider: Provider::RedPill,
    url: "https://api.redpill.ai/v1/chat/completions",
    auth: Auth::Bearer,
    upstream_model: "deepseek/deepseek-v4.1-flash-1017",
    returned_model: "deepseek/deepseek-v4.1-flash-1017",
    body_bytes_max: CHECKED_BODY_BYTES_MAX,
    output_floor: 1,
    limit_key: LimitKey::MaxTokens,
    thinking_off: ThinkingOff::ReasoningDisabled,
    remove: ROUTING_KEYS,
    request_allow: CHAT_FIELDS,
    keep_only: THINKING_OFF_FIELDS,
    capacity_start: 32,
    capacity_max: CAPACITY_CEILING,
    balance: None,
};

/// The dev image's fake provider. Its URL is a placeholder: the dev proxy reads `SN46_FAKE_URL`
/// instead. 4.5 MB, so the size scenario routes past it on the dev stack (X10).
#[cfg(feature = "dev")]
const FAKE: Entry = Entry {
    provider: Provider::Fake,
    url: "http://fake.invalid/v1/chat/completions",
    auth: Auth::Bearer,
    upstream_model: "deepseek-v4.1-flash-1017",
    returned_model: "deepseek-v4.1-flash-1017",
    body_bytes_max: 9 * MIB / 2,
    output_floor: 1,
    limit_key: LimitKey::MaxTokens,
    thinking_off: ThinkingOff::ReasoningDisabled,
    remove: ROUTING_KEYS,
    request_allow: CHAT_FIELDS,
    keep_only: THINKING_OFF_FIELDS,
    capacity_start: 64,
    capacity_max: CAPACITY_CEILING,
    // The fake provider's balance (dev image): the loop drains it to test the runway close.
    balance: Some(BalanceApi {
        url: "http://fake.invalid/v1/payments/balance",
        form: BalanceForm::MicroUsdString,
    }),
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

impl Entry {
    /// What every entry must be. Run by the tests over the whole table, and in debug builds by
    /// whoever builds a rewrite or a cleaner from an entry.
    pub fn debug_check(&self) {
        debug_assert!(self.url.starts_with("https://") || cfg!(feature = "dev"));
        debug_assert!(self.url.ends_with("/chat/completions"));
        debug_assert!(!self.upstream_model.is_empty() && !self.returned_model.is_empty());
        debug_assert!(self.body_bytes_max >= MIB, "a provider must take 1 MiB to be usable");
        debug_assert!(self.body_bytes_max <= CHECKED_BODY_BYTES_MAX);
        debug_assert!(self.output_floor >= 1);
        debug_assert!(!self.keep_only.is_empty(), "S3: every provider has a response allow list");
        debug_assert!(
            self.keep_only.iter().all(|rule| !rule.key.starts_with("reasoning")
                || rule.scope != sn46_wire::classify::Scope::Delta),
            "ADR 0005: no reasoning text reaches a customer"
        );
        debug_assert!(
            !self.request_allow.is_empty(),
            "S2: every provider has a request allow list"
        );
        debug_assert!((1..=self.capacity_max).contains(&self.capacity_start));
        debug_assert!(self.capacity_max <= CAPACITY_CEILING);
        debug_assert!(
            self.balance.is_none_or(|b| {
                let host = |url: &str| url.split('/').nth(2).map(str::to_owned);
                (b.url.starts_with("https://") || cfg!(feature = "dev"))
                    && host(b.url) == host(self.url)
            }),
            "a balance endpoint on the chat host, so the egress allows nothing new"
        );
    }
}
