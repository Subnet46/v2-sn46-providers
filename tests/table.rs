//! The table against the provider check it was filled from, and against the rules for an entry.

use sn46_providers::{CAPACITY_CEILING, Entry, Listing, WHITELISTED, entry, listing};
use sn46_types::ids::Provider;
use sn46_wire::clean::{CleanConfig, Cleaner};
use sn46_wire::rewrite::{Rewrite, RewriteConfig};

/// The provider checks the table was filled from (`results.jsonl`, no secrets in them), copied
/// here so the test reads the same bytes in every checkout; the newest first. 30 Nov:
/// `campaigns/providers-20261130/`; 1 Dec (DeepInfra, Cheaper Inference, Surplus):
/// `campaigns/v2-phala-20261201/provider-check-2/`; 1 Dec (RedPill):
/// `campaigns/v2-phala-20261201/provider-check-redpill/`.
const RECORDS: [&str; 3] = [
    include_str!("provider-check-20261201-redpill.jsonl"),
    include_str!("provider-check-20261201.jsonl"),
    include_str!("provider-check-20261130.jsonl"),
];

/// A provider's newest check.
fn record(name: &str) -> serde_json::Value {
    RECORDS
        .iter()
        .flat_map(|record| record.lines())
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .find(|r| r["provider"] == name)
        .unwrap_or_else(|| panic!("{name} is not in a provider check record"))
}

fn whitelisted() -> Vec<Entry> {
    Provider::ALL.into_iter().filter_map(entry).collect()
}

#[test]
fn exactly_the_release_one_providers_are_whitelisted() {
    let listed: Vec<Provider> = whitelisted().iter().map(|e| e.provider).collect();
    assert_eq!(listed, WHITELISTED);
    assert_eq!(listing(Provider::Gm), Listing::NotWhitelisted, "gm waits (ADR 0022)");
    assert!(
        matches!(listing(Provider::CheaperInference), Listing::Whitelisted(_)),
        "Cheaper Inference joined release one on 1 Dec (1 MiB bodies)"
    );
    assert!(
        matches!(listing(Provider::RedPill), Listing::Whitelisted(_)),
        "RedPill joined release one on 1 Dec"
    );
    for provider in Provider::ALL {
        if let Some(entry) = entry(provider) {
            assert_eq!(entry.provider, provider, "an entry names its own provider");
        }
    }
}

#[test]
fn every_whitelisted_entry_agrees_with_its_provider_check() {
    for entry in whitelisted() {
        let r = record(entry.provider.as_str());
        assert_eq!(r["ok"], true, "{:?} passed the check", entry.provider);
        let base = r["base_url"].as_str().unwrap().trim_end_matches('/');
        assert_eq!(entry.url, format!("{base}/chat/completions"), "{:?}", entry.provider);
        assert_eq!(
            entry.upstream_model, r["model"],
            "{:?}: the id the check asked for",
            entry.provider
        );
        assert_eq!(entry.returned_model, r["model_returned"], "{:?}", entry.provider);
        assert_eq!(entry.returned_model, r["model_returned_stream"], "{:?}", entry.provider);
        assert_eq!(r["auth"], "bearer");
        assert_eq!(r["thinking_off_form"], serde_json::json!({"reasoning": {"enabled": false}}));
        let checks = &r["checks"];
        let accepted_mib = checks["body_size"]["accepted_mib"].as_f64().unwrap();
        let accepted = (accepted_mib * 1024.0 * 1024.0) as u32;
        assert_eq!(
            entry.body_bytes_max, accepted,
            "{:?}: the largest body it took",
            entry.provider
        );
        let floor = checks["output_limit"]["tokens_for_limit_1"].as_u64().unwrap();
        assert_eq!(u64::from(entry.output_floor), floor, "{:?}", entry.provider);
        let overlap = checks["overlap"]["verified_overlap"].as_u64().unwrap();
        assert_eq!(u64::from(entry.capacity_start), overlap, "{:?}", entry.provider);
    }
}

#[test]
fn every_entry_holds_the_rules_and_builds_a_rewrite_and_a_cleaner() {
    for entry in whitelisted() {
        entry.debug_check();
        assert!(entry.url.starts_with("https://"), "{:?}", entry.provider);
        assert!(!entry.keep_only.is_empty(), "S3 allow list for {:?}", entry.provider);
        assert!(entry.capacity_max <= CAPACITY_CEILING);
        Rewrite::new(RewriteConfig {
            upstream_model: entry.upstream_model,
            limit_key: entry.limit_key,
            remove: entry.remove,
            allow: Some(entry.request_allow),
            body_bytes_max: entry.body_bytes_max as usize,
        })
        .unwrap_or_else(|e| panic!("{:?}: {e}", entry.provider));
        Cleaner::new(CleanConfig {
            public_model: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            strip: &[],
            keep_only: Some(entry.keep_only),
            keep_comments: false,
            force_shape: true,
        })
        .unwrap_or_else(|e| panic!("{:?}: {e}", entry.provider));
    }
}

#[test]
fn no_entry_names_a_host_outside_https() {
    for entry in whitelisted() {
        let host = entry.url.trim_start_matches("https://").split('/').next().unwrap();
        assert!(!host.is_empty() && !host.contains(':') && !host.contains('@'), "{host}");
    }
}

#[test]
fn no_entry_lets_reasoning_text_reach_a_customer() {
    // Codex gate pass 2, ADR 0005: with thinking off, `reasoning_content` and `reasoning` are
    // dropped even when a provider sends them.
    let event = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\",\"reasoning_content\":\"Let me think\",\"reasoning\":\"Let me think\"}}]}\n\n";
    for entry in whitelisted() {
        let mut cleaner = Cleaner::new(CleanConfig {
            public_model: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            strip: &[],
            keep_only: Some(entry.keep_only),
            keep_comments: false,
            force_shape: true,
        })
        .unwrap();
        let mut splitter = sn46_wire::sse::Splitter::new(sn46_wire::sse::EVENT_BYTES_MAX);
        let mut out = Vec::new();
        splitter
            .feed(event.as_bytes(), |e| {
                cleaner.event(&e, &mut out);
            })
            .unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(out.contains(r#""content":"ok""#), "{:?}: {out}", entry.provider);
        assert!(!out.contains("Let me think"), "{:?} forwards reasoning: {out}", entry.provider);
    }
}

#[test]
fn the_thinking_off_list_is_the_openai_list_less_reasoning() {
    use sn46_wire::clean::{OPENAI_FIELDS, StripRule, THINKING_OFF_FIELDS};
    let less: Vec<StripRule> =
        OPENAI_FIELDS.iter().copied().filter(|rule| rule.key != "reasoning_content").collect();
    assert_eq!(THINKING_OFF_FIELDS, less.as_slice());
    assert!(THINKING_OFF_FIELDS.iter().all(|rule| rule.key != "reasoning"));
}

#[test]
fn a_legacy_function_call_answer_reaches_the_customer() {
    // Codex gate pass 7: requests forward `functions` and `function_call`, so the answer's
    // `function_call` must pass every provider's response list.
    let event = "data: {\"choices\":[{\"index\":0,\"delta\":{\"function_call\":{\"name\":\"get\",\"arguments\":\"{}\"}},\"finish_reason\":\"function_call\"}]}\n\n";
    for entry in whitelisted() {
        let mut cleaner = Cleaner::new(CleanConfig {
            public_model: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            strip: &[],
            keep_only: Some(entry.keep_only),
            keep_comments: false,
            force_shape: true,
        })
        .unwrap();
        let mut splitter = sn46_wire::sse::Splitter::new(sn46_wire::sse::EVENT_BYTES_MAX);
        let mut out = Vec::new();
        splitter
            .feed(event.as_bytes(), |e| {
                cleaner.event(&e, &mut out);
            })
            .unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(
            out.contains(r#""function_call":{"name":"get","arguments":"{}"}"#),
            "{:?}: {out}",
            entry.provider
        );
    }
}

/// Balance answers (ADR 0027), in the documented shapes of 3 Dec: Surplus in micro-USD strings,
/// Cheaper Inference in USD numbers; keys of one account read the same account. Surplus names no
/// account in the answer (seen 3 Dec: no `deposit_address`), so its keys are each their own.
#[test]
fn balance_answers_read_in_micro_usd_with_their_account() {
    use sn46_providers::{BalanceForm, fnv1a};
    let surplus = br#"{"balance_usdc":"1","credit_balance_usdc":"142180000","fiat_held_usdc":"0"}"#;
    let read = BalanceForm::MicroUsdString.parse(surplus).unwrap();
    assert_eq!((read.micro_usd, read.account), (142_180_000, None));
    let cheaper =
        br#"{"object":"account.balance","available_usd":12.3456789,"workspace_name":"w"}"#;
    let read = BalanceForm::UsdNumber.parse(cheaper).unwrap();
    assert_eq!((read.micro_usd, read.account), (12_345_678, Some(fnv1a(b"w"))));
    let negative = br#"{"available_usd":-3.5,"workspace_name":"w"}"#;
    assert_eq!(BalanceForm::UsdNumber.parse(negative).unwrap().micro_usd, 0);
    // serde_json spells a small float with an exponent: read exactly, not refused.
    for (text, micro) in [("0.000001", 1), ("1e-6", 1), ("2.5e-5", 25), ("1.5E2", 150_000_000)] {
        let body = format!(r#"{{"available_usd":{text},"workspace_name":"w"}}"#);
        assert_eq!(
            BalanceForm::UsdNumber.parse(body.as_bytes()).unwrap().micro_usd,
            micro,
            "{text}"
        );
    }
    // Read from the text, not through an f64 (whose shortest spelling of this is 1e-6).
    let under = br#"{"available_usd":9.999999999999999e-7,"workspace_name":"w"}"#;
    assert_eq!(BalanceForm::UsdNumber.parse(under).unwrap().micro_usd, 0, "not a micro-USD");
    let long = br#"{"available_usd":12.34567891234567891234,"workspace_name":"w"}"#;
    assert_eq!(BalanceForm::UsdNumber.parse(long).unwrap().micro_usd, 12_345_678);
    assert!(
        BalanceForm::UsdNumber.parse(br#"{"available_usd":null,"workspace_name":"w"}"#).is_err()
    );
    let tiny = br#"{"available_usd":1e-7,"workspace_name":"w"}"#;
    assert_eq!(BalanceForm::UsdNumber.parse(tiny).unwrap().micro_usd, 0, "under a micro-USD");
    let huge = br#"{"available_usd":1e300,"workspace_name":"w"}"#;
    assert!(BalanceForm::UsdNumber.parse(huge).is_err(), "no such balance");
    let whole = br#"{"available_usd":7,"workspace_name":"w"}"#;
    assert_eq!(BalanceForm::UsdNumber.parse(whole).unwrap().micro_usd, 7_000_000);
    assert!(BalanceForm::UsdNumber.parse(br#"{"available_usd":"7"}"#).is_err());
    assert!(BalanceForm::UsdNumber.parse(br#"{"available_usd":7}"#).is_err(), "no account");
    assert!(BalanceForm::MicroUsdString.parse(br#"{"balance_usdc":"1"}"#).is_err(), "no amount");
    assert!(BalanceForm::MicroUsdString.parse(br#"{"credit_balance_usdc":1}"#).is_err());
    let big = vec![b' '; sn46_providers::BALANCE_BYTES_MAX + 1];
    assert!(BalanceForm::UsdNumber.parse(&big).is_err());
    // Only providers whose inference key reads its balance have an endpoint.
    let with: Vec<_> = sn46_providers::WHITELISTED
        .iter()
        .filter(|p| sn46_providers::entry(**p).is_some_and(|e| e.balance.is_some()))
        .collect();
    assert_eq!(with, [&Provider::CheaperInference, &Provider::Surplus]);
}
