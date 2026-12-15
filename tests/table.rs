//! The table against the provider check it was filled from, and against the rules for an entry.

use sn46_providers::{
    CAPACITY_CEILING, Entry, Listing, WHITELISTED, entry, listing, response_allow,
};
use std::collections::BTreeMap;

use sn46_types::ids::{Model, Provider};
use sn46_types::request::ServingMode;
use sn46_wire::clean::{CleanConfig, Cleaner};
use sn46_wire::rewrite::CHAT_FIELDS;
use sn46_wire::rewrite::{Rewrite, RewriteConfig};

/// The provider checks the table was filled from (`results.jsonl`, no secrets in them), copied
/// here so the test reads the same bytes in every checkout; the newest first. 30 Nov:
/// `campaigns/providers-20261130/`; 1 Dec (DeepInfra, Cheaper Inference, Surplus):
/// `campaigns/v2-phala-20261201/provider-check-2/`; 1 Dec (RedPill):
/// `campaigns/v2-phala-20261201/provider-check-redpill/`; 15 Dec (OpenScale asked by dated id):
/// `campaigns/openscale-pin-20261215/overlap/`.
const RECORDS: [&str; 4] = [
    include_str!("provider-check-20261215-openscale.jsonl"),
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
        let ds = entry.model(Model::DeepSeekV41Flash).expect("every provider serves DeepSeek");
        assert_eq!(ds.upstream_model, r["model"], "{:?}: the id the check asked", entry.provider);
        assert_eq!(ds.returned_model, r["model_returned"], "{:?}", entry.provider);
        assert_eq!(ds.returned_model, r["model_returned_stream"], "{:?}", entry.provider);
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
        assert_eq!(u64::from(ds.output_floor), floor, "{:?}", entry.provider);
        let overlap = checks["overlap"]["verified_overlap"].as_u64().unwrap();
        assert!(u64::from(entry.capacity_max) >= overlap, "{:?}: starts above", entry.provider);
    }
}

#[test]
fn every_entry_holds_the_rules_and_builds_a_rewrite_and_a_cleaner() {
    for entry in whitelisted() {
        entry.debug_check();
        assert!(entry.url.starts_with("https://"), "{:?}", entry.provider);
        assert!(entry.capacity_max <= CAPACITY_CEILING);
        for row in entry.models {
            Rewrite::new(RewriteConfig {
                upstream_model: row.upstream_model,
                limit_key: entry.limit_key,
                remove: entry.remove,
                allow: Some(row.request_allow),
                body_bytes_max: entry.body_bytes_max as usize,
                thinking_on: sn46_providers::thinking_on(row.model),
            })
            .unwrap_or_else(|e| panic!("{:?} {:?}: {e}", entry.provider, row.model));
            Cleaner::new(CleanConfig {
                public_model: row.model.public_id(),
                strip: &[],
                keep_only: Some(response_allow(row.model.mode())),
                keep_comments: false,
                force_shape: true,
            })
            .unwrap_or_else(|e| panic!("{:?} {:?}: {e}", entry.provider, row.model));
        }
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
fn no_thinking_off_row_lets_reasoning_text_reach_a_customer() {
    // Codex gate pass 2, ADR 0005: with thinking off, `reasoning_content` and `reasoning` are
    // dropped even when a provider sends them.
    let event = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\",\"reasoning_content\":\"Let me think\",\"reasoning\":\"Let me think\"}}]}\n\n";
    for entry in whitelisted() {
        let mut cleaner = Cleaner::new(CleanConfig {
            public_model: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            strip: &[],
            keep_only: Some(response_allow(ServingMode::ThinkingOff)),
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
    for mode in [ServingMode::ThinkingOff, ServingMode::ThinkingOn] {
        let mut cleaner = Cleaner::new(CleanConfig {
            public_model: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            strip: &[],
            keep_only: Some(response_allow(mode)),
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
            "{mode:?}: {out}"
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

/// The 4 Dec probe of the three new models (`campaigns/multimodel-20261204/probe/`, no secrets):
/// every row, then GLM again with thinking on (it always reasons at four providers), then which
/// delta key carried the reasoning text. The newest record of a row wins.
/// 15 Dec: OpenScale GLM asked by dated id (`campaigns/openscale-pin-20261215/probe/`).
const PROBES: [&str; 3] = [
    include_str!("probe-20261215-openscale-glm.jsonl"),
    include_str!("probe-20261204-glm-on.jsonl"),
    include_str!("probe-20261204.jsonl"),
];
/// Which delta key carried the reasoning: OpenScale GLM by dated id on 15 Dec first.
const FIELDS: [&str; 2] = [
    include_str!("probe-20261215-openscale-glm-fields.jsonl"),
    include_str!("probe-20261204-fields.jsonl"),
];

fn probe(provider: &str, family: &str) -> Option<serde_json::Value> {
    PROBES
        .iter()
        .flat_map(|record| record.lines())
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .find(|r| r["provider"] == provider && r["family"] == family)
}

fn family(model: Model) -> Option<&'static str> {
    match model {
        Model::DeepSeekV41Flash => None,
        Model::Glm53Flash => Some("glm"),
        Model::KimiK31Pro => Some("kimi"),
        Model::Qwen38_27b => Some("qwen"),
    }
}

/// Sampling fields only: a row that refuses one drops it (decision 17).
/// Sampling fields a provider began to refuse after the probe of 4 Dec: Engy's Kimi takes no
/// `temperature` but 1 since 7 Dec (gamma loop, `t1-kimi-engy-*`).
const REFUSED_SINCE: [(&str, &str, &str); 1] = [("engy", "kimi", "temperature")];

const SAMPLING: [&str; 10] = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "stop",
    "logit_bias",
];

#[test]
fn every_new_model_row_agrees_with_the_probe() {
    for entry in whitelisted() {
        for row in entry.models {
            let Some(family) = family(row.model) else { continue };
            let who = format!("{:?} {family}", entry.provider);
            let r = probe(entry.provider.as_str(), family).unwrap_or_else(|| panic!("{who}"));
            assert_eq!(r["model"], row.upstream_model, "{who}");
            assert_eq!(r["model_returned"], row.returned_model, "{who}");
            assert_eq!(r["thinking"], true, "{who}: every new model is served thinking");
            assert_eq!(row.model.mode(), ServingMode::ThinkingOn, "{who}");
            for check in ["mode", "includes", "cap", "tools"] {
                assert_eq!(r[check]["ok"], true, "{who}: {check}");
            }
            assert_eq!(row.lacks.images, r["image"]["ok"] != true, "{who}: images");
            let refused: Vec<&str> = r["params"]["fields"]
                .as_object()
                .unwrap()
                .iter()
                .filter(|(_, status)| **status != 200)
                .map(|(k, _)| k.as_str())
                .chain(
                    REFUSED_SINCE
                        .iter()
                        .filter(|(p, f, _)| *p == entry.provider.as_str() && *f == family)
                        .map(|(_, _, k)| *k),
                )
                .collect();
            let functions = refused.contains(&"functions") || refused.contains(&"function_call");
            assert_eq!(row.lacks.functions, functions, "{who}: functions");
            assert!(!refused.contains(&"logprobs") && !refused.contains(&"response_format"));
            let dropped: Vec<&str> =
                CHAT_FIELDS.iter().copied().filter(|k| !row.request_allow.contains(k)).collect();
            let sampling: Vec<&str> = CHAT_FIELDS
                .iter()
                .copied()
                .filter(|k| SAMPLING.contains(k) && refused.contains(k))
                .collect();
            assert_eq!(dropped, sampling, "{who}: exactly the refused sampling fields drop");
        }
    }
}

#[test]
fn every_thinking_row_streams_reasoning_as_reasoning_content() {
    let fields: Vec<serde_json::Value> =
        FIELDS.iter().flat_map(|f| f.lines()).map(|l| serde_json::from_str(l).unwrap()).collect();
    for entry in whitelisted() {
        for row in entry.models {
            let Some(family) = family(row.model) else { continue };
            let r = fields.iter().find(|f| f[0] == entry.provider.as_str() && f[1] == family);
            let r = r.unwrap_or_else(|| panic!("{:?} {family}", entry.provider));
            // A row that sent no reasoning on the trivial prompt (OpenScale Kimi) sent no
            // `reasoning` alone either.
            assert!(r[2].get("reasoning").is_none() || r[2].get("reasoning_content").is_some());
        }
    }
    // Cheaper Inference sends GLM's reasoning only as `reasoning`: not whitelisted for it.
    let ci = fields.iter().find(|f| f[0] == "cheaperinference" && f[1] == "glm").unwrap();
    assert!(ci[2].get("reasoning_content").is_none());
    assert!(entry(Provider::CheaperInference).unwrap().model(Model::Glm53Flash).is_none());
}

#[test]
fn every_probed_row_that_passed_is_whitelisted_but_cheaper_inference_glm_and_qwen() {
    for (family, model) in
        [("glm", Model::Glm53Flash), ("kimi", Model::KimiK31Pro), ("qwen", Model::Qwen38_27b)]
    {
        for provider in WHITELISTED {
            let passed = probe(provider.as_str(), family).is_some_and(|r| r["mode"]["ok"] == true);
            let listed = entry(provider).unwrap().model(model).is_some();
            // GLM: reasoning only as `reasoning`; Qwen: rendered at another effort, counted under
            // our floor.
            let left_out = provider == Provider::CheaperInference
                && matches!(model, Model::Glm53Flash | Model::Qwen38_27b);
            assert_eq!(listed, passed && !left_out, "{provider:?} {family}");
        }
    }
}

/// The forms probe (`campaigns/multimodel-20261204/probe/forms.py`): the canary prompt sent with
/// no switch, `reasoning.enabled`, and `reasoning_effort: high`.
#[test]
fn each_models_thinking_form_counts_the_prompt_as_most_rows_do() {
    let mut by_model: BTreeMap<String, Vec<(String, u64)>> = BTreeMap::new();
    for line in include_str!("probe-20261204-forms.jsonl").lines() {
        let row: serde_json::Value = serde_json::from_str(line).unwrap();
        let (provider, family) = (row[0].as_str().unwrap(), row[1].as_str().unwrap());
        if provider == "cheaperinference" && family != "kimi" {
            continue;
        }
        let model = match family {
            "glm" => Model::Glm53Flash,
            "kimi" => Model::KimiK31Pro,
            _ => Model::Qwen38_27b,
        };
        let form = match sn46_providers::thinking_on(model) {
            sn46_wire::rewrite::ThinkingOn::Ask => "enabled",
            sn46_wire::rewrite::ThinkingOn::ProviderDefault => "none",
        };
        let prompt = row[2][form]["prompt"].as_u64().unwrap();
        by_model.entry(family.to_owned()).or_default().push((provider.to_owned(), prompt));
    }
    // Under the chosen form every row of a model counts the canary prompt alike, but DeepInfra
    // Kimi, which counts 3 more whatever the form (its template adds a default system line).
    for (family, rows) in &by_model {
        let least = rows.iter().map(|r| r.1).min().unwrap();
        for (provider, prompt) in rows {
            let slack = if *family == "kimi" && provider == "deepinfra" { 4 } else { 0 };
            assert!(prompt - least <= slack, "{family} {provider} counts {prompt}, others {least}");
        }
    }
}

/// The catalogues of 10 Dec, cut to the ids the table asks for (and Surplus's other DeepSeek id,
/// listed at another price): `campaigns/uid99-emission-20261210/models/`.
fn catalogue(provider: Provider) -> Option<&'static str> {
    match provider {
        Provider::DeepInfra => Some(include_str!("catalogue-20261210/deepinfra.json")),
        Provider::CheaperInference => {
            Some(include_str!("catalogue-20261210/cheaperinference.json"))
        }
        Provider::Surplus => Some(include_str!("catalogue-20261210/surplus.json")),
        // 15 Dec, after the table moved to dated ids
        // (`campaigns/openscale-pin-20261215/catalogue/`): both DeepSeek ids are listed,
        // the undated one as checkpoint 1214.
        Provider::OpenScale => Some(include_str!("catalogue-20261215/openscale.json")),
        Provider::Engy => Some(include_str!("catalogue-20261210/engy.json")),
        _ => None,
    }
}

#[test]
fn every_catalogued_row_reads_a_price_and_deepseek_reads_the_prices_of_10_dec() {
    use sn46_providers::price::{PriceError, cost_row};
    use sn46_types::units::PerToken;
    for e in whitelisted() {
        let Some(body) = catalogue(e.provider) else {
            assert!(e.catalogue.is_none(), "{:?} has a catalogue and no test copy", e.provider);
            continue;
        };
        assert!(e.catalogue.is_some());
        for m in e.models {
            let row = cost_row(e.provider, m.model, body.as_bytes()).unwrap().row;
            assert!(row.cached <= row.prompt, "{:?} {:?}", e.provider, m.model);
        }
    }
    // 10 Dec, dollars per million (input / cached / output), as in the price-check issue.
    let ds =
        |p| cost_row(p, Model::DeepSeekV41Flash, catalogue(p).unwrap().as_bytes()).unwrap().row;
    let units = |prompt, cached, completion| PerToken { prompt, cached, completion };
    assert_eq!(ds(Provider::Surplus), units(1749, 51, 7350));
    assert_eq!(ds(Provider::CheaperInference), units(720, 15, 2880));
    assert_eq!(ds(Provider::DeepInfra), units(2000, 60, 6000), "list price, no discount");
    assert_eq!(ds(Provider::Engy), units(600, 60, 2400));
    assert_eq!(ds(Provider::OpenScale), units(600, 30, 2400));
    // Cache writes billed on their own: Cheaper Inference and Surplus, at the input price.
    let write = |p| {
        cost_row(p, Model::DeepSeekV41Flash, catalogue(p).unwrap().as_bytes()).unwrap().cache_write
    };
    assert_eq!(write(Provider::CheaperInference), Some(720));
    assert_eq!(write(Provider::Surplus), Some(1749));
    assert_eq!(write(Provider::DeepInfra), None);
    let body = catalogue(Provider::Engy).unwrap().as_bytes();
    assert_eq!(
        cost_row(Provider::RedPill, Model::DeepSeekV41Flash, body),
        Err(PriceError::NoCatalogue)
    );
    assert_eq!(
        cost_row(Provider::CheaperInference, Model::Qwen38_27b, body),
        Err(PriceError::NotServed)
    );
    let other = catalogue(Provider::DeepInfra).unwrap().as_bytes();
    assert_eq!(cost_row(Provider::Engy, Model::DeepSeekV41Flash, other), Err(PriceError::Missing));
}

#[test]
fn openscale_is_asked_by_dated_id() {
    // Since 15 Dec 2026 OpenScale's undated DeepSeek id is checkpoint 1214; its answers name the
    // undated id whatever was asked.
    let Listing::Whitelisted(e) = listing(Provider::OpenScale) else { panic!("whitelisted") };
    let ds = e.model(Model::DeepSeekV41Flash).unwrap();
    assert_eq!(ds.upstream_model, "deepseek/deepseek-v4.1-flash-1017");
    assert_eq!(ds.returned_model, "deepseek/deepseek-v4.1-flash");
    let glm = e.model(Model::Glm53Flash).unwrap();
    assert_eq!(
        (glm.upstream_model, glm.returned_model),
        ("z-ai/glm-5.3-flash-0828", "z-ai/glm-5.3-flash-0828")
    );
}

#[test]
fn openscale_deepseek_is_priced_by_its_dated_id() {
    use sn46_providers::price::cost_row;
    use sn46_types::units::PerToken;
    // Both DeepSeek ids are listed at one price on 15 Dec: price the undated one tenfold, and the
    // row must not move.
    let mut doc: serde_json::Value =
        serde_json::from_str(include_str!("catalogue-20261215/openscale.json")).unwrap();
    let undated = doc["data"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|m| m["id"] == "deepseek/deepseek-v4.1-flash")
        .unwrap();
    for price in undated["input_modalities"][0]["pricing"].as_array_mut().unwrap() {
        if price["type"] == "prompt" {
            price["cost_usd"] = "0.0000006".into();
        }
    }
    let body = serde_json::to_vec(&doc).unwrap();
    let row = cost_row(Provider::OpenScale, Model::DeepSeekV41Flash, &body).unwrap().row;
    assert_eq!(row, PerToken { prompt: 600, cached: 30, completion: 2400 });
}
