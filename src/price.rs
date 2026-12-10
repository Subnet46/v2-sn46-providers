//! A provider's catalogue price for one of our models, as a cost row in units per token
//! (10,000 units = $1 per million tokens). Control reads it every epoch to keep a cost-plus card's
//! cost rows at the providers' prices (`campaigns/price-check-20261210/`).
//!
//! Each provider prices in its own shape; the price read is always the one of the exact model id
//! the proxy asks for (`ModelEntry::upstream_model`): a catalogue lists the same model under
//! several ids at different prices. A missing model, a missing field or a price that does not
//! parse is an error, never a zero. Prices are read from their text as sent, never through an f64
//! (STYLE.md: money is exact), and rounded up to a whole unit, so a row is never under the
//! provider's price; DeepInfra's prices are JSON floats written by a float printer
//! (`0.43999999999999995`), so they are rounded to the nearest unit instead.

use serde::Deserialize;
use serde_json::value::RawValue;
use sn46_types::ids::{Model, Provider};
use sn46_types::units::PerToken;

/// The largest catalogue read (Cheaper Inference's was 4.4 MB on 10 Dec, 750 models).
pub const CATALOGUE_BYTES_MAX: usize = 16 * 1024 * 1024;

/// Where a provider lists its models and prices: `GET`, answered as an OpenAI model list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Catalogue {
    /// https only.
    pub url: &'static str,
    /// Whether the list needs a key (`Authorization: Bearer`); the others are public.
    pub keyed: bool,
    pub shape: Shape,
}

/// How a catalogue entry prices a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// `pricing.{prompt, input_cache_read, completion}`: USD per token as strings (Surplus, Engy).
    UsdPerToken,
    /// `metadata.pricing.{input_tokens, cache_read_tokens, output_tokens}`: USD per million as
    /// JSON numbers, the list price; the account's `discount` is not applied (Niki, 10 Dec).
    DeepInfra,
    /// Typed lists: `input_modalities[type=text].pricing[type=prompt|cached_prompt]` and
    /// `output_modalities[type=text].pricing[type=completion]`, `cost_usd` per token as strings.
    OpenScale,
    /// `pricing.{input,cache_read_input,output}_per_million`: USD per million as strings, the
    /// catalogue's current discount applied (Niki, 10 Dec).
    CheaperInference,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PriceError {
    #[error("the provider has no catalogue in this table")]
    NoCatalogue,
    #[error("the provider does not serve this model in this table")]
    NotServed,
    #[error("the catalogue is larger than any catalogue")]
    Size,
    #[error("the catalogue is not a model list")]
    Shape,
    #[error("the catalogue does not list the model")]
    Missing,
    #[error("the catalogue lists the model twice")]
    Twice,
    #[error("the model's price is missing, zero or not a price")]
    Price,
}

impl PriceError {
    /// A short, fixed word for the log.
    pub const fn why(self) -> &'static str {
        match self {
            Self::NoCatalogue => "no_catalogue",
            Self::NotServed => "not_served",
            Self::Size => "size",
            Self::Shape => "shape",
            Self::Missing => "model_missing",
            Self::Twice => "model_twice",
            Self::Price => "price",
        }
    }
}

/// A model's price in a provider's catalogue, in units per token: the cost row, and the price of
/// a cache write where the provider bills one of its own (ADR 0028: it counts as fresh prompt in
/// the price gate when higher).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CatalogueCost {
    pub row: PerToken,
    pub cache_write: Option<u64>,
}

/// The price of `model` at `provider`, read from its catalogue answer `body`.
pub fn cost_row(
    provider: Provider,
    model: Model,
    body: &[u8],
) -> Result<CatalogueCost, PriceError> {
    let entry = crate::entry(provider).ok_or(PriceError::NoCatalogue)?;
    let catalogue = entry.catalogue.ok_or(PriceError::NoCatalogue)?;
    let id = entry.model(model).ok_or(PriceError::NotServed)?.upstream_model;
    if body.len() > CATALOGUE_BYTES_MAX {
        return Err(PriceError::Size);
    }
    let raw = listed(body, id)?;
    match catalogue.shape {
        Shape::UsdPerToken => usd_per_token(raw),
        Shape::DeepInfra => deep_infra(raw),
        Shape::OpenScale => open_scale(raw),
        Shape::CheaperInference => cheaper_inference(raw),
    }
}

#[derive(Deserialize)]
struct List<'a> {
    #[serde(borrow)]
    data: Vec<&'a RawValue>,
}

#[derive(Deserialize)]
struct Id<'a> {
    #[serde(borrow)]
    id: std::borrow::Cow<'a, str>,
}

/// The one entry of the list whose `id` is `id`.
fn listed<'a>(body: &'a [u8], id: &str) -> Result<&'a RawValue, PriceError> {
    let list: List<'a> = serde_json::from_slice(body).map_err(|_| PriceError::Shape)?;
    let mut found = None;
    for raw in list.data {
        // An entry without a string id is not ours, whatever else it holds.
        let Ok(entry) = serde_json::from_str::<Id<'_>>(raw.get()) else { continue };
        if entry.id == id {
            if found.is_some() {
                return Err(PriceError::Twice);
            }
            found = Some(raw);
        }
    }
    found.ok_or(PriceError::Missing)
}

/// How a price's text becomes whole units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Round {
    Up,
    Nearest,
}

/// Units per token from a price `per` USD per token (`Usd::Token`) or per million tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Usd {
    Token,
    Million,
}

impl Usd {
    /// The power of ten from the price's unit to ours: 1 USD per token is 1e10 units, 1 USD per
    /// million tokens is 1e4.
    const fn shift(self) -> usize {
        match self {
            Self::Token => 10,
            Self::Million => 4,
        }
    }
}

/// A price's decimal text (`0.0000001749`, `0.2`, `1e-7`) in whole units, nonzero.
fn units(text: &str, per: Usd, round: Round) -> Result<u64, PriceError> {
    let plain = crate::plain_decimal(text).ok_or(PriceError::Price)?;
    let (whole, fraction) = plain.split_once('.').unwrap_or((&plain, ""));
    let shift = per.shift();
    let kept: String = fraction.chars().chain(std::iter::repeat('0')).take(shift).collect();
    let rest = fraction.get(shift..).unwrap_or("");
    let value = format!("{whole}{kept}").parse::<u64>().map_err(|_| PriceError::Price)?;
    let carry = match round {
        Round::Up => rest.bytes().any(|b| b != b'0'),
        Round::Nearest => rest.bytes().next().is_some_and(|b| b >= b'5'),
    };
    let value = value.checked_add(u64::from(carry)).ok_or(PriceError::Price)?;
    if value == 0 {
        return Err(PriceError::Price);
    }
    Ok(value)
}

/// A cache-write price: absent or zero is none (the provider bills no write of its own).
fn write_price(text: Option<String>, per: Usd) -> Result<Option<u64>, PriceError> {
    let Some(text) = text else { return Ok(None) };
    let zero =
        crate::plain_decimal(&text).is_some_and(|p| p.bytes().all(|b| matches!(b, b'0' | b'.')));
    if zero {
        return Ok(None);
    }
    units(&text, per, Round::Up).map(Some)
}

/// A JSON string's text, or a JSON number's.
fn text(raw: &RawValue) -> Result<String, PriceError> {
    let raw = raw.get();
    if raw.starts_with('"') {
        return serde_json::from_str::<String>(raw).map_err(|_| PriceError::Price);
    }
    Ok(raw.to_owned())
}

fn row(prompt: u64, cached: u64, completion: u64) -> CatalogueCost {
    CatalogueCost { row: PerToken { prompt, cached, completion }, cache_write: None }
}

fn usd_per_token(raw: &RawValue) -> Result<CatalogueCost, PriceError> {
    #[derive(Deserialize)]
    struct Entry<'a> {
        #[serde(borrow)]
        pricing: Prices<'a>,
    }
    #[derive(Deserialize)]
    struct Prices<'a> {
        #[serde(borrow)]
        prompt: &'a RawValue,
        #[serde(borrow)]
        input_cache_read: &'a RawValue,
        #[serde(borrow)]
        completion: &'a RawValue,
        #[serde(borrow, default)]
        input_cache_write: Option<&'a RawValue>,
    }
    let p = serde_json::from_str::<Entry<'_>>(raw.get()).map_err(|_| PriceError::Price)?.pricing;
    let read = |v: &RawValue| units(&text(v)?, Usd::Token, Round::Up);
    let write = p.input_cache_write.map(text).transpose()?;
    Ok(CatalogueCost {
        cache_write: write_price(write, Usd::Token)?,
        ..row(read(p.prompt)?, read(p.input_cache_read)?, read(p.completion)?)
    })
}

fn deep_infra(raw: &RawValue) -> Result<CatalogueCost, PriceError> {
    #[derive(Deserialize)]
    struct Entry<'a> {
        #[serde(borrow)]
        metadata: Metadata<'a>,
    }
    #[derive(Deserialize)]
    struct Metadata<'a> {
        #[serde(borrow)]
        pricing: Prices<'a>,
    }
    #[derive(Deserialize)]
    struct Prices<'a> {
        #[serde(borrow)]
        input_tokens: &'a RawValue,
        #[serde(borrow)]
        cache_read_tokens: &'a RawValue,
        #[serde(borrow)]
        output_tokens: &'a RawValue,
    }
    let entry = serde_json::from_str::<Entry<'_>>(raw.get()).map_err(|_| PriceError::Price)?;
    let p = entry.metadata.pricing;
    let read = |v: &RawValue| {
        // Numbers only: a quoted price is another shape than the one this reads.
        if v.get().starts_with('"') {
            return Err(PriceError::Price);
        }
        units(v.get(), Usd::Million, Round::Nearest)
    };
    Ok(row(read(p.input_tokens)?, read(p.cache_read_tokens)?, read(p.output_tokens)?))
}

fn open_scale(raw: &RawValue) -> Result<CatalogueCost, PriceError> {
    #[derive(Deserialize)]
    struct Entry {
        input_modalities: Vec<Modality>,
        output_modalities: Vec<Modality>,
    }
    #[derive(Deserialize)]
    struct Modality {
        #[serde(rename = "type")]
        kind: String,
        #[serde(default)]
        pricing: Vec<Price>,
    }
    #[derive(Deserialize)]
    struct Price {
        #[serde(rename = "type")]
        kind: String,
        unit: String,
        cost_usd: String,
    }
    let entry: Entry = serde_json::from_str(raw.get()).map_err(|_| PriceError::Price)?;
    let price = |modalities: &[Modality], kind: &str| -> Result<u64, PriceError> {
        let mut prices = modalities
            .iter()
            .filter(|m| m.kind == "text")
            .flat_map(|m| m.pricing.iter())
            .filter(|p| p.kind == kind);
        let (Some(price), None) = (prices.next(), prices.next()) else {
            return Err(PriceError::Price);
        };
        if price.unit != "token" {
            return Err(PriceError::Price);
        }
        units(&price.cost_usd, Usd::Token, Round::Up)
    };
    Ok(row(
        price(&entry.input_modalities, "prompt")?,
        price(&entry.input_modalities, "cached_prompt")?,
        price(&entry.output_modalities, "completion")?,
    ))
}

fn cheaper_inference(raw: &RawValue) -> Result<CatalogueCost, PriceError> {
    #[derive(Deserialize)]
    struct Entry {
        pricing: Prices,
    }
    #[derive(Deserialize)]
    struct Prices {
        currency: String,
        input_per_million: String,
        cache_read_input_per_million: String,
        output_per_million: String,
        #[serde(default)]
        cache_write_input_per_million: Option<String>,
    }
    let p = serde_json::from_str::<Entry>(raw.get()).map_err(|_| PriceError::Price)?.pricing;
    if p.currency != "USD" {
        return Err(PriceError::Price);
    }
    let read = |v: &str| units(v, Usd::Million, Round::Up);
    Ok(CatalogueCost {
        cache_write: write_price(p.cache_write_input_per_million, Usd::Million)?,
        ..row(
            read(&p.input_per_million)?,
            read(&p.cache_read_input_per_million)?,
            read(&p.output_per_million)?,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prices_become_whole_units_rounded_up_or_to_the_nearest() {
        assert_eq!(units("0.0000001749", Usd::Token, Round::Up), Ok(1749));
        assert_eq!(units("0.00000000005", Usd::Token, Round::Up), Ok(1));
        assert_eq!(units("0.001440000000000000000000", Usd::Million, Round::Up), Ok(15));
        assert_eq!(units("0.072000", Usd::Million, Round::Up), Ok(720));
        assert_eq!(units("1e-7", Usd::Token, Round::Up), Ok(1000));
        assert_eq!(units("0.43999999999999995", Usd::Million, Round::Nearest), Ok(4400));
        assert_eq!(units("0.20000000000000001", Usd::Million, Round::Nearest), Ok(2000));
        assert_eq!(units("0.006", Usd::Million, Round::Nearest), Ok(60));
        assert_eq!(units("0", Usd::Token, Round::Up), Err(PriceError::Price));
        assert_eq!(units("0.00004", Usd::Million, Round::Nearest), Err(PriceError::Price));
        assert_eq!(units("-0.1", Usd::Token, Round::Up), Err(PriceError::Price));
        assert_eq!(units("free", Usd::Token, Round::Up), Err(PriceError::Price));
        assert_eq!(units("99999999999", Usd::Token, Round::Up), Err(PriceError::Price));
        assert_eq!(write_price(None, Usd::Token), Ok(None));
        assert_eq!(write_price(Some("0.000".into()), Usd::Token), Ok(None));
        assert_eq!(write_price(Some("0.072".into()), Usd::Million), Ok(Some(720)));
        assert_eq!(write_price(Some("free".into()), Usd::Token), Err(PriceError::Price));
    }

    #[test]
    fn the_entry_is_the_one_with_the_exact_id() {
        let body = br#"{"data":[{"id":"a"},{"name":"no id"},{"id":7},{"id":"b","x":1}]}"#;
        assert_eq!(listed(body, "b").map(RawValue::get), Ok(r#"{"id":"b","x":1}"#));
        assert_eq!(listed(body, "c").err(), Some(PriceError::Missing));
        assert_eq!(
            listed(br#"{"data":[{"id":"a"},{"id":"a"}]}"#, "a").err(),
            Some(PriceError::Twice)
        );
        assert_eq!(listed(br#"[{"id":"a"}]"#, "a").err(), Some(PriceError::Shape));
    }
}
