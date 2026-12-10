//! Any bytes as every catalogued provider's model list, read for every model it serves.
//! Properties: the read never panics, and a row it returns is a price: no zero.
#![no_main]
use libfuzzer_sys::fuzz_target;
use sn46_providers::price::cost_row;
use sn46_types::ids::Provider;

fuzz_target!(|body: &[u8]| {
    for entry in Provider::ALL.into_iter().filter_map(sn46_providers::entry) {
        for row in entry.models {
            if let Ok(cost) = cost_row(entry.provider, row.model, body) {
                let row = cost.row;
                assert!(row.prompt > 0 && row.cached > 0 && row.completion > 0);
                assert!(cost.cache_write != Some(0));
            }
        }
    }
});
