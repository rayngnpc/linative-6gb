use std::sync::LazyLock;

pub(super) static IDS: LazyLock<Vec<String>> = LazyLock::new(|| {
    let ids: Vec<_> = std::env::var("NATIV64_VKX_OWNED_DURABLES")
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
        .collect();
    tracing::info!(count = ids.len(), "store: offline durable licences");
    ids
});
