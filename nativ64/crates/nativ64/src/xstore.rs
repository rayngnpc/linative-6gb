//! The store area of the game runtime (`XStore*`), served from `QueryApiImpl`, answered as an
//! offline console would for a full game the user owns: the game's licence is active, not a
//! trial, not a disc licence, without expiry; the user owns no add-ons or durables; licences
//! never change, so change and loss callbacks are kept with a token and never run. What needs
//! the store service (the catalog of associated products, consumables, the user's store ids,
//! purchase, redeem and product pages, update checks and downloads) completes with the
//! documented "could not reach the store" error [`E_NETWORK`].
//!
//! Every call is over at once: async forms complete through [`crate::xasync`] as `XUserAddAsync`
//! does, and the result functions read the result or the failure from the block. Handles
//! (contexts, product queries, licences) hold nothing, so they are fixed addresses and closing
//! them is free.
//!
//! Slots whose arguments are not established are left unimplemented: each logs once and answers
//! `E_NOTIMPL` (see [`unknown`]); none traps. Interface ids and slot order come from another
//! loader's tables; the meaning of each method, the argument lists and the licence structure
//! from the public GDK documentation; no code is shared. Each slot logs its first use.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::com::Guid;
use crate::xasync::{self, AsyncBlock, E_ILLEGAL_METHOD_CALL, E_INVALIDARG};
use crate::xgame::{title_config, FirstUse};
use crate::xgameruntime::{new_object, table, Table, E_NOTIMPL, S_OK};

pub type HRESULT = i32;

/// The store API id.
pub const PROVIDER: Guid = Guid::new(
    0x0dd1_12ac,
    0x7c24,
    0x448c,
    [0xb9, 0x2b, 0x39, 0x60, 0xfb, 0x5b, 0xd3, 0x0c],
);
/// The interface this title asks for.
pub const IID: Guid = Guid::new(
    0xb09d_803c,
    0x2414,
    0x4a05,
    [0x82, 0xc6, 0x66, 0xdf, 0xdc, 0x9e, 0x9a, 0x44],
);

/// The extended interface used for durable licence acquisition (slots 71 and 72).
pub const DURABLES_IID: Guid = Guid::new(
    0x2d42_fea5,
    0xe71d,
    0x4b76,
    [0x97, 0xcd, 0xc5, 0x0a, 0xfb, 0xb3, 0xae, 0x5d],
);

/// The documented "failed to communicate with the store network".
pub const E_NETWORK: HRESULT = 0x8924_5301u32 as i32;

/// The methods by slot, for the first-use lines (`None`: not known).
const NAMES: [Option<&str>; SLOTS] = {
    let mut n = [None; SLOTS];
    n[3] = Some("XStoreCreateContext");
    n[4] = Some("XStoreCloseContextHandle");
    n[5] = Some("XStoreQueryAssociatedProductsAsync");
    n[6] = Some("XStoreQueryAssociatedProductsResult");
    n[7] = Some("XStoreQueryProductsAsync");
    n[8] = Some("XStoreQueryProductsResult");
    n[9] = Some("XStoreQueryEntitledProductsAsync");
    n[10] = Some("XStoreQueryEntitledProductsResult");
    n[11] = Some("XStoreQueryProductForCurrentGameAsync");
    n[12] = Some("XStoreQueryProductForCurrentGameResult");
    n[13] = Some("XStoreQueryProductForPackageAsync");
    n[14] = Some("XStoreQueryProductForPackageResult");
    n[15] = Some("XStoreEnumerateProductsQuery");
    n[16] = Some("XStoreProductsQueryHasMorePages");
    n[17] = Some("XStoreProductsQueryNextPageAsync");
    n[18] = Some("XStoreProductsQueryNextPageResult");
    n[19] = Some("XStoreCloseProductsQueryHandle");
    n[20] = Some("XStoreAcquireLicenseForPackageAsync");
    n[21] = Some("XStoreAcquireLicenseForPackageResult");
    n[22] = Some("XStoreIsLicenseValid");
    n[23] = Some("XStoreCloseLicenseHandle");
    n[24] = Some("XStoreCanAcquireLicenseForStoreIdAsync");
    n[25] = Some("XStoreCanAcquireLicenseForStoreIdResult");
    n[26] = Some("XStoreCanAcquireLicenseForPackageAsync");
    n[27] = Some("XStoreCanAcquireLicenseForPackageResult");
    n[28] = Some("XStoreQueryGameLicenseAsync");
    n[29] = Some("XStoreQueryGameLicenseResult");
    n[30] = Some("XStoreQueryAddOnLicensesAsync");
    n[31] = Some("XStoreQueryAddOnLicensesResultCount");
    n[32] = Some("XStoreQueryAddOnLicensesResult");
    n[33] = Some("XStoreQueryConsumableBalanceRemainingAsync");
    n[34] = Some("XStoreQueryConsumableBalanceRemainingResult");
    n[35] = Some("XStoreReportConsumableFulfillmentAsync");
    n[36] = Some("XStoreReportConsumableFulfillmentResult");
    n[37] = Some("XStoreGetUserCollectionsIdAsync");
    n[38] = Some("XStoreGetUserCollectionsIdResultSize");
    n[39] = Some("XStoreGetUserCollectionsIdResult");
    n[40] = Some("XStoreGetUserPurchaseIdAsync");
    n[41] = Some("XStoreGetUserPurchaseIdResultSize");
    n[42] = Some("XStoreGetUserPurchaseIdResult");
    n[49] = Some("XStoreShowPurchaseUIAsync");
    n[50] = Some("XStoreShowPurchaseUIResult");
    n[51] = Some("XStoreShowRateAndReviewUIAsync");
    n[52] = Some("XStoreShowRateAndReviewUIResult");
    n[53] = Some("XStoreShowRedeemTokenUIAsync");
    n[54] = Some("XStoreShowRedeemTokenUIResult");
    n[55] = Some("XStoreQueryGameAndDlcPackageUpdatesAsync");
    n[56] = Some("XStoreQueryGameAndDlcPackageUpdatesResultCount");
    n[57] = Some("XStoreQueryGameAndDlcPackageUpdatesResult");
    n[58] = Some("XStoreDownloadPackageUpdatesAsync");
    n[59] = Some("XStoreDownloadPackageUpdatesResult");
    n[60] = Some("XStoreDownloadAndInstallPackageUpdatesAsync");
    n[61] = Some("XStoreDownloadAndInstallPackageUpdatesResult");
    n[62] = Some("XStoreDownloadAndInstallPackagesAsync");
    n[63] = Some("XStoreDownloadAndInstallPackagesResultCount");
    n[64] = Some("XStoreDownloadAndInstallPackagesResult");
    n[65] = Some("XStoreQueryPackageIdentifier");
    n[66] = Some("XStoreRegisterGameLicenseChanged");
    n[67] = Some("XStoreUnregisterGameLicenseChanged");
    n[68] = Some("XStoreRegisterPackageLicenseLost");
    n[69] = Some("XStoreUnregisterPackageLicenseLost");
    n[71] = Some("XStoreAcquireLicenseForDurablesAsync");
    n[72] = Some("XStoreAcquireLicenseForDurablesResult");
    n[75] = Some("XStoreShowProductPageUIAsync");
    n[76] = Some("XStoreShowProductPageUIResult");
    n
};

static USED: FirstUse = FirstUse::new();

fn used(slot: usize) {
    match NAMES[slot] {
        Some(name) => USED.note(slot, name),
        None => USED.note(slot, &format!("XStore method {slot}")),
    }
}

/// A slot whose arguments are not established: logged once, `E_NOTIMPL`. It reads no argument.
extern "win64" fn unknown<const SLOT: usize>() -> HRESULT {
    static SAID: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    used(SLOT);
    let bit = 1u64 << (SLOT % 64);
    if SAID[SLOT / 64].fetch_or(bit, Ordering::Relaxed) & bit == 0 {
        eprintln!(
            "nativ64: {} (XStore slot {SLOT}, offset {:#x}) not implemented, E_NOTIMPL",
            NAMES[SLOT].unwrap_or("unknown method"),
            SLOT * 8
        );
    }
    E_NOTIMPL
}

type This = *mut c_void;
type Handle = *const c_void;

/// Fixed handles: they hold nothing. A licence says whether it is valid by which one it is.
static CONTEXT: u8 = 0;
static EMPTY_QUERY: u8 = 0;
static VALID: u8 = 0;
static NOT_VALID: u8 = 0;
fn handle(of: &'static u8) -> Handle {
    (of as *const u8).cast()
}

/// Identities of our calls on a block, one per result shape.
static OFFLINE: u8 = 0;
static QUERY: u8 = 0;
static LICENSE: u8 = 0;
static GAME_LICENSE: u8 = 0;
static ADD_ONS: u8 = 0;

fn put<T>(out: *mut T, value: T) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a `T`.
    unsafe { out.write(value) };
    S_OK
}

fn text(s: *const c_char) -> Option<String> {
    // SAFETY: the title passes NULL or a NUL-terminated string.
    (!s.is_null()).then(|| unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned())
}

fn bytes_of<T: Copy>(value: T) -> Vec<u8> {
    // SAFETY: a plain value read as its bytes.
    unsafe { std::slice::from_raw_parts((&raw const value).cast::<u8>(), size_of::<T>()) }.to_vec()
}

/// A call that needs the store service: over at once with [`E_NETWORK`].
/// Logs `line` (the first 64 such lines of the area).
fn note(line: std::fmt::Arguments<'_>) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 64 {
        eprintln!("nativ64: {line}");
    }
}

fn offline(block: *mut AsyncBlock, what: &str) -> HRESULT {
    note(format_args!(
        "{what}: offline, no store service ({E_NETWORK:#010x})"
    ));
    xasync::finished(block, (&raw const OFFLINE).cast(), E_NETWORK, Vec::new())
}

/// The result of a call with no result data: its status.
fn status_of(block: *mut AsyncBlock, identity: &'static u8) -> HRESULT {
    let none = std::ptr::null_mut();
    xasync::XAsyncGetResult(block, (identity as *const u8).cast(), 0, none, none.cast())
}

/// A handle result.
fn handle_result(block: *mut AsyncBlock, identity: &'static u8, out: *mut Handle) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let none = std::ptr::null_mut();
    xasync::XAsyncGetResult(
        block,
        (identity as *const u8).cast(),
        size_of::<Handle>(),
        out.cast(),
        none,
    )
}

/// A call that is over with `hr`, its result written nowhere (count, size and string results
/// of failed calls): its status.
fn failed_result(block: *mut AsyncBlock) -> HRESULT {
    let hr = xasync::XAsyncGetStatus(block, false);
    if hr >= 0 {
        // None of our calls with these results succeeds.
        E_ILLEGAL_METHOD_CALL
    } else {
        hr
    }
}

// Contexts.

/// `XStoreCreateContext(user, out)`.
extern "win64" fn create_context(_: This, _user: *const c_void, out: *mut Handle) -> HRESULT {
    used(3);
    put(out, handle(&CONTEXT))
}
extern "win64" fn close_context(_: This, _: Handle) {
    used(4);
}

// Product queries.

/// `XStoreQueryAssociatedProductsAsync(context, kinds, per page, block)`: the catalog.
extern "win64" fn associated_products_async(
    _: This,
    _: Handle,
    _kinds: u32,
    _per_page: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    used(5);
    offline(block, "XStoreQueryAssociatedProductsAsync")
}
extern "win64" fn associated_products_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut Handle,
) -> HRESULT {
    used(6);
    handle_result(block, &QUERY, out)
}

/// `XStoreQueryEntitledProductsAsync(context, kinds, per page, block)`: the user owns nothing
/// beyond the game, an empty query.
extern "win64" fn entitled_products_async(
    _: This,
    _: Handle,
    _kinds: u32,
    _per_page: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    used(9);
    let query = bytes_of(handle(&EMPTY_QUERY));
    xasync::finished(block, (&raw const QUERY).cast(), S_OK, query)
}
extern "win64" fn entitled_products_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut Handle,
) -> HRESULT {
    used(10);
    handle_result(block, &QUERY, out)
}

/// `XStoreEnumerateProductsQuery(query, context, callback)`: empty, the callback never runs.
extern "win64" fn enumerate_products(
    _: This,
    query: Handle,
    _context: *mut c_void,
    _callback: *const c_void,
) -> HRESULT {
    used(15);
    if query.is_null() {
        return E_INVALIDARG;
    }
    S_OK
}
/// `XStoreProductsQueryHasMorePages(query)`.
extern "win64" fn has_more_pages(_: This, _: Handle) -> bool {
    used(16);
    false
}
/// `XStoreProductsQueryNextPageAsync(query, block)`: there is no next page.
extern "win64" fn next_page_async(_: This, _: Handle, block: *mut AsyncBlock) -> HRESULT {
    used(17);
    xasync::finished(
        block,
        (&raw const QUERY).cast(),
        E_ILLEGAL_METHOD_CALL,
        Vec::new(),
    )
}
extern "win64" fn next_page_result(_: This, block: *mut AsyncBlock, out: *mut Handle) -> HRESULT {
    used(18);
    handle_result(block, &QUERY, out)
}
extern "win64" fn close_query(_: This, _: Handle) {
    used(19);
}

// Licences.

fn licence(valid: bool, block: *mut AsyncBlock) -> HRESULT {
    let l = handle(if valid { &VALID } else { &NOT_VALID });
    xasync::finished(block, (&raw const LICENSE).cast(), S_OK, bytes_of(l))
}

/// Whether `package` is the game's own package: a package full name starts with the config's
/// identity name and `_`.
fn is_own_package(package: &str) -> bool {
    title_config().identity_name.is_some_and(|name| {
        let (p, n) = (package.as_bytes(), name.as_bytes());
        p.eq_ignore_ascii_case(n)
            || (p.len() > n.len() && p[..n.len()].eq_ignore_ascii_case(n) && p[n.len()] == b'_')
    })
}

/// `XStoreAcquireLicenseForPackageAsync(context, package, block)`: only the game's own package
/// is licensed.
extern "win64" fn license_for_package_async(
    _: This,
    _: Handle,
    package: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    used(20);
    let package = text(package).unwrap_or_default();
    let own = is_own_package(&package);
    if !own {
        note(format_args!(
            "XStoreAcquireLicenseForPackageAsync {package:?}: not owned"
        ));
    }
    licence(own, block)
}
extern "win64" fn license_for_package_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut Handle,
) -> HRESULT {
    used(21);
    handle_result(block, &LICENSE, out)
}
/// `XStoreIsLicenseValid(licence)`.
extern "win64" fn is_license_valid(_: This, license: Handle) -> bool {
    used(22);
    license == handle(&VALID)
}
extern "win64" fn close_license(_: This, _: Handle) {
    used(23);
}

/// `XStoreGameLicense` as the public header lays it out.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GameLicense {
    pub sku_store_id: [u8; 18],
    pub is_active: bool,
    pub is_trial_owned_by_this_user: bool,
    pub is_disc_license: bool,
    pub is_trial: bool,
    pub trial_time_remaining_in_seconds: u32,
    pub trial_unique_id: [u8; 64],
    pub expiration_date: i64,
}

const _: () = assert!(size_of::<GameLicense>() == 104);

/// A full, active licence for the game's SKU (`<store id>/0010`), not a trial, no expiry.
pub fn game_license() -> GameLicense {
    let mut sku = [0u8; 18];
    if let Some(store) = title_config().store_id {
        let id = format!("{store}/0010");
        let n = id.len().min(sku.len() - 1);
        sku[..n].copy_from_slice(&id.as_bytes()[..n]);
    }
    GameLicense {
        sku_store_id: sku,
        is_active: true,
        is_trial_owned_by_this_user: false,
        is_disc_license: false,
        is_trial: false,
        trial_time_remaining_in_seconds: 0,
        trial_unique_id: [0; 64],
        expiration_date: 0,
    }
}

/// `XStoreQueryGameLicenseAsync(context, block)`.
extern "win64" fn game_license_async(_: This, _: Handle, block: *mut AsyncBlock) -> HRESULT {
    used(28);
    let l = bytes_of(game_license());
    xasync::finished(block, (&raw const GAME_LICENSE).cast(), S_OK, l)
}
/// `XStoreQueryGameLicenseResult(block, out)`.
extern "win64" fn game_license_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut GameLicense,
) -> HRESULT {
    used(29);
    if out.is_null() {
        return E_INVALIDARG;
    }
    let none = std::ptr::null_mut();
    xasync::XAsyncGetResult(
        block,
        (&raw const GAME_LICENSE).cast(),
        size_of::<GameLicense>(),
        out.cast(),
        none,
    )
}

/// `XStoreQueryAddOnLicensesAsync(context, block)`: no add-ons, an empty list.
extern "win64" fn add_on_licenses_async(_: This, _: Handle, block: *mut AsyncBlock) -> HRESULT {
    used(30);
    xasync::finished(block, (&raw const ADD_ONS).cast(), S_OK, Vec::new())
}
/// `XStoreQueryAddOnLicensesResultCount(block, out)`: 0.
extern "win64" fn add_on_licenses_count(_: This, block: *mut AsyncBlock, out: *mut u32) -> HRESULT {
    used(31);
    let hr = xasync::XAsyncGetStatus(block, false);
    if hr < 0 {
        return hr;
    }
    put(out, 0)
}
/// `XStoreQueryAddOnLicensesResult(block, count, out)`: the count must be 0.
extern "win64" fn add_on_licenses_result(
    _: This,
    block: *mut AsyncBlock,
    count: u32,
    _out: *mut c_void,
) -> HRESULT {
    used(32);
    let hr = status_of(block, &ADD_ONS);
    if hr < 0 {
        return hr;
    }
    if count != 0 {
        return E_INVALIDARG;
    }
    S_OK
}

// What needs the store service.

/// `XStoreQueryConsumableBalanceRemainingAsync(context, store id, block)`.
extern "win64" fn consumable_balance_async(
    _: This,
    _: Handle,
    _store_id: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    used(33);
    offline(block, "XStoreQueryConsumableBalanceRemainingAsync")
}
extern "win64" fn consumable_balance_result(
    _: This,
    block: *mut AsyncBlock,
    _out: *mut c_void,
) -> HRESULT {
    used(34);
    failed_result(block)
}
/// `XStoreReportConsumableFulfillmentAsync(context, store id, quantity, tracking id, block)`;
/// the tracking id (a GUID, by value) is passed by address.
extern "win64" fn report_fulfillment_async(
    _: This,
    _: Handle,
    _store_id: *const c_char,
    _quantity: u32,
    _tracking_id: *const Guid,
    block: *mut AsyncBlock,
) -> HRESULT {
    used(35);
    offline(block, "XStoreReportConsumableFulfillmentAsync")
}
extern "win64" fn report_fulfillment_result(
    _: This,
    block: *mut AsyncBlock,
    _out: *mut c_void,
) -> HRESULT {
    used(36);
    failed_result(block)
}

/// `XStoreGetUserCollectionsIdAsync(context, service ticket, publisher user id, block)`.
extern "win64" fn collections_id_async(
    _: This,
    _: Handle,
    _ticket: *const c_char,
    _publisher_user_id: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    used(37);
    offline(block, "XStoreGetUserCollectionsIdAsync")
}
extern "win64" fn collections_id_size(
    _: This,
    block: *mut AsyncBlock,
    _out: *mut usize,
) -> HRESULT {
    used(38);
    failed_result(block)
}
extern "win64" fn collections_id_result(
    _: This,
    block: *mut AsyncBlock,
    _size: usize,
    _out: *mut c_char,
) -> HRESULT {
    used(39);
    failed_result(block)
}
/// `XStoreGetUserPurchaseIdAsync(context, service ticket, publisher user id, block)`.
extern "win64" fn purchase_id_async(
    _: This,
    _: Handle,
    _ticket: *const c_char,
    _publisher_user_id: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    used(40);
    offline(block, "XStoreGetUserPurchaseIdAsync")
}
extern "win64" fn purchase_id_size(_: This, block: *mut AsyncBlock, _out: *mut usize) -> HRESULT {
    used(41);
    failed_result(block)
}
extern "win64" fn purchase_id_result(
    _: This,
    block: *mut AsyncBlock,
    _size: usize,
    _out: *mut c_char,
) -> HRESULT {
    used(42);
    failed_result(block)
}

/// `XStoreShowPurchaseUIAsync(context, store id, name, extended JSON, block)`.
extern "win64" fn purchase_ui_async(
    _: This,
    _: Handle,
    _store_id: *const c_char,
    _name: *const c_char,
    _json: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    used(49);
    offline(block, "XStoreShowPurchaseUIAsync")
}
extern "win64" fn purchase_ui_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    used(50);
    status_of(block, &OFFLINE)
}
/// `XStoreShowRedeemTokenUIAsync(context, token, allowed ids, count, disallow CSV, block)`.
#[allow(clippy::too_many_arguments)]
extern "win64" fn redeem_ui_async(
    _: This,
    _: Handle,
    _token: *const c_char,
    _allowed: *const *const c_char,
    _allowed_count: usize,
    _disallow_csv: bool,
    block: *mut AsyncBlock,
) -> HRESULT {
    used(53);
    offline(block, "XStoreShowRedeemTokenUIAsync")
}
extern "win64" fn redeem_ui_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    used(54);
    status_of(block, &OFFLINE)
}
/// `XStoreQueryGameAndDlcPackageUpdatesAsync(context, block)`.
extern "win64" fn updates_async(_: This, _: Handle, block: *mut AsyncBlock) -> HRESULT {
    used(55);
    offline(block, "XStoreQueryGameAndDlcPackageUpdatesAsync")
}
extern "win64" fn updates_count(_: This, block: *mut AsyncBlock, _out: *mut u32) -> HRESULT {
    used(56);
    failed_result(block)
}
extern "win64" fn updates_result(
    _: This,
    block: *mut AsyncBlock,
    _count: u32,
    _out: *mut c_void,
) -> HRESULT {
    used(57);
    failed_result(block)
}
/// `XStoreDownloadAndInstallPackageUpdatesAsync(context, package ids, count, block)`.
extern "win64" fn install_updates_async(
    _: This,
    _: Handle,
    _ids: *const *const c_char,
    _count: usize,
    block: *mut AsyncBlock,
) -> HRESULT {
    used(60);
    offline(block, "XStoreDownloadAndInstallPackageUpdatesAsync")
}
extern "win64" fn install_updates_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    used(61);
    status_of(block, &OFFLINE)
}
/// `XStoreDownloadAndInstallPackagesAsync(context, store ids, count, block)`.
extern "win64" fn install_packages_async(
    _: This,
    _: Handle,
    _ids: *const *const c_char,
    _count: usize,
    block: *mut AsyncBlock,
) -> HRESULT {
    used(62);
    offline(block, "XStoreDownloadAndInstallPackagesAsync")
}
extern "win64" fn install_packages_count(
    _: This,
    block: *mut AsyncBlock,
    _out: *mut u32,
) -> HRESULT {
    used(63);
    failed_result(block)
}
extern "win64" fn install_packages_result(
    _: This,
    block: *mut AsyncBlock,
    _count: u32,
    _out: *mut c_void,
) -> HRESULT {
    used(64);
    failed_result(block)
}

/// `XStoreQueryPackageIdentifier(store id, size, out)`: no other product is installed
/// (`E_INVALIDARG`); the game's own package identifier is not known here, so asking for it is
/// not implemented.
extern "win64" fn package_identifier(
    _: This,
    store_id: *const c_char,
    _size: usize,
    _out: *mut c_char,
) -> HRESULT {
    used(65);
    let id = text(store_id).unwrap_or_default();
    if title_config()
        .store_id
        .is_some_and(|own| own.eq_ignore_ascii_case(&id))
    {
        note(format_args!(
            "XStoreQueryPackageIdentifier {id}: the game's own, E_NOTIMPL"
        ));
        return E_NOTIMPL;
    }
    E_INVALIDARG
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

/// `XStoreRegisterGameLicenseChanged(context, queue, context, callback, out token)`: never
/// fires.
extern "win64" fn register_game_license_changed(
    _: This,
    _: Handle,
    _queue: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    used(66);
    put(out, NEXT_TOKEN.fetch_add(1, Ordering::Relaxed))
}
/// `XStoreUnregisterGameLicenseChanged(context, token, wait)`.
extern "win64" fn unregister_game_license_changed(_: This, _: Handle, _: u64, _: bool) -> bool {
    used(67);
    true
}
/// `XStoreRegisterPackageLicenseLost(licence, queue, context, callback, out token)`: never
/// fires.
extern "win64" fn register_license_lost(
    _: This,
    _: Handle,
    _queue: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    used(68);
    put(out, NEXT_TOKEN.fetch_add(1, Ordering::Relaxed))
}
/// `XStoreUnregisterPackageLicenseLost(licence, token, wait)`.
extern "win64" fn unregister_license_lost(_: This, _: Handle, _: u64, _: bool) -> bool {
    used(69);
    true
}

#[cfg(feature = "owner-durables")]
mod owner;
#[cfg(feature = "owner-durables")]
pub fn init_durables() {
    std::sync::LazyLock::force(&owner::IDS);
}

/// Acquire a durable licence by store id, without contacting the store.
extern "win64" fn license_for_durables_async(
    _: This,
    _: Handle,
    store_id: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    used(71);
    let id = text(store_id).unwrap_or_default();
    #[cfg(not(feature = "owner-durables"))]
    let owned = false;
    #[cfg(feature = "owner-durables")]
    let owned = owner::IDS.contains(&id);
    tracing::debug!(owned, "store: durable query");
    licence(owned, block)
}
extern "win64" fn license_for_durables_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut Handle,
) -> HRESULT {
    used(72);
    handle_result(block, &LICENSE, out)
}

/// `XStoreShowProductPageUIAsync(context, store id, block)`.
extern "win64" fn product_page_ui_async(
    _: This,
    _: Handle,
    _store_id: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    used(75);
    offline(block, "XStoreShowProductPageUIAsync")
}
extern "win64" fn product_page_ui_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    used(76);
    status_of(block, &OFFLINE)
}

const SLOTS: usize = 77;
static VTBL: Table<SLOTS> = table!(SLOTS;
    create_context,                  // 3
    close_context,                   // 4
    associated_products_async,       // 5
    associated_products_result,      // 6
    unknown::<7>,                    // 7 products by id
    unknown::<8>,                    // 8
    entitled_products_async,         // 9
    entitled_products_result,        // 10
    unknown::<11>,                   // 11 product for the game
    unknown::<12>,                   // 12
    unknown::<13>,                   // 13 product for a package
    unknown::<14>,                   // 14
    enumerate_products,              // 15
    has_more_pages,                  // 16
    next_page_async,                 // 17
    next_page_result,                // 18
    close_query,                     // 19
    license_for_package_async,       // 20
    license_for_package_result,      // 21
    is_license_valid,                // 22
    close_license,                   // 23
    unknown::<24>,                   // 24 can acquire for a store id
    unknown::<25>,                   // 25
    unknown::<26>,                   // 26 can acquire for a package
    unknown::<27>,                   // 27
    game_license_async,              // 28
    game_license_result,             // 29
    add_on_licenses_async,           // 30
    add_on_licenses_count,           // 31
    add_on_licenses_result,          // 32
    consumable_balance_async,        // 33
    consumable_balance_result,       // 34
    report_fulfillment_async,        // 35
    report_fulfillment_result,       // 36
    collections_id_async,            // 37
    collections_id_size,             // 38
    collections_id_result,           // 39
    purchase_id_async,               // 40
    purchase_id_size,                // 41
    purchase_id_result,              // 42
    unknown::<43>,                   // 43 licence token
    unknown::<44>,                   // 44
    unknown::<45>,                   // 45
    unknown::<46>,                   // 46
    unknown::<47>,                   // 47
    unknown::<48>,                   // 48
    purchase_ui_async,               // 49
    purchase_ui_result,              // 50
    unknown::<51>,                   // 51 rate and review
    unknown::<52>,                   // 52
    redeem_ui_async,                 // 53
    redeem_ui_result,                // 54
    updates_async,                   // 55
    updates_count,                   // 56
    updates_result,                  // 57
    unknown::<58>,                   // 58 download updates
    unknown::<59>,                   // 59
    install_updates_async,           // 60
    install_updates_result,          // 61
    install_packages_async,          // 62
    install_packages_count,          // 63
    install_packages_result,         // 64
    package_identifier,              // 65
    register_game_license_changed,   // 66
    unregister_game_license_changed, // 67
    register_license_lost,           // 68
    unregister_license_lost,         // 69
    unknown::<70>,                   // 70
    license_for_durables_async,      // 71
    license_for_durables_result,     // 72
    unknown::<73>,                   // 73
    unknown::<74>,                   // 74
    product_page_ui_async,           // 75
    product_page_ui_result,          // 76
);
static IIDS: [Guid; 2] = [IID, DURABLES_IID];

/// The store object for `QueryApiImpl`.
pub fn query(api: &Guid, iid: &Guid) -> Option<*mut c_void> {
    (*api == PROVIDER && IIDS.contains(iid)).then(|| new_object(&VTBL, &IIDS))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::com::{release, ComObject};
    use crate::xgame::tests::use_config;
    use crate::xgame::TitleConfig;
    use crate::xgameruntime::{method, QueryApiImpl};

    fn block() -> AsyncBlock {
        AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        }
    }

    pub(super) struct Store(*mut c_void);
    impl Store {
        fn new() -> Store {
            Self::with_iid(&IID)
        }
        pub(super) fn with_iid(iid: &Guid) -> Store {
            let mut obj = std::ptr::null_mut();
            // SAFETY: valid GUIDs and out pointer.
            assert_eq!(unsafe { QueryApiImpl(&PROVIDER, iid, &mut obj) }, S_OK);
            assert!(!obj.is_null());
            Store(obj)
        }
        fn m<F: Copy>(&self, slot: usize) -> F {
            // SAFETY: each caller names the slot's real signature.
            unsafe { method(self.0, slot) }
        }
        pub(super) fn durable_valid(&self, id: &CStr) -> bool {
            let acquire: extern "win64" fn(
                This,
                Handle,
                *const c_char,
                *mut AsyncBlock,
            ) -> HRESULT = self.m(0x238 / 8);
            let result: extern "win64" fn(This, *mut AsyncBlock, *mut Handle) -> HRESULT =
                self.m(0x240 / 8);
            let mut b = block();
            assert_eq!(acquire(self.0, self.context(), id.as_ptr(), &mut b), S_OK);
            assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
            let mut licence = std::ptr::null();
            assert_eq!(result(self.0, &mut b, &mut licence), S_OK);
            assert!(!licence.is_null());
            let valid = self.m::<extern "win64" fn(This, Handle) -> bool>(22)(self.0, licence);
            self.m::<extern "win64" fn(This, Handle)>(23)(self.0, licence);
            valid
        }
        fn context(&self) -> Handle {
            let f: extern "win64" fn(This, *const c_void, *mut Handle) -> HRESULT = self.m(3);
            let mut c = std::ptr::null();
            assert_eq!(f(self.0, std::ptr::null(), &mut c), S_OK);
            assert!(!c.is_null());
            c
        }
    }
    impl Drop for Store {
        fn drop(&mut self) {
            let close: extern "win64" fn(This, Handle) = self.m(4);
            close(self.0, handle(&CONTEXT));
            // SAFETY: one reference from `new`.
            assert_eq!(
                unsafe { release(self.0 as *mut ComObject<Table<SLOTS>, ()>) },
                0
            );
        }
    }

    fn shipped() -> TitleConfig {
        TitleConfig {
            title_id: Some(0x7952_987A),
            store_id: Some("9NL3WWNZLZZN".into()),
            identity_name: Some("ContosoGames.ExampleTitle".into()),
            persistent_local_storage_mb: Some(2048),
            ..TitleConfig::default()
        }
    }

    #[test]
    fn extended_interface_returns_invalid_licence_for_empty_id() {
        assert!(!Store::with_iid(&DURABLES_IID).durable_valid(c""));
    }

    #[test]
    fn the_game_licence_is_full_and_active() {
        let _c = use_config(shipped());
        let s = Store::new();
        let ctx = s.context();
        let begin: extern "win64" fn(This, Handle, *mut AsyncBlock) -> HRESULT = s.m(28);
        let result: extern "win64" fn(This, *mut AsyncBlock, *mut GameLicense) -> HRESULT = s.m(29);
        let mut b = block();
        assert_eq!(begin(s.0, ctx, &mut b), S_OK);
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
        let mut size = 0;
        assert_eq!(xasync::XAsyncGetResultSize(&mut b, &mut size), S_OK);
        assert_eq!(size, 104);
        let mut l = std::mem::MaybeUninit::<GameLicense>::zeroed();
        assert_eq!(result(s.0, &mut b, l.as_mut_ptr()), S_OK);
        // SAFETY: written by the call.
        let l = unsafe { l.assume_init() };
        assert!(l.is_active && !l.is_trial && !l.is_disc_license && !l.is_trial_owned_by_this_user);
        assert_eq!(l.expiration_date, 0);
        assert_eq!(&l.sku_store_id[..17], b"9NL3WWNZLZZN/0010");
        assert_eq!(l.sku_store_id[17], 0);
        // The result is taken once.
        let mut again = l;
        assert_ne!(result(s.0, &mut b, &mut again), S_OK);
    }

    #[test]
    fn the_licence_callback_is_kept_and_never_runs() {
        let s = Store::new();
        let ctx = s.context();
        type Register = extern "win64" fn(
            This,
            Handle,
            *const c_void,
            *mut c_void,
            *const c_void,
            *mut u64,
        ) -> HRESULT;
        type Unregister = extern "win64" fn(This, Handle, u64, bool) -> bool;
        let null = std::ptr::null();
        let (mut a, mut b) = (0, 0);
        assert_eq!(
            s.m::<Register>(66)(s.0, ctx, null, null as _, null, &mut a),
            S_OK
        );
        assert_eq!(
            s.m::<Register>(66)(s.0, ctx, null, null as _, null, &mut b),
            S_OK
        );
        assert!(a != 0 && b != 0 && a != b);
        assert!(s.m::<Unregister>(67)(s.0, ctx, a, true));
        assert_eq!(
            s.m::<Register>(66)(s.0, ctx, null, null as _, null, std::ptr::null_mut()),
            E_INVALIDARG
        );
    }

    #[test]
    fn the_user_owns_no_add_ons() {
        let _c = use_config(shipped());
        let s = Store::new();
        let ctx = s.context();
        // Entitled products: an empty query.
        let begin: extern "win64" fn(This, Handle, u32, u32, *mut AsyncBlock) -> HRESULT = s.m(9);
        let result: extern "win64" fn(This, *mut AsyncBlock, *mut Handle) -> HRESULT = s.m(10);
        let mut b = block();
        assert_eq!(begin(s.0, ctx, 0xff, 25, &mut b), S_OK);
        let mut q = std::ptr::null();
        assert_eq!(result(s.0, &mut b, &mut q), S_OK);
        assert!(!q.is_null());
        extern "win64" fn never(_: *const c_void, _: *mut c_void) -> bool {
            panic!("an empty query has no products");
        }
        let each: extern "win64" fn(This, Handle, *mut c_void, *const c_void) -> HRESULT = s.m(15);
        assert_eq!(
            each(s.0, q, std::ptr::null_mut(), never as *const c_void),
            S_OK
        );
        assert!(!s.m::<extern "win64" fn(This, Handle) -> bool>(16)(s.0, q));
        let next: extern "win64" fn(This, Handle, *mut AsyncBlock) -> HRESULT = s.m(17);
        let mut b = block();
        assert_eq!(next(s.0, q, &mut b), S_OK);
        assert_eq!(
            s.m::<extern "win64" fn(This, *mut AsyncBlock, *mut Handle) -> HRESULT>(18)(
                s.0, &mut b, &mut q
            ),
            E_ILLEGAL_METHOD_CALL
        );
        s.m::<extern "win64" fn(This, Handle)>(19)(s.0, q);

        // Add-on licences: none.
        let mut b = block();
        assert_eq!(
            s.m::<extern "win64" fn(This, Handle, *mut AsyncBlock) -> HRESULT>(30)(
                s.0, ctx, &mut b
            ),
            S_OK
        );
        let mut n = 9;
        assert_eq!(
            s.m::<extern "win64" fn(This, *mut AsyncBlock, *mut u32) -> HRESULT>(31)(
                s.0, &mut b, &mut n
            ),
            S_OK
        );
        assert_eq!(n, 0);
        let take: extern "win64" fn(This, *mut AsyncBlock, u32, *mut c_void) -> HRESULT = s.m(32);
        assert_eq!(take(s.0, &mut b, 1, std::ptr::null_mut()), E_INVALIDARG);
        assert_eq!(take(s.0, &mut b, 0, std::ptr::null_mut()), S_OK);

        // Durables: a licence that is not valid; the game's own package: a valid one.
        type ForId = extern "win64" fn(This, Handle, *const c_char, *mut AsyncBlock) -> HRESULT;
        type Licence = extern "win64" fn(This, *mut AsyncBlock, *mut Handle) -> HRESULT;
        let valid: extern "win64" fn(This, Handle) -> bool = s.m(22);
        for (begin, result, id, expect) in [
            (71, 72, c"9XYZ", false),
            (
                20,
                21,
                c"ContosoGames.ExampleTitle_1.0.2.1_x64__abc",
                true,
            ),
            (
                20,
                21,
                c"ContosoGames.ExampleTitleExtra_1_x64__abc",
                false,
            ),
            (20, 21, c"SomeoneElse_1_x64__abc", false),
        ] {
            let mut b = block();
            assert_eq!(s.m::<ForId>(begin)(s.0, ctx, id.as_ptr(), &mut b), S_OK);
            let mut l = std::ptr::null();
            assert_eq!(s.m::<Licence>(result)(s.0, &mut b, &mut l), S_OK);
            assert_eq!(valid(s.0, l), expect, "{id:?}");
            s.m::<extern "win64" fn(This, Handle)>(23)(s.0, l);
        }
    }

    #[test]
    fn store_service_calls_fail_offline() {
        let s = Store::new();
        let ctx = s.context();
        let null = std::ptr::null();
        let id = c"9DUMMY".as_ptr();
        type Status = extern "win64" fn(This, *mut AsyncBlock) -> HRESULT;
        type Count = extern "win64" fn(This, *mut AsyncBlock, *mut u32) -> HRESULT;
        type Size = extern "win64" fn(This, *mut AsyncBlock, *mut usize) -> HRESULT;

        // Associated products.
        let mut b = block();
        let f: extern "win64" fn(This, Handle, u32, u32, *mut AsyncBlock) -> HRESULT = s.m(5);
        assert_eq!(f(s.0, ctx, 0xff, 25, &mut b), S_OK);
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), E_NETWORK);
        let mut q = null;
        let r: extern "win64" fn(This, *mut AsyncBlock, *mut Handle) -> HRESULT = s.m(6);
        assert_eq!(r(s.0, &mut b, &mut q), E_NETWORK);
        assert!(q.is_null());

        // Consumables.
        let mut b = block();
        let f: extern "win64" fn(This, Handle, *const c_char, *mut AsyncBlock) -> HRESULT = s.m(33);
        assert_eq!(f(s.0, ctx, id, &mut b), S_OK);
        let mut n = 3u32;
        assert_eq!(s.m::<Count>(34)(s.0, &mut b, &mut n), E_NETWORK);
        assert_eq!(n, 3);
        let mut b = block();
        let f: extern "win64" fn(
            This,
            Handle,
            *const c_char,
            u32,
            *const Guid,
            *mut AsyncBlock,
        ) -> HRESULT = s.m(35);
        let tracking = Guid::new(1, 2, 3, [4; 8]);
        assert_eq!(f(s.0, ctx, id, 1, &tracking, &mut b), S_OK);
        assert_eq!(s.m::<Count>(36)(s.0, &mut b, &mut n), E_NETWORK);

        // Collections and purchase ids.
        for (begin, size, result) in [(37, 38, 39), (40, 41, 42)] {
            let mut b = block();
            let f: extern "win64" fn(
                This,
                Handle,
                *const c_char,
                *const c_char,
                *mut AsyncBlock,
            ) -> HRESULT = s.m(begin);
            assert_eq!(f(s.0, ctx, c"t".as_ptr(), c"u".as_ptr(), &mut b), S_OK);
            let mut z = 0usize;
            assert_eq!(s.m::<Size>(size)(s.0, &mut b, &mut z), E_NETWORK);
            let mut buf = [0 as c_char; 8];
            let r: extern "win64" fn(This, *mut AsyncBlock, usize, *mut c_char) -> HRESULT =
                s.m(result);
            assert_eq!(r(s.0, &mut b, 8, buf.as_mut_ptr()), E_NETWORK);
        }

        // Purchase, redeem and product pages.
        let mut b = block();
        let f: extern "win64" fn(
            This,
            Handle,
            *const c_char,
            *const c_char,
            *const c_char,
            *mut AsyncBlock,
        ) -> HRESULT = s.m(49);
        assert_eq!(f(s.0, ctx, id, null.cast(), null.cast(), &mut b), S_OK);
        assert_eq!(s.m::<Status>(50)(s.0, &mut b), E_NETWORK);
        let mut b = block();
        let f: extern "win64" fn(
            This,
            Handle,
            *const c_char,
            *const *const c_char,
            usize,
            bool,
            *mut AsyncBlock,
        ) -> HRESULT = s.m(53);
        assert_eq!(
            f(s.0, ctx, c"TOKEN".as_ptr(), null.cast(), 0, false, &mut b),
            S_OK
        );
        assert_eq!(s.m::<Status>(54)(s.0, &mut b), E_NETWORK);
        let mut b = block();
        let f: extern "win64" fn(This, Handle, *const c_char, *mut AsyncBlock) -> HRESULT = s.m(75);
        assert_eq!(f(s.0, ctx, id, &mut b), S_OK);
        assert_eq!(s.m::<Status>(76)(s.0, &mut b), E_NETWORK);

        // Updates and installs.
        let mut b = block();
        let f: extern "win64" fn(This, Handle, *mut AsyncBlock) -> HRESULT = s.m(55);
        assert_eq!(f(s.0, ctx, &mut b), S_OK);
        assert_eq!(s.m::<Count>(56)(s.0, &mut b, &mut n), E_NETWORK);
        let ids = [id];
        let mut b = block();
        let f: extern "win64" fn(
            This,
            Handle,
            *const *const c_char,
            usize,
            *mut AsyncBlock,
        ) -> HRESULT = s.m(60);
        assert_eq!(f(s.0, ctx, ids.as_ptr(), 1, &mut b), S_OK);
        assert_eq!(s.m::<Status>(61)(s.0, &mut b), E_NETWORK);
        let mut b = block();
        let f: extern "win64" fn(
            This,
            Handle,
            *const *const c_char,
            usize,
            *mut AsyncBlock,
        ) -> HRESULT = s.m(62);
        assert_eq!(f(s.0, ctx, ids.as_ptr(), 1, &mut b), S_OK);
        assert_eq!(s.m::<Count>(63)(s.0, &mut b, &mut n), E_NETWORK);
    }

    #[test]
    fn unknown_slots_answer_not_implemented_and_others_are_refused() {
        let _c = use_config(shipped());
        let s = Store::new();
        for slot in [
            7, 8, 11, 12, 13, 14, 24, 25, 26, 27, 43, 48, 51, 52, 58, 59, 70, 73, 74,
        ] {
            assert_eq!(
                s.m::<extern "win64" fn() -> HRESULT>(slot)(),
                E_NOTIMPL,
                "{slot}"
            );
        }
        let f: extern "win64" fn(This, *const c_char, usize, *mut c_char) -> HRESULT = s.m(65);
        let mut buf = [0 as c_char; 64];
        assert_eq!(
            f(s.0, c"9OTHER".as_ptr(), 64, buf.as_mut_ptr()),
            E_INVALIDARG
        );
        assert_eq!(
            f(s.0, c"9NL3WWNZLZZN".as_ptr(), 64, buf.as_mut_ptr()),
            E_NOTIMPL
        );
        assert!(query(&PROVIDER, &PROVIDER).is_none());
    }
}

#[cfg(test)]
mod owner_tests;
