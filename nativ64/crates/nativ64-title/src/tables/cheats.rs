//! The title's own cheats, as the settings menu's Cheats page offers them:
//! what each item does, where the title code it runs is in a build, and the
//! queue between the menu and the title thread that runs them.
//!
//! What the title has (build 1.0.2.1, read from the executable alone):
//!
//! - A cheat input left in the build. Each frame an update the title
//!   registers under the hash 0x6359B29E (title+0x1BAE8A0) calls the pad's
//!   reader (title+0x1BAE8B0), which appends one letter per button pressed
//!   (Y X A B, U D L R for the d-pad, 1 to 4 for the shoulders and
//!   triggers) to a 16-letter ring (title+0x7F028C0) and hashes every tail
//!   of six letters or more (title+0x3013500). The list of codes is
//!   compiled out: a tail matches only if its hash is 0, and a match runs
//!   entry 0, which only shows a message. No button sequence reaches a
//!   cheat, so the menu does not inject input.
//! - The cheats themselves, kept: a table of 16 functions
//!   (title+0x63B6D10) that the matcher's callback calls by index
//!   (title+0x30135F0; indices 16 to 18 flip flag bytes at title+0x7F028B0
//!   that nothing reads by address). Each function does its work, marks the
//!   frame as one a cheat was used in (title+0x30119A0) and shows the text
//!   `CHEAT<n>` (title+0x3011B60). Which is which, from their code:
//!   - 2: health back to the maximum the player's data gives
//!     (title+0x2DB1080 sets it from a float at +0x38), wounds and damage
//!     state of the player cleared;
//!   - 3 and 4: the player's wanted level one higher (capped by
//!     title+0xE6B1B0) or one lower (not below 0), through the same setter
//!     (title+0x2367480), which tells the other peds;
//!   - 6: the next weather type of the weather cycle (title+0x23720A0);
//!   - 7 to 15: a vehicle spawned in front of the player
//!     (title+0x3011D30: the model found by a 64-bit name hash, streamed,
//!     then made, when the vehicle pool has 5 free places). The hashes are
//!     MurmurHash3 x64 (low half, seed 0) of the lower-case model name;
//!     five were matched to names: 7 and 12 "annihilator", 9 "fbi", 10
//!     "jetmax", 11 "comet", 15 "sanchez". 8, 13 and 14 matched no name
//!     tried and are left out. 7 and 10 also refuse in a state the title
//!     tests (a byte at title+0x98F78A9, or byte +0xFA of the object at
//!     title+0xAB760C8 between 12 and 14); 12 has no such test, so it is
//!     the one used for the Annihilator.
//!   - 0, 1 and 5 do nothing but the message (5 nothing at all).
//! - The clock: hour, minute and second as three `i32` at title+0xAB5CDD0
//!   (beside the date at title+0xAB5CDC0: weekday, day, month 0 to 11,
//!   year), and the title's setter that moves it forward
//!   (title+0x30139E0, `(hour, minute, second)`: a time earlier in the day
//!   than the clock's is the next day's, then title+0x3013920 sets it).
//!
//! - Money, outside the cheat table: the player's cash is an item of the
//!   player's inventory, and a money pickup adds it with an inventory
//!   transaction ([`Money`]). The pickup reward classes are the 15 subclasses
//!   of the reward vtable at title+0x63F9820; each one's slot 13 answers its
//!   type as one bit, and the names of those bits are joaat hashes in order at
//!   title+0x63F8CE0 (read by title+0x331CDB0 by the bit's index): AMMO, ..,
//!   ARMOUR (bit 4), HEALTH (5), MONEY (6), WEAPON (7), STAT (8), VEHICLE_FIX
//!   (9). The two classes of bit 6 (vtables title+0x63F94A0, a fixed amount
//!   at +0x10, and title+0x63F9420, the pickup's own amount) give a player
//!   ped the money the same way, which the page repeats with its own amount
//!   (title+0x333C930 is the fixed one's give):
//!   - title+0x4DA28F0 `(handle) -> bool`: the ped of this handle
//!     (ped+0x9C) is a player;
//!   - title+0x4DD470 `(handle) -> inventory`: the player's inventory
//!     (component 0x26 of the ped component table, then +0x18);
//!   - a transaction on the stack: vtable title+0x670ED20, +0x10 the source
//!     joaat("PICKUP") 0xBC9403C8, +0x18 0xE9458527, the rest zero (0x40
//!     bytes), and an item `{0x64C35A35, amount as f32, 0}` (the hash is in
//!     the image only in the two money rewards);
//!   - title+0x1A2C1C0 `(transaction, item)` lists the item in it;
//!   - title+0x1BDFA40 `(inventory, item, transaction, &flags)` asks the
//!     inventory for it (flags 0, as the reward leaves it outside a replay);
//!   - title+0x4D9C130 frees the transaction's lists at +0x38 and +0x28.
//!   Another ped (not a player) carries cash in a u16 at +0x54 of another
//!   component instead; the page never takes that branch.
//!
//! Not found, so not offered: armour, ammunition, invincibility and weapons.
//! Nothing in the cheat table touches them, and no other place of the title
//! that does is known.
//!
//! Each item runs only when it is picked: the menu queues it
//! ([`Queue::push`]) and the title thread takes it from the queue at the
//! next call of the cheat input's update, right after the title's own
//! reader ran, which is where the title's cheats run when a code matches.

use std::collections::VecDeque;
use std::sync::Mutex;

use crate::tables::hooks::CallSite;

mod speed;
pub mod script;

/// What an item of the page does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Runs the title's cheat of this index in its table.
    Title(usize),
    /// Moves the clock this many hours forward.
    HoursForward(u8),
    /// Moves the clock forward to this hour, minute 0 (the next day's if
    /// the hour has passed).
    ClockTo(u8),
    /// Gives the player this many dollars, as a money pickup does
    /// ([`Money`]).
    Money(u32),
    /// Read pocket currency once on the title thread. No transaction.
    ReadCash,
    RepairVehicle,
    SavePosition,
    /// Enter opens an editor; only a confirmed ClockPick can run.
    ClockPicker,
}

/// An item of the Cheats page.
#[derive(Debug, Clone, Copy)]
pub struct Item {
    /// A key for logs and tests.
    pub key: &'static str,
    /// The row's label.
    pub label: &'static str,
    /// What it does, under the list.
    pub about: &'static str,
    pub action: Action,
}

const fn item(key: &'static str, label: &'static str, about: &'static str, action: Action) -> Item {
    Item { key, label, about, action }
}

/// The page's items, in their order.
pub const ITEMS: &[Item] = &[
    item(
        "health",
        "Restore health",
        "The title's own health cheat: the player's health back to its maximum, wounds and damage cleared.",
        Action::Title(2),
    ),
    item(
        "wanted_up",
        "Wanted level +1",
        "The title's own cheat: one wanted star more, up to the most the title allows.",
        Action::Title(3),
    ),
    item(
        "wanted_down",
        "Wanted level -1",
        "The title's own cheat: one wanted star less. Pick it again to lose the next one.",
        Action::Title(4),
    ),
    item(
        "weather",
        "Next weather",
        "The title's own cheat: the weather changes to the next type of its cycle at once.",
        Action::Title(6),
    ),
    item(
        "hour",
        "Clock +1 hour",
        "The title's clock one hour forward, through its own setter (past midnight it is the next day).",
        Action::HoursForward(1),
    ),
    item("morning", "Clock to 06:00", "The title's clock forward to 06:00 (the next day's if that has passed).", Action::ClockTo(6)),
    item("noon", "Clock to 12:00", "The title's clock forward to 12:00 (the next day's if that has passed).", Action::ClockTo(12)),
    item("evening", "Clock to 18:00", "The title's clock forward to 18:00 (the next day's if that has passed).", Action::ClockTo(18)),
    item("midnight", "Clock to 00:00", "The title's clock forward to midnight, the start of the next day.", Action::ClockTo(0)),
    item(
        "cash_10k",
        "+$10,000",
        "Cash for the player, through the title's own path for a money pickup (its inventory and its HUD follow).",
        Action::Money(10_000),
    ),
    item(
        "cash_1m",
        "+$1,000,000",
        "Cash for the player, through the title's own path for a money pickup (its inventory and its HUD follow).",
        Action::Money(1_000_000),
    ),
    item(
        "annihilator",
        "Spawn: annihilator",
        "The title's own cheat: the vehicle model named annihilator (a helicopter in earlier titles) in front of the player.",
        Action::Title(12),
    ),
    item(
        "fbi",
        "Spawn: fbi",
        "The title's own cheat: the vehicle model named fbi (an unmarked police car in earlier titles) in front of the player.",
        Action::Title(9),
    ),
    item(
        "jetmax",
        "Spawn: jetmax",
        "The title's own cheat: the vehicle model named jetmax (a speedboat in earlier titles) in front of the player. The title refuses it in some states.",
        Action::Title(10),
    ),
    item(
        "comet",
        "Spawn: comet",
        "The title's own cheat: the vehicle model named comet (a sports car in earlier titles) in front of the player.",
        Action::Title(11),
    ),
    item(
        "sanchez",
        "Spawn: sanchez",
        "The title's own cheat: the vehicle model named sanchez (a dirt bike in earlier titles) in front of the player.",
        Action::Title(15),
    ),
    item("clock_picker", "Pick a clock time", "Choose an hour and minute, then confirm to move the clock forward.", Action::ClockPicker),
    item("pocket_cash", "Display cash", "Read the cash item in the active player's inventory once.", Action::ReadCash),
    item("repair_vehicle", "Instant repair", "Fix the current vehicle and restore its engine, body, tank and cleanliness.", Action::RepairVehicle),
    item("bookmarks", "Bookmarks", "Save, visit or delete a bookmark. When driving, use the vehicle position.", Action::SavePosition),
];

/// Keep the nativ64-only rows off the other host.
pub const LARP_ITEMS: &[Item] = ITEMS.split_at(ITEMS.len() - 4).0;

/// A cheat function of the title's table: its index, where it is and its
/// first whole instructions (compared before it is ever called).
#[derive(Debug, Clone, Copy)]
pub struct TitleCheat {
    pub index: usize,
    pub rva: usize,
    pub entry: &'static [u8],
}

/// Where a build has what the page runs.
#[derive(Debug, Clone, Copy)]
pub struct Table {
    /// BLAKE3 of the executable, hex (as `crate::tables::KNOWN_BUILDS`).
    pub blake3: &'static str,
    /// The cheat input update's call of the pad's reader
    /// (`call title+0x1BAE8B0`, no arguments, nothing returned that the
    /// caller reads): the hook calls the reader, then runs what is queued.
    pub tick: CallSite,
    /// The reader the call names.
    pub reader: usize,
    /// The table of 16 cheat functions (absolute addresses, relocated).
    pub dispatch: usize,
    pub cheats: &'static [TitleCheat],
    /// The clock's setter, `(hour, minute, second)`, and its first bytes.
    pub clock_forward: usize,
    pub clock_forward_entry: &'static [u8],
    /// The clock: hour, minute, second (`i32` each).
    pub clock: usize,
    /// The global holding the player's ped, 0 while there is none (the menus, a load). Every
    /// cheat function reads the player there, and the vehicle spawn (title+0x3011D30) reads
    /// its position without testing it, so a title cheat runs only while it is set.
    pub player: usize,
    /// Full handle in the active ped, and the instructions that identify the slot and field.
    pub player_handle_at: usize,
    pub player_evidence: &'static [(usize, &'static [u8])],
    /// Where the build gives the player money, if we know it.
    pub money: Option<Money>,
    pub transition_evidence: &'static [(usize, &'static [u8])],
    pub position_evidence: &'static [(usize, &'static [u8])],
    pub speed_evidence: &'static [(usize, &'static [u8])],
    /// The frame site of the script engine (cargo feature `scripting`): the call of the
    /// title's script update (`(paused: u8)`, nothing returned that the caller reads) in the
    /// job that runs the script threads. The hook calls the update, then writes the held
    /// per-frame values (`hle::cheats::script::own`). See `SCRIPT_UPDATE_EVIDENCE`.
    pub script_update: CallSite,
    /// The script update that the call names.
    pub script_update_fn: usize,
    /// Code that shows what the call is. All of it is compared before the call is replaced.
    pub script_update_evidence: &'static [(usize, &'static [u8])],
}

/// The path from the title frame to the script update.
///
/// The title frame calls the timer update (0x22264D0), then the update list (0x21B6CA0). One
/// entry of the list is the script system's update (0xB1AE10). It runs the job graph of the
/// scripts when the frame counter changed. The job 0x29ECFF0 calls the script update (0x3DEC110)
/// once. The script update calls the update of each live script thread on the calling OS thread.
/// So the call runs once per title frame, after every script thread of the frame.
const SCRIPT_UPDATE_EVIDENCE: &[(usize, &[u8])] = &[
    // The script system's update: mov eax, [frame counter]; cmp eax, [counter at the last
    // run]; jne (run the job graph).
    (0xB1_AE5D, &[0x8B, 0x05, 0xE1, 0x40, 0x0A, 0x0A, 0x3B, 0x05, 0x4F, 0x72, 0xE4, 0x05, 0x75, 0x42]),
    // The graph's set-up gives the job its function: lea rax, [title+0x29ECFF0].
    (0x29E_B96D, &[0x48, 0x8D, 0x05, 0x7C, 0x16, 0x00, 0x00]),
    // The job before the call: mov rax, [script graph]; lea rsi, [rsi+0xB28];
    // mov cl, [rax+0x6F6] (the pause flag of this run).
    (0x29E_D083, &[0x48, 0x8B, 0x05, 0x66, 0x7F, 0x1D, 0x05, 0x48, 0x8D, 0xB6, 0x28, 0x0B, 0x00, 0x00, 0x8A, 0x88, 0xF6, 0x06,
                   0x00, 0x00]),
    // The script update: push r15; push r14; push rsi; push rdi; push rbx; sub rsp, 0xA0.
    (0x3DE_C110, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xA0, 0x00, 0x00, 0x00]),
    // Its loop: mov rax, [script thread list]; mov rdi, [rax+r15*8].
    (0x3DE_C174, &[0x48, 0x8B, 0x05, 0xDD, 0xB6, 0x00, 0x06, 0x4A, 0x8B, 0x3C, 0xF8]),
    // The thread's update: mov rax, [rdi]; mov rcx, rdi; mov edx, ebx; call [rax+0x18].
    (0x3DE_C232, &[0x48, 0x8B, 0x07, 0x48, 0x89, 0xF9, 0x89, 0xDA, 0xFF, 0x50, 0x18]),
];

/// A title function the page calls: where it is and its first whole
/// instructions (compared before it is ever called).
#[derive(Debug, Clone, Copy)]
pub struct Call {
    pub rva: usize,
    pub entry: &'static [u8],
}

/// The money pickup's path, as the page takes it (see the module text).
#[derive(Debug, Clone, Copy)]
pub struct Money {
    /// `(handle) -> bool`: the handle's ped is a player.
    pub is_player: Call,
    /// `(handle) -> inventory`, 0 for none.
    pub inventory_of: Call,
    /// `(transaction, item)`: the item listed in the transaction.
    pub list_item: Call,
    /// `(inventory, item, transaction, flags)`.
    pub add: Call,
    /// `(pointer)`: the title's free.
    pub free: Call,
    /// The transaction's vtable.
    pub transaction_vtable: usize,
    /// The transaction's source (+0x10) and the other hash (+0x18).
    pub source: u32,
    pub kind: u32,
    /// The money item's hash.
    pub item: u32,
    /// The ped's handle in a ped.
    pub handle_at: usize,
    /// The transaction's two lists the title frees after the call.
    pub lists_at: [usize; 2],
    /// Code of the title's own money reward that does the same, compared
    /// before the page offers money: if it is not these bytes, the recipe
    /// above is not this build's.
    pub evidence: &'static [(usize, &'static [u8])],
}

impl Table {
    /// The cheat function of `index`, if the table has it.
    pub fn cheat(&self, index: usize) -> Option<&TitleCheat> {
        self.cheats.iter().find(|c| c.index == index)
    }
}

/// The tables we have, by build.
pub const TABLES: &[Table] = &[Table {
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    tick: CallSite { rva: 0x1BA_E8A4, bytes: [0xE8, 0x07, 0x00, 0x00, 0x00] },
    reader: 0x1BA_E8B0,
    dispatch: 0x63B_6D10,
    cheats: &[
        // push rsi; push rdi; push rbx; sub rsp, 0x20; mov rsi, [rip+0x7B4544A] (the player)
        TitleCheat { index: 2, rva: 0x301_19E0, entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x8B, 0x35, 0x4A, 0x54, 0xB4, 0x07] },
        // jmp title+0x3011BD0
        TitleCheat { index: 3, rva: 0x301_1BC0, entry: &[0xE9, 0x0B, 0x00, 0x00, 0x00] },
        // jmp title+0x3011C10
        TitleCheat { index: 4, rva: 0x301_1C00, entry: &[0xE9, 0x0B, 0x00, 0x00, 0x00] },
        // sub rsp, 0x28; call title+0x30119A0
        TitleCheat { index: 6, rva: 0x301_1CB0, entry: &[0x48, 0x83, 0xEC, 0x28, 0xE8, 0xE7, 0xFC, 0xFF, 0xFF] },
        // sub rsp, 0x28; mov rcx, <the model's hash>
        TitleCheat { index: 9, rva: 0x301_3330, entry: &[0x48, 0x83, 0xEC, 0x28, 0x48, 0xB9, 0x15, 0x2D, 0xEE, 0x68, 0xA5, 0x41, 0x86, 0x4E] },
        // sub rsp, 0x28; cmp byte [rip+0x68E453E], 0
        TitleCheat { index: 10, rva: 0x301_3360, entry: &[0x48, 0x83, 0xEC, 0x28, 0x80, 0x3D, 0x3E, 0x45, 0x8E, 0x06, 0x00] },
        TitleCheat { index: 11, rva: 0x301_33B0, entry: &[0x48, 0x83, 0xEC, 0x28, 0x48, 0xB9, 0xFB, 0xA3, 0xBD, 0xEC, 0xF8, 0x87, 0x9F, 0xC3] },
        TitleCheat { index: 12, rva: 0x301_33E0, entry: &[0x48, 0x83, 0xEC, 0x28, 0x48, 0xB9, 0x6B, 0x97, 0x6C, 0xE5, 0xCE, 0x91, 0x27, 0x1D] },
        TitleCheat { index: 15, rva: 0x301_3470, entry: &[0x48, 0x83, 0xEC, 0x28, 0x48, 0xB9, 0xDB, 0x74, 0xAC, 0x55, 0xD5, 0x23, 0xD3, 0x10] },
    ],
    clock_forward: 0x301_39E0,
    // push r14; push rsi; push rdi; push rbp; push rbx; sub rsp, 0x30; mov esi, r8d
    clock_forward_entry: &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x44, 0x89, 0xC6],
    clock: 0xAB5_CDD0,
    player: 0xAB5_6E38,
    player_handle_at: 0x9C,
    player_evidence: &[
        (0x27FA0FC, &[0x48, 0xC7, 0x05, 0x31, 0xCD, 0x35, 0x08, 0, 0, 0, 0]), // clear player
        (0x56FACDA, &[0x8B, 0x8E, 0x9C, 0, 0, 0]), // read ped handle after assignment
        (0x56FAD08, &[0x48, 0x8D, 0x0D, 0x29, 0xC1, 0x45, 0x05, 0x48, 0x89, 0xF2, 0xE8, 0xA9, 0x80, 0xC0, 0xFF]), // assign(&player, ped)
        // Entity handle constructor: append the pool-entry sequence in bits 22..31,
        // then store the whole index/pool/sequence word in the entity's handle field.
        (0x4F1535B, &[0xC1, 0xE2, 0x05, 0x81, 0xE2, 0, 0, 0xC0, 0xFF, 0x41, 0x09, 0xD2,
                      0x44, 0x89, 0x96, 0x9C, 0, 0, 0]),
    ],
    transition_evidence: &[
        // GET_IS_LOADING_SCREEN_ACTIVE; the normal path calls the following thunk.
        (0x3CCE07E, &[0x48, 0xB9, 0xA7, 0x40, 0x2B, 0x8E, 0xF3, 0x64, 0x9A, 0x6F, 0x48, 0x89, 0x08, 0xEB, 0xC2]),
        // Handler call.
        (0x3CCE05E, &[0xE8, 0x5D, 0xC7, 0x29, 0xFE]),
        // Jump to the loading-screen predicate.
        (0x1F6A7C0, &[0xE9, 0x0B, 0xBB, 0x01, 0x03]),
        // Nonzero dword at +0x7453ed0.
        (0x4F862D0, &[0x83, 0x3D, 0xF9, 0xDB, 0x4C, 0x02, 0x00, 0x0F, 0x95, 0xC0, 0xC3]),
        // IS_PLAYER_SWITCH_IN_PROGRESS.
        (0x445FE3E, &[0x48, 0xB9, 0xE0, 0x34, 0xDF, 0x12, 0xE2, 0x86, 0x68, 0xAD, 0x48, 0x89, 0x08, 0xEB, 0xC2]),
        // Handler call.
        (0x445FE1E, &[0xE8, 0x0D, 0x34, 0xC9, 0xFD]),
        // Jump to the character-switch predicate.
        (0x20F3230, &[0xE9, 0x3B, 0x9E, 0x0F, 0x03]),
        // State minus 3 indexes the offset table for states 3..5.
        (0x51ED070, &[0x8B, 0x0D, 0xCA, 0x79, 0x4E, 0x02, 0xB8, 0x10, 0x00, 0x00, 0x00, 0x83, 0xC1, 0xFD, 0x83, 0xF9, 0x02, 0x77, 0x0D]),
        // Otherwise use offset 0x10; return byte at state + offset + 0x38.
        (0x51ED083, &[0x89, 0xC8, 0x48, 0x8D, 0x15, 0xA4, 0x14, 0x4E, 0x01, 0x48, 0x8B, 0x04, 0xC2, 0x48, 0x8D, 0x0D, 0xA9, 0x79, 0x4E, 0x02, 0x0F, 0xB6, 0x44, 0x08, 0x38, 0xC3]),
        // Offsets for states 3, 4 and 5.
        (0x66CE530, &[0x50, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x90, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
    ],
    position_evidence: speed::POSITION,
    speed_evidence: speed::EVIDENCE,
    // call title+0x3DEC110 (the script update)
    script_update: CallSite { rva: 0x29E_D097, bytes: [0xE8, 0x74, 0xF0, 0x3F, 0x01] },
    script_update_fn: 0x3DE_C110,
    script_update_evidence: SCRIPT_UPDATE_EVIDENCE,
    money: Some(Money {
        // and ecx, 0x1FFFF; cmp ecx, 0x1FFFF
        is_player: Call { rva: 0x4DA_28F0, entry: &[0x81, 0xE1, 0xFF, 0xFF, 0x01, 0x00, 0x81, 0xF9, 0xFF, 0xFF, 0x01, 0x00] },
        // sub rsp, 0x28; call title+0x4DD490
        inventory_of: Call { rva: 0x4D_D470, entry: &[0x48, 0x83, 0xEC, 0x28, 0xE8, 0x17, 0x00, 0x00, 0x00] },
        // push r14; push rsi; push rdi; push rbx; sub rsp, 0x28
        list_item: Call { rva: 0x1A2_C1C0, entry: &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28] },
        add: Call { rva: 0x1BD_FA40, entry: &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28] },
        // jmp title+0x4D9C150
        free: Call { rva: 0x4D9_C130, entry: &[0xE9, 0x1B, 0x00, 0x00, 0x00] },
        transaction_vtable: 0x670_ED20,
        source: 0xBC94_03C8,
        kind: 0xE945_8527,
        item: 0x64C3_5A35,
        handle_at: 0x9C,
        lists_at: [0x38, 0x28],
        evidence: &[
            // mov ecx, ebp; call is_player
            (0x333_C94A, &[0x89, 0xE9, 0xE8, 0x9F, 0x5F, 0xA6, 0x01]),
            // lea rcx, [rsp+0x30]; lea rax, [transaction vtable]; vxorps; lea rdx, [rsp+0x24];
            // mov qword [rcx+8], 0; mov dword [rcx+0x10], source; mov [rcx+0x14], r14b (0);
            // mov [rcx], rax; mov dword [rcx+0x18], kind
            (
                0x333_C974,
                &[
                    0x48, 0x8D, 0x4C, 0x24, 0x30, 0x48, 0x8D, 0x05, 0xA0, 0x23, 0x3D, 0x03, 0xC5, 0xF8, 0x57, 0xC0, 0x48, 0x8D,
                    0x54, 0x24, 0x24, 0x48, 0xC7, 0x41, 0x08, 0x00, 0x00, 0x00, 0x00, 0xC7, 0x41, 0x10, 0xC8, 0x03, 0x94, 0xBC,
                    0x44, 0x88, 0x71, 0x14, 0x48, 0x89, 0x01, 0xC7, 0x41, 0x18, 0x27, 0x85, 0x45, 0xE9,
                ],
            ),
            // vcvtsi2ss xmm0, [rsi+0x10] (the reward's amount); mov dword [rdx], item;
            // vmovss [rdx+4], xmm0; mov [rdx+8], r14b (0); vzeroupper; call list_item
            (
                0x333_C9B2,
                &[
                    0xC5, 0xF2, 0x2A, 0x46, 0x10, 0xC7, 0x02, 0x35, 0x5A, 0xC3, 0x64, 0xC5, 0xFA, 0x11, 0x42, 0x04, 0x44, 0x88,
                    0x72, 0x08, 0xC5, 0xF8, 0x77, 0xE8, 0xF2, 0xF7, 0x6E, 0xFE,
                ],
            ),
            // mov ecx, [rdi+0x9C] (the ped's handle); call inventory_of
            (0x333_C9CE, &[0x8B, 0x8F, 0x9C, 0x00, 0x00, 0x00, 0xE8, 0x97, 0x0A, 0x1A, 0xFD]),
            // lea r9, [rsp+0x23] (flags); mov rcx, rdi (inventory); mov r8, rbx (transaction); call add
            (0x333_CA22, &[0x4C, 0x8D, 0x4C, 0x24, 0x23, 0x48, 0x89, 0xF9, 0x49, 0x89, 0xD8, 0xE8, 0x0E, 0x30, 0x8A, 0xFE]),
        ],
    }),
}];

/// The table of the build with this BLAKE3 hash, if we have one.
pub fn table(blake3_hex: &str) -> Option<&'static Table> {
    TABLES.iter().find(|t| t.blake3.eq_ignore_ascii_case(blake3_hex))
}

/// The target of the direct call `bytes` (`E8` and a 32-bit displacement)
/// at `rva`.
pub fn call_target(rva: usize, bytes: [u8; 5]) -> Option<usize> {
    if bytes[0] != 0xE8 {
        return None;
    }
    let rel = i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]) as isize;
    (rva as isize).checked_add(5 + rel).map(|t| t as usize)
}

/// The time `action` asks for, given the clock's `(hour, minute, second)`;
/// `None` for an item that is not the clock's. Hours wrap at 24 (the
/// title's setter makes an earlier time the next day's).
pub fn clock_after(now: (i32, i32, i32), action: Action) -> Option<(i32, i32, i32)> {
    match action {
        Action::Title(_) | Action::Money(_) | Action::ReadCash | Action::RepairVehicle | Action::SavePosition | Action::ClockPicker => None,
        Action::HoursForward(h) => {
            let hour = now.0.clamp(0, 23);
            Some(((hour + i32::from(h)) % 24, now.1.clamp(0, 59), now.2.clamp(0, 59)))
        }
        Action::ClockTo(h) => Some((i32::from(h) % 24, 0, 0)),
    }
}

/// A confirmed time and the date change the user saw in the preview.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ClockPick {
    minute: u16,
    pub next_day: bool,
}

impl ClockPick {
    pub fn preview(minute: u16, now: (i32, i32, i32)) -> Option<Self> {
        let (h, m, s) = now;
        if minute >= 1440 || !(0..24).contains(&h) || !(0..60).contains(&m) || !(0..60).contains(&s) {
            return None;
        }
        Some(Self { minute, next_day: i32::from(minute) * 60 < h * 3600 + m * 60 + s })
    }

    pub fn time(self) -> (i32, i32, i32) {
        (i32::from(self.minute / 60), i32::from(self.minute % 60), 0)
    }

    /// Don't advance the date if the preview didn't say we would (or vice versa).
    pub fn still_matches(self, now: (i32, i32, i32)) -> bool {
        Self::preview(self.minute, now) == Some(self)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct Request {
    /// Host world in which the user picked this row.
    pub generation: u64,
    pub item: usize,
    pub clock: Option<ClockPick>,
}

/// Requests the menu made that the title thread has not run yet.
pub struct Queue {
    items: Mutex<VecDeque<Request>>,
}

/// Why an item was not queued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refused {
    /// Not an item of [`ITEMS`].
    NoSuchItem,
    WrongPayload,
    /// [`Queue::LIMIT`] requests wait already.
    Full,
}

impl Queue {
    /// Requests that may wait at once; more are refused, so that a held
    /// key cannot pile up cheats.
    pub const LIMIT: usize = 4;

    pub const fn new() -> Queue {
        Queue { items: Mutex::new(VecDeque::new()) }
    }

    /// Item `item` (an index into [`ITEMS`]) to be run once.
    pub fn push(&self, item: usize) -> Result<(), Refused> {
        self.push_for(0, item, None)
    }

    pub fn push_clock(&self, item: usize, pick: ClockPick) -> Result<(), Refused> {
        self.push_for(0, item, Some(pick))
    }

    /// Bind the payload to the world that supplied its preview or selection.
    pub fn push_for(&self, generation: u64, item: usize, clock: Option<ClockPick>) -> Result<(), Refused> {
        let Some(row) = ITEMS.get(item) else {
            return Err(Refused::NoSuchItem);
        };
        if (row.action == Action::ClockPicker) != clock.is_some() {
            return Err(Refused::WrongPayload);
        }
        let mut q = self.items.lock().unwrap_or_else(|e| e.into_inner());
        if q.len() >= Self::LIMIT {
            return Err(Refused::Full);
        }
        q.push_back(Request { generation, item, clock });
        Ok(())
    }

    /// The oldest request, taken.
    pub fn pop(&self) -> Option<Request> {
        self.items.lock().unwrap_or_else(|e| e.into_inner()).pop_front()
    }

    /// How many wait.
    pub fn len(&self) -> usize {
        self.items.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for Queue {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_item_names_a_cheat_the_table_has_or_the_clock() {
        let t = table(crate::tables::KNOWN_BUILDS[0].blake3).expect("the build's table");
        for i in ITEMS {
            match i.action {
                Action::Title(n) => assert!(t.cheat(n).is_some(), "{}: cheat {n} not in the table", i.key),
                Action::HoursForward(h) => assert!((1..24).contains(&h), "{}", i.key),
                Action::ClockTo(h) => assert!(h < 24, "{}", i.key),
                Action::ClockPicker => assert!(!t.clock_forward_entry.is_empty()),
                Action::SavePosition => assert!(script::OWN.iter().any(|b| b.native == script::Native::SetCoords)),
                Action::RepairVehicle => assert!(script::OWN.iter().any(|b| b.native == script::Native::Fixed)),
                Action::ReadCash => assert!(script::OWN.iter().any(|b| b.native == script::Native::Item)),
                Action::Money(n) => {
                    assert!(t.money.is_some(), "{}", i.key);
                    assert!(n > 0 && n <= 1 << 24, "{}: exact as an f32", i.key);
                }
            }
            assert!(!i.label.is_empty() && i.label.is_ascii() && i.label.len() < 32, "{}: label fits the column", i.key);
            assert!(!i.about.is_empty() && i.about.is_ascii(), "{}", i.key);
        }
        let mut keys: Vec<_> = ITEMS.iter().map(|i| i.key).collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), ITEMS.len(), "keys are unique");
    }

    #[test]
    fn the_other_host_does_not_offer_native_only_rows() {
        for (i, item) in ITEMS.iter().enumerate() {
            assert_eq!(i >= LARP_ITEMS.len(), matches!(item.action, Action::ReadCash | Action::RepairVehicle | Action::SavePosition | Action::ClockPicker));
        }
    }

    #[test]
    fn the_tables_entries_are_whole_and_in_the_dispatch_range() {
        for t in TABLES {
            assert_eq!(call_target(t.tick.rva, t.tick.bytes), Some(t.reader));
            assert_eq!(call_target(t.script_update.rva, t.script_update.bytes), Some(t.script_update_fn));
            // The evidence holds the call's context and the start of the function it names.
            let has = |rva: usize| t.script_update_evidence.iter().any(|&(at, _)| at == rva);
            assert!(has(t.script_update_fn) && has(t.script_update.rva - 20));
            assert!(t.clock_forward_entry.len() >= 5);
            for c in t.cheats {
                assert!(c.index < 16, "the dispatch table has 16 entries");
                assert!(c.entry.len() >= 5);
            }
            let mut idx: Vec<_> = t.cheats.iter().map(|c| c.index).collect();
            idx.dedup();
            assert_eq!(idx.len(), t.cheats.len());
        }
        assert!(table("0000").is_none());
        assert!(table(&crate::tables::KNOWN_BUILDS[0].blake3.to_ascii_uppercase()).is_some());
    }

    #[test]
    fn the_player_slot_and_full_handle_match_the_title_instructions() {
        let t = table(crate::tables::KNOWN_BUILDS[0].blake3).unwrap();
        let evidence = |rva| t.player_evidence.iter().find(|e| e.0 == rva).unwrap().1;
        for (rva, len) in [(0x27FA0FC, 11), (0x56FAD08, 7)] {
            let disp = i32::from_le_bytes(evidence(rva)[3..7].try_into().unwrap());
            assert_eq!((rva + len).checked_add_signed(disp as isize), Some(t.player));
        }
        let constructor = evidence(0x4F1535B);
        assert_eq!(&constructor[5..9], &0xffc0_0000u32.to_le_bytes());
        assert_eq!(&constructor[15..], &(t.player_handle_at as u32).to_le_bytes());
        assert_eq!(&evidence(0x56FACDA)[2..6], &(t.player_handle_at as u32).to_le_bytes());
    }

    /// The title's money reward says each constant of the recipe: its calls
    /// name the functions, its stores the hashes, its lea the vtable.
    #[test]
    fn the_money_evidence_names_the_recipes_functions_and_hashes() {
        let m = table(crate::tables::KNOWN_BUILDS[0].blake3).unwrap().money.unwrap();
        let ev = |rva: usize| m.evidence.iter().find(|e| e.0 == rva).unwrap().1;
        // a call: E8 and rel32, its end at `at + 5`
        let call = |rva: usize, at: usize| {
            let b = ev(rva);
            call_target(rva + at, b[at..at + 5].try_into().unwrap()).unwrap()
        };
        let u32_at = |rva: usize, at: usize| u32::from_le_bytes(ev(rva)[at..at + 4].try_into().unwrap());
        assert_eq!(call(0x333_C94A, 2), m.is_player.rva);
        assert_eq!(call(0x333_C9B2, 23), m.list_item.rva);
        assert_eq!(call(0x333_C9CE, 6), m.inventory_of.rva);
        assert_eq!(call(0x333_CA22, 11), m.add.rva);
        // lea rax, [rip + d] at +5 of the second slice, 7 bytes long
        assert_eq!((0x333_C974 + 5 + 7) as i64 + i64::from(u32_at(0x333_C974, 8) as i32), m.transaction_vtable as i64);
        assert_eq!(u32_at(0x333_C974, 32), m.source);
        assert_eq!(u32_at(0x333_C974, 46), m.kind);
        assert_eq!(u32_at(0x333_C9B2, 7), m.item);
        assert_eq!(ev(0x333_C9CE)[2..6], (m.handle_at as u32).to_le_bytes());
        for c in [m.is_player, m.inventory_of, m.list_item, m.add, m.free] {
            assert!(c.entry.len() >= 5);
        }
    }

    #[test]
    fn a_call_target_is_read_from_its_displacement() {
        assert_eq!(call_target(0x1000, [0xE8, 0, 0, 0, 0]), Some(0x1005));
        assert_eq!(call_target(0x1000, [0xE8, 0xFB, 0xFF, 0xFF, 0xFF]), Some(0x1000));
        assert_eq!(call_target(0x1000, [0xE9, 0, 0, 0, 0]), None);
    }

    #[test]
    fn the_clock_moves_forward_and_wraps_at_midnight() {
        let fwd = Action::HoursForward(1);
        assert_eq!(clock_after((7, 30, 15), fwd), Some((8, 30, 15)));
        assert_eq!(clock_after((23, 59, 59), fwd), Some((0, 59, 59)));
        // a clock not yet set (zeroes) or out of range is clamped
        assert_eq!(clock_after((0, 0, 0), fwd), Some((1, 0, 0)));
        assert_eq!(clock_after((99, -3, 70), fwd), Some((0, 0, 59)));
        assert_eq!(clock_after((15, 10, 0), Action::ClockTo(6)), Some((6, 0, 0)));
        assert_eq!(clock_after((15, 10, 0), Action::ClockTo(0)), Some((0, 0, 0)));
        assert_eq!(clock_after((15, 10, 0), Action::Title(2)), None);
    }

    #[test]
    fn clock_requests_require_a_time_and_the_same_rollover_at_execution() {
        let i = ITEMS.iter().position(|i| i.action == Action::ClockPicker).unwrap();
        let q = Queue::new();
        let pick = ClockPick::preview(0, (0, 0, 1)).unwrap();
        assert!(pick.next_day && !pick.still_matches((0, 0, 0)));
        assert!(ClockPick::preview(1440, (0, 0, 0)).is_none());
        assert!(ClockPick::preview(1439, (24, 0, 0)).is_none());
        assert_eq!(q.push(i), Err(Refused::WrongPayload));
        assert_eq!(q.push_clock(0, pick), Err(Refused::WrongPayload));
        q.push_clock(i, pick).unwrap();
        assert_eq!(q.pop().unwrap().clock, Some(pick));
    }

    #[test]
    fn a_confirmed_pick_keeps_the_generation_of_its_preview() {
        let i = ITEMS.iter().position(|i| i.action == Action::ClockPicker).unwrap();
        let pick = ClockPick::preview(90, (1, 0, 0)).unwrap();
        let q = Queue::new();
        q.push_for(17, i, Some(pick)).unwrap();
        assert_eq!(q.pop(), Some(Request { generation: 17, item: i, clock: Some(pick) }));
    }

    #[test]
    fn the_queue_takes_items_in_order_up_to_its_limit() {
        let q = Queue::new();
        assert!(q.is_empty());
        assert_eq!(q.push(ITEMS.len()), Err(Refused::NoSuchItem));
        for i in 0..Queue::LIMIT {
            assert_eq!(q.push(i), Ok(()));
        }
        assert_eq!(q.push(0), Err(Refused::Full));
        assert_eq!(q.len(), Queue::LIMIT);
        assert_eq!(q.pop().unwrap(), Request { generation: 0, item: 0, clock: None });
        assert_eq!(q.push(5), Ok(()));
        let rest: Vec<_> = std::iter::from_fn(|| q.pop()).map(|r| r.item).collect();
        assert_eq!(rest, [1, 2, 3, 5]);
        assert_eq!(q.pop(), None);
    }
}
