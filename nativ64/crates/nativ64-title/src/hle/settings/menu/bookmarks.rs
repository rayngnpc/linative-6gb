//! Bookmarks subpage of the opt-in Cheats menu.

use super::*;

pub(super) fn load_book(s: &mut State) {
    if s.book.is_none() {
        let path = s.path.with_file_name(super::super::BOOKMARK_FILE);
        s.book = Some(
            crate::hle::settings::bookmarks::Book::load(&path)
                .map_err(|e| format!("Bookmark file not read: {e}")),
        );
    }
}

fn save_position_item() -> usize {
    crate::tables::cheats::ITEMS
        .iter()
        .position(|i| i.action == Action::SavePosition)
        .unwrap()
}

#[derive(Clone, Copy)]
enum Choice {
    Save,
    Waypoint,
    Coordinates,
    Undo,
    Go(u64, cheats::Position),
    Delete(u64),
}

fn choices(book: &crate::hle::settings::bookmarks::Book) -> impl Iterator<Item = Choice> + '_ {
    [Choice::Save, Choice::Waypoint, Choice::Coordinates, Choice::Undo]
        .into_iter()
        .chain(
            book.entries
                .iter()
                .flat_map(|&(id, p)| [Choice::Go(id, p), Choice::Delete(id)]),
        )
}

/// The note that asks for the coordinates.
const TYPE_HINT: &str = "Type x, y [, z [, heading]]. Without z the player goes to the ground.";

pub(super) fn act_on_bookmarks(s: &mut State, at: usize, act: u32) {
    s.menu.note = None;
    if let Some(text) = &s.menu.typing {
        if act & BACK != 0 {
            s.menu.typing = None;
        } else if act & CONFIRM != 0 {
            match super::coordinates::parse(text) {
                Ok(pick) => {
                    s.menu.typing = None;
                    queue_move(s, pick);
                }
                Err(why) => s.menu.note = Some(why),
            }
        }
        return;
    }
    if act & BACK != 0 {
        if s.menu.delete_id.take().is_none() {
            s.menu.bookmark_row = None;
            cheats::script::watch(cheats::script::Watch::Off);
        }
        return;
    }
    let Some(Ok(book)) = s.book.as_mut() else {
        return;
    };
    let n = choices(book).count();
    let at = at.min(n - 1);
    if let Some(id) = s.menu.delete_id {
        if act & CONFIRM != 0 {
            let path = s.path.with_file_name(super::super::BOOKMARK_FILE);
            s.menu.note = Some(match book.delete(&path, id) {
                Ok(()) => format!("Deleted bookmark #{id}."),
                Err(e) => format!("Not deleted: {e}"),
            });
            s.menu.bookmark_row = Some(at.min(choices(book).count() - 1));
            s.menu.delete_id = None;
        }
    } else if act & UP != 0 {
        s.menu.bookmark_row = Some((at + n - 1) % n);
    } else if act & DOWN != 0 {
        s.menu.bookmark_row = Some((at + 1) % n);
    } else if act & CONFIRM != 0 {
        let choice = choices(book).nth(at).unwrap();
        match choice {
            Choice::Save => {
                s.menu.note = Some(match cheats::request(save_position_item()) {
                    Ok(()) => "Waiting for player position.".into(),
                    Err(e) => e.text().into(),
                })
            }
            Choice::Delete(id) => s.menu.delete_id = Some(id),
            Choice::Waypoint => queue_move(s, cheats::script::Move::Waypoint),
            Choice::Coordinates => {
                s.menu.typing = Some(String::new());
                s.menu.note = Some(TYPE_HINT.into());
            }
            Choice::Go(_, p) => queue_move(s, cheats::script::Move::Saved(p)),
            Choice::Undo => queue_move(s, cheats::script::Move::Undo),
        }
    }
}

fn queue_move(s: &mut State, pick: cheats::script::Move) {
    s.menu.note = Some(match cheats::script::request(cheats::script::Pick::Move(pick)) {
        Ok(()) => "Move queued.", Err(e) => e.text(),
    }.into());
}

fn coordinates(p: cheats::Position) -> String {
    let [x, y, z] = p.xyz;
    let mut label = format!("{x:.2}, {y:.2}, {z:.2}");
    if let Some(h) = p.heading {
        label.push_str(&format!("  heading {:.1} deg", h.to_degrees()));
    }
    label
}

/// The title thread has finished reading. Only the copied coordinates reach the file.
pub(super) fn position_sampled(s: &mut State, xyz: Option<cheats::Position>) {
    load_book(s);
    if xyz.is_some() { s.menu.live = xyz; }
    let note = match (xyz, s.book.as_mut()) {
        (None, _) => "Player position not ready, try again.".into(),
        (Some(p), Some(Ok(book))) => {
            match book.add(&s.path.with_file_name(super::super::BOOKMARK_FILE), p) {
                Ok(id) => format!("Saved bookmark #{id}."),
                Err(e) => format!("Not saved: {e}"),
            }
        }
        _ => "Not saved: the bookmark file could not be read.".into(),
    };
    if s.menu.open && s.menu.bookmark_row.is_some() {
        s.menu.note = Some(note);
        show(s);
    }
}

pub(super) fn bookmarks_panel(s: &State, at: usize) -> Panel {
    let mut rows = vec![
        title_row(),
        row(Band::Plain, vec![span(1, "Bookmarks", Tone::Heading)]),
    ];
    let here = s.menu.live.map(coordinates).unwrap_or_else(|| "waiting for the game".into());
    rows.push(row(
        Band::Plain,
        vec![span(1, format!("Position: {here}"), Tone::Text)],
    ));
    rows.push(rule());
    if let Some(Ok(book)) = &s.book {
        let at = at.min(choices(book).count() - 1);
        let status = cheats::available(save_position_item())
            .map(|()| "read once")
            .unwrap_or_else(|e| e.text());
        let top = at.saturating_sub(VISIBLE - 1);
        for (i, choice) in choices(book).enumerate().skip(top).take(VISIBLE) {
            let label = match choice {
                Choice::Save => format!("Save current position  {status}"),
                Choice::Waypoint => if cheats::script::Pick::Move(cheats::script::Move::Waypoint).verified() { "Teleport to waypoint" } else { "Teleport to waypoint  not available" }.into(),
                Choice::Coordinates => match &s.menu.typing {
                    Some(text) => format!("Go to coordinates: {text}_"),
                    None if cheats::script::Pick::Move(cheats::script::Move::Typed(cheats::Position { xyz: [0.0; 3], heading: None })).verified() => "Go to coordinates".into(),
                    None => "Go to coordinates  not available".into(),
                },
                Choice::Undo => if cheats::script::Pick::Move(cheats::script::Move::Undo).verified() { "Undo last teleport" } else { "Undo last teleport  not available" }.into(),
                Choice::Go(id, p) => {
                    format!("Teleport to #{id}  {}", coordinates(p))
                }
                Choice::Delete(id) => format!("Delete #{id}"),
            };
            rows.push(row(
                if i == at { Band::Selected } else { Band::Plain },
                vec![span(1, label, Tone::Text)],
            ));
        }
    } else if let Some(Err(e)) = &s.book {
        rows.push(row(Band::Plain, vec![span(1, e, Tone::Fixed)]));
    }
    rows.push(rule());
    if let Some(id) = s.menu.delete_id {
        rows.push(row(
            Band::Plain,
            vec![span(1, delete_prompt(id), Tone::Later)],
        ));
    } else {
        rows.push(row(
            Band::Plain,
            vec![span(1, s.menu.note.as_deref().unwrap_or(""), Tone::Later)],
        ));
        let hints = if s.menu.typing.is_some() {
            "Digits, minus, point, comma or space  Backspace delete  Enter go  Esc cancel"
        } else {
            "Up/Down select  Enter select  Esc back"
        };
        rows.push(row(Band::Plain, vec![span(1, hints, Tone::Dim)]));
    }
    Panel {
        columns: COLUMNS,
        rows,
    }
}
