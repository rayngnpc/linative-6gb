//! Build of the Lua state: libraries, limits, the global functions of the engine.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use mlua::{Function, HookTriggers, Lua, LuaOptions, StdLib, Variadic, VmState};

use crate::Binding;
use crate::calls::{self, Key};
use crate::closes;
use crate::entity;
use crate::pattern::{self, Capture, Fault, Options};
use crate::shared::Shared;
use crate::undo::{Need, Undo};
use crate::vector;

/// The chunk name of a console line.
pub(crate) const CONSOLE_NAME: &str = "=lua";

/// Lua code that runs once per state, before any script.
/// It makes the error catchers rethrow a limit error, so a script cannot hide an endless loop.
const PRELUDE: &str = r#"
local tripped, push_thread, raw_native, raw_own, host_wait, HOST_WAIT, check_time, search, close_line, CLOSE_TEXT = ...
local pcall0, xpcall0, resume0, yield0, load0, yieldable0 = pcall, xpcall, coroutine.resume, coroutine.yield, load, coroutine.isyieldable
local function check(ok, ...)
  if not ok and tripped() then error((...), 0) end
  return ok, ...
end
pcall = function(f, ...) return check(pcall0(f, ...)) end
-- Lua calls the message handler with the hooks off when the error comes from a hook: after the
-- time limit, the handler does not run.
xpcall = function(f, h, ...)
  if type(h) ~= "function" then return check(xpcall0(f, h, ...)) end
  return check(xpcall0(f, function(m) if tripped() then return m end return h(m) end, ...))
end
coroutine.resume = function(co, ...) return check(resume0(co, ...)) end
local close0 = coroutine.close
coroutine.close = function(co) return check(close0(co)) end
Wait = function(ms) return yield0(ms or 0) end
CreateThread = function(f)
  if type(f) ~= "function" then error("CreateThread needs a function, got " .. type(f), 2) end
  push_thread(f)
end
-- The Rust side answers (true, results...) or (false, text). The error gets the position of the caller.
local function finish(ok, ...)
  if ok then return ... end
  error((...), 2)
end
-- A call that acts on the host context waits for it: the thread yields until a tick in the
-- host context. Outside a script thread there is no wait: the Rust side refuses the call.
local function settle(own, key)
  while host_wait(own, key) and yieldable0() do yield0(HOST_WAIT) end
end
make_native = function(id) return function(...) settle(false, id) return finish(raw_native(id, ...)) end end
make_own = function(name) return function(...) settle(true, name) return finish(raw_own(name, ...)) end end
-- A binding result times `scale`: radians become degrees. `none` makes an entity with the handle
-- zero nil. A nil result stays nil. An error names the binding and gets the position of the caller.
local function converted(name, scale, none, ok, ...)
  if not ok then error(name .. ": " .. (...), 2) end
  if not scale and not none then return ... end
  local r = ...
  if r == nil then return nil end
  if scale then return r * scale end
  return none(r)
end
-- A binding checks the count of its arguments, then calls its native by id. With a `scale`, it
-- multiplies the result by `scale`. With `none`, it returns nil for an entity with the handle zero.
make_binding = function(id, count, name, scale, none) return function(...)
  local given = select('#', ...)
  if given ~= count then
    error(name .. ": wrong count of arguments: " .. count .. " needed, " .. given .. " given", 2)
  end
  settle(false, id)
  return converted(name, scale, none, raw_native(id, ...))
end end
-- A raw native called by id gets no undo entry: the engine does not guess one from its name.
-- Use defer, or an own function of the host, for a change that must be undone.
native = function(id, ...) settle(false, id) return finish(raw_native(id, ...)) end
local tointeger = math.tointeger
-- Lua turns the hooks off while a __gc finalizer runs.
local setmetatable0, rawget0, rawlen0, type0, tonumber0, tostring0 = setmetatable, rawget, rawlen, type, tonumber, tostring
setmetatable = function(t, mt)
  if type0(mt) == "table" and rawget0(mt, "__gc") ~= nil then
    error("setmetatable: __gc is not offered to scripts, the time limit cannot stop a finalizer", 2)
  end
  return setmetatable0(t, mt)
end
-- The count hook cannot stop a C function, and it counts a call as one instruction. `spend` adds
-- the size of the data that a call works on, and checks the time after each CHECK_BYTES.
local CHECK_BYTES = 65536
local spent = 0
local function spend(size)
  spent = spent + size
  if spent >= CHECK_BYTES then spent = 0 check_time() end
end
local function size_of(v)
  local t = type0(v)
  return (t == "string" or t == "table") and rawlen0(v) or 0
end
-- The search for a place in an error text. `find` of the library is safe here: both texts are short.
local find0, sub0 = string.find, string.sub
-- The error text of the memory limit.
local NO_MEMORY = "not enough memory"
-- The results of a library call through pcall. An error of the library itself has no place: it
-- gets the place of the script's line and the name of the function.
local function results(name, ok, r, ...)
  if ok then
    if type0(r) == "string" then spend(#r) end
    return r, ...
  end
  if tripped() or type0(r) ~= "string" or r == NO_MEMORY then error(r, 0) end
  -- The place and the name are at the start: a script can raise a long text.
  local head = sub0(r, 1, 256)
  local _, own = find0(head, "^prelude:%d+: ")
  if own then r = sub0(r, own + 1) head = sub0(r, 1, 256)
  elseif find0(head, "^[^\n:]+:%d+: ") then error(r, 0) end
  local from, to = find0(head, "'?'", 1, true)
  if from then r = sub0(r, 1, from) .. name .. sub0(r, to) end
  error(r, 2)
end
local function timed(lib, names)
  for name in names:gmatch("%a+") do
    local f = lib[name]
    lib[name] = function(a, ...)
      spend(size_of(a))
      return results(name, pcall0(f, a, ...))
    end
  end
end
-- An error text shows these names.
local rep, move, concat, insert, remove, sort =
  string.rep, table.move, table.concat, table.insert, table.remove, table.sort
-- Charges the elements `first` to `last` of a table. A metatable can give any length and any
-- element, so the length of the data in the table is no limit.
local MAX_ELEMENTS = 4194304
local function spend_range(name, first, last)
  local from, to = tonumber0(first), tonumber0(last)
  if not (from and to and to > from) then return end
  -- In floats: the difference of two integers can wrap.
  if to * 1.0 - from >= MAX_ELEMENTS then
    error("table." .. name .. ": more than " .. MAX_ELEMENTS .. " elements in one call", 3)
  end
  spend(to - from)
end
local function integer_of(v, i, name, default)
  if v == nil then return default end
  local number = tonumber0(v)
  local integer = number and tointeger(number)
  if integer then return integer end
  local reason = number and "number has no integer representation" or "number expected, got " .. type0(v)
  error(("bad argument #%d to '%s' (%s)"):format(i, name, reason), 3)
end
string.rep = function(s, n, sep)
  -- An empty string with an empty separator loops n times and allocates nothing.
  local count = tonumber0(n)
  if s == "" and (sep == nil or sep == "") and count then n = count > 0 and 1 or 0 end
  return rep(s, n, sep)
end
table.move = function(a1, f, e, t, a2)
  spend_range("move", f, e)
  return move(a1, f, e, t, a2)
end
-- `__len` can give another length for each call. The functions below read the length one time.
local function length_of(t)
  return tointeger(#t) or error("object length is not an integer", 3)
end
-- `insert` and `remove` run without `timed`: they are the most frequent calls, and they charge
-- the elements that they move. For wrong arguments, the library writes the error text.
local wrong = { insert = insert, remove = remove }
timed(wrong, "insert remove")
table.concat = function(t, sep, i, j)
  if j == nil and type0(t) == "table" then j = length_of(t) end
  spend_range("concat", i or 1, j)
  return concat(t, sep, i, j)
end
table.insert = function(t, ...)
  local count = select('#', ...)
  if type0(t) ~= "table" or count < 1 or count > 2 then return wrong.insert(t, ...) end
  local n = length_of(t)
  if count == 1 then t[n + 1] = (...) return end
  local at, value = ...
  at = integer_of(at, 2, "insert")
  if not at or at < 1 or at > n + 1 then return wrong.insert({}, at, value) end
  spend_range("insert", at, n + 1)
  move(t, at, n, at + 1)
  t[at] = value
end
table.remove = function(t, at)
  if type0(t) ~= "table" then return wrong.remove(t, at) end
  local n = length_of(t)
  at = integer_of(at, 2, "remove", n)
  if at ~= n and (at < 1 or at > n + 1) then return wrong.remove({}, -1) end
  local value = t[at]
  if at < n then
    spend_range("remove", at, n)
    move(t, at + 1, n, at)
    at = n
  end
  t[at] = nil
  return value
end
-- The sort works on a copy that the script cannot reach. The library compares short texts and
-- numbers. For other data a Lua function compares: the count hook runs there, and `spend`
-- counts the texts.
table.sort = function(t, before)
  if type0(t) ~= "table" or (before ~= nil and type0(before) ~= "function") then return sort(t, before) end
  local n = length_of(t)
  spend_range("sort", 0, n)
  local copy = move(t, 1, n, 1, {})
  local bytes, plain = n, true
  for i = 1, n do
    local kind = type0(copy[i])
    if kind == "string" then bytes = bytes + #copy[i]
    elseif kind ~= "number" then plain = before ~= nil end
    if bytes > CHECK_BYTES or not plain then break end
  end
  local compare = before
  if bytes > CHECK_BYTES or not plain then
    compare = function(a, b)
      spend(size_of(a))
      if before then return (before(a, b)) end
      return a < b
    end
  end
  -- With a nil element, the length of the copy can be smaller.
  if #copy ~= n then setmetatable0(copy, { __len = function() return n end }) end
  sort(copy, compare)
  move(copy, 1, n, 1, t)
end
timed(string, "rep sub byte char lower upper reverse format pack unpack")
timed(table, "concat unpack sort move")
timed(utf8, "len codepoint offset")
-- Binary chunks can crash the interpreter. Accept text chunks only. `load` catches the errors of
-- a reader function. The pieces of a reader come together first: the search for `<close>`
-- variables needs the whole text.
load = function(chunk, name, mode, ...)
  spend(size_of(chunk))
  local reader = type0(chunk) == "function"
  if reader then
    local pieces = {}
    while true do
      local ok, text = pcall0(chunk)
      if not ok then
        if tripped() then error(text, 0) end
        return nil, text
      end
      if text == nil or text == "" then break end
      if type0(text) ~= "string" then return nil, "reader function must return a string" end
      spend(#text)
      pieces[#pieces + 1] = text
    end
    chunk = concat(pieces)
  end
  -- A name with `=` is a name of the engine: `@` shows the same text.
  if name == nil and reader then name = "@(load)"
  elseif type0(name) == "string" and sub0(name, 1, 1) == "=" then name = "@" .. sub0(name, 2) end
  if type0(chunk) == "string" then
    local line = close_line(chunk)
    if line then
      local shown = type0(name) == "string" and sub0(name, 1, 1) == "@" and sub0(name, 2) or "load"
      return nil, shown .. ":" .. line .. ": " .. CLOSE_TEXT
    end
  end
  return check(load0(chunk, name, "t", ...))
end
local collectgarbage0 = collectgarbage
collectgarbage = function(opt, ...)
  opt = opt or "collect"
  if opt ~= "count" and opt ~= "collect" and opt ~= "step" and opt ~= "isrunning" then
    error("collectgarbage: option '" .. tostring0(opt) .. "' is not offered to scripts", 2)
  end
  if opt ~= "count" then spend(CHECK_BYTES) end
  return collectgarbage0(opt, ...)
end
-- The functions with patterns, on the matcher of the engine: it checks the time.
-- search(text, pattern, first, plain, anchor, not_at) returns the first and the last place and
-- the captures of a match, nil, or false and the reason.
local function text_of(v, i, name)
  local t = type0(v)
  if t == "string" then return v end
  if t == "number" then return tostring0(v) end
  error(("bad argument #%d to '%s' (string expected, got %s)"):format(i, name, v == nil and "no value" or t), 3)
end
local function matched(from, ...)
  if from == false then error((...), 2) end
  return from, ...
end
local function captured(s, from, to, ...)
  if from == false then error((to), 2) end
  if from == nil then return nil end
  if select('#', ...) == 0 then return sub0(s, from, to) end
  return ...
end
string.find = function(s, p, init, plain)
  s, p = text_of(s, 1, "find"), text_of(p, 2, "find")
  -- As in the library, a pattern without special characters is plain text.
  spend(#p)
  plain = plain or not find0(p, "[%^%$%*%+%?%.%(%[%%%-]")
  return matched(search(s, p, integer_of(init, 3, "find", 1), plain and true or false, true))
end
string.match = function(s, p, init)
  s, p = text_of(s, 1, "match"), text_of(p, 2, "match")
  return captured(s, search(s, p, integer_of(init, 3, "match", 1), false, true))
end
string.gmatch = function(s, p, init)
  s, p = text_of(s, 1, "gmatch"), text_of(p, 2, "gmatch")
  local at, last = integer_of(init, 3, "gmatch", 1), nil
  local function step(from, to, ...)
    if from then at, last = to + 1, to end
    return captured(s, from, to, ...)
  end
  return function()
    if at == nil then return nil end
    return step(search(s, p, at, false, false, last))
  end
end
-- The replacement text of gsub as a list: texts, and the numbers of captures.
local function parts_of(r)
  local parts, at = {}, 1
  while true do
    local percent = find0(r, "%", at, true)
    if not percent then break end
    local c = sub0(r, percent + 1, percent + 1)
    parts[#parts + 1] = sub0(r, at, percent - 1)
    if c == "%" then parts[#parts + 1] = c
    elseif find0(c, "^%d$") then parts[#parts + 1] = tonumber0(c)
    else error("invalid use of '%' in replacement string", 3) end
    at = percent + 2
  end
  parts[#parts + 1] = sub0(r, at)
  return parts
end
string.gsub = function(s, p, r, n)
  s, p = text_of(s, 1, "gsub"), text_of(p, 2, "gsub")
  n = integer_of(n, 4, "gsub")
  local kind = type0(r)
  if kind == "number" then r, kind = tostring0(r), "string" end
  if kind ~= "string" and kind ~= "table" and kind ~= "function" then
    error(("bad argument #3 to 'gsub' (string/function/table expected, got %s)"):format(r == nil and "no value" or kind), 2)
  end
  local parts = kind == "string" and parts_of(r)
  local out, at, last, count, anchored = {}, 1, nil, 0, sub0(p, 1, 1) == "^"
  -- One match: adds the text before it and its replacement. Returns whether there was one.
  local function replace(from, to, ...)
    if from == false then error((to), 3) end
    if from == nil then return false end
    local whole = sub0(s, from, to)
    local first = whole
    if select('#', ...) > 0 then first = (...) end
    out[#out + 1] = sub0(s, at, from - 1)
    if parts then
      for _, part in ipairs(parts) do
        if type0(part) == "number" then
          if part == 0 then part = whole
          elseif part == 1 then part = first
          elseif part <= select('#', ...) then part = (select(part, ...))
          else error("invalid capture index %" .. part .. " in replacement string", 3) end
        end
        out[#out + 1] = part
      end
    else
      local v
      if kind == "table" then v = r[first]
      elseif select('#', ...) > 0 then v = r(...)
      else v = r(whole) end
      local t = type0(v)
      if not v then v = whole
      elseif t ~= "string" and t ~= "number" then error("invalid replacement value (a " .. t .. ")", 3) end
      out[#out + 1] = v
    end
    at, last = to + 1, to
    return true
  end
  while (n == nil or count < n) and replace(search(s, p, at, false, true, last)) do
    count = count + 1
    if anchored then break end
  end
  out[#out + 1] = sub0(s, at)
  spend(#s)
  return concat(out), count
end
"#;

/// The chunk name of [`PRELUDE`] in error texts and on the stack.
const PRELUDE_NAME: &str = "prelude";

/// A new Lua state with the libraries, the limits and the globals of the engine, then the
/// natives `natives`, the own functions `owns` and the bindings `bindings`. It returns the state
/// and its `tostring`.
pub(crate) fn build(
    shared: &Arc<Shared>,
    natives: &[(String, u64)],
    owns: &[String],
    bindings: &[&'static Binding],
) -> mlua::Result<(Lua, Function)> {
    // Only libraries without access to files, processes or the debug interface.
    let libs = StdLib::COROUTINE | StdLib::TABLE | StdLib::STRING | StdLib::UTF8 | StdLib::MATH;
    let lua = Lua::new_with(libs, LuaOptions::new())?;
    let globals = lua.globals();
    // The base library always loads. Remove the functions that read files.
    for name in ["dofile", "loadfile"] {
        globals.set(name, mlua::Value::Nil)?;
    }
    lua.set_memory_limit(shared.limits.memory_bytes)?;
    let tostring: Function = globals.get("tostring")?;
    set_time_limit(&lua, shared)?;
    run_prelude(&lua, shared)?;
    define_defer(&lua, shared)?;
    define_print(&lua, shared, tostring.clone())?;
    let sh = shared.clone();
    globals.set(
        "GetGameTimer",
        lua.create_function(move |_, ()| Ok(sh.now_ms.load(Ordering::SeqCst) as i64))?,
    )?;
    // help(), help("world"), help("world.weather"): the library's own descriptions.
    // `define_bindings` replaces it with one that lists the bindings too.
    define_help(&lua, Vec::new())?;
    globals.set(
        "vector3",
        lua.create_function(|lua, (x, y, z): (f64, f64, f64)| vector::new_userdata(lua, x, y, z))?,
    )?;
    for (name, id) in natives {
        define_native(&lua, name, *id)?;
    }
    for name in owns {
        define_own(&lua, name)?;
    }
    crate::library::load(&lua)?;
    define_bindings(&lua, bindings)?;
    Ok((lua, tostring))
}

/// The time limit: a count hook on every thread ends a tick that runs past its deadline.
fn set_time_limit(lua: &Lua, shared: &Arc<Shared>) -> mlua::Result<()> {
    let sh = shared.clone();
    let interval = shared.limits.hook_interval.max(1);
    lua.set_global_hook(
        HookTriggers::new().every_nth_instruction(interval),
        move |lua, _| {
            if sh.time_ended() {
                return Err(time_error(lua, &sh));
            }
            Ok(VmState::Continue)
        },
    )
}

/// The source and the line of a Lua function on the stack. `None` for the code of the engine and
/// of mlua, which has a name with `=`. The `load` of the prelude gives no such name to a script.
fn place(dbg: &mlua::debug::Debug) -> Option<String> {
    let source = dbg.source();
    let name = source.source.as_deref()?;
    let line = dbg.current_line()?;
    let file = source.short_src.as_deref()?;
    (!name.starts_with('=') || name == CONSOLE_NAME).then(|| format!("{file}:{line}"))
}

/// The error of the time limit, with the line of the innermost function of the script.
fn time_error(lua: &Lua, shared: &Shared) -> mlua::Error {
    let place = (0..)
        .map_while(|level| lua.inspect_stack(level, place))
        .flatten()
        .next();
    let place = place.map_or_else(String::new, |p| format!(" (stopped at {p})"));
    mlua::Error::runtime(format!("{}{place}", shared.time_text()))
}

/// Runs [`PRELUDE`] with the Rust functions that it needs.
fn run_prelude(lua: &Lua, shared: &Arc<Shared>) -> mlua::Result<()> {
    let sh = shared.clone();
    let tripped = lua.create_function(move |_, ()| Ok(sh.tripped.load(Ordering::SeqCst)))?;
    let sh = shared.clone();
    let push_thread = lua.create_function(move |_, f: Function| {
        sh.pending.lock().unwrap_or_else(|e| e.into_inner()).push(f);
        Ok(())
    })?;
    let sh = shared.clone();
    let raw_native =
        lua.create_function(move |lua, (id, args): (i64, Variadic<mlua::Value>)| {
            Ok(calls::call_native(lua, &sh, id as u64, &args))
        })?;
    let sh = shared.clone();
    let raw_own =
        lua.create_function(move |lua, (name, args): (String, Variadic<mlua::Value>)| {
            Ok(calls::call_own(lua, &sh, &name, &args))
        })?;
    let sh = shared.clone();
    let host_wait = lua.create_function(move |_, (own, key): (bool, mlua::Value)| {
        Ok(match (own, &key) {
            (true, mlua::Value::String(name)) => {
                calls::waits_for_host(&sh, Key::Own(&name.to_string_lossy()))
            }
            (false, mlua::Value::Integer(id)) => {
                calls::waits_for_host(&sh, Key::Native(*id as u64))
            }
            _ => false,
        })
    })?;
    let sh = shared.clone();
    let check_time = lua.create_function(move |lua, ()| {
        if sh.time_ended() {
            return Err(time_error(lua, &sh));
        }
        Ok(())
    })?;
    lua.load(PRELUDE)
        .set_name(format!("={PRELUDE_NAME}"))
        .call::<()>((
            tripped,
            push_thread,
            raw_native,
            raw_own,
            host_wait,
            crate::HOST_WAIT,
            check_time,
            define_search(lua, shared)?,
            lua.create_function(|_, text: mlua::LuaString| {
                Ok(closes::close_line(&text.as_bytes()))
            })?,
            closes::CLOSE_TEXT,
        ))
}

/// The arguments of `search`: the text, the pattern, the first place, plain, anchor and the end
/// that does not count. Places are from 1, and a negative first place counts from the end.
type SearchArgs = (
    mlua::LuaString,
    mlua::LuaString,
    i64,
    bool,
    bool,
    Option<usize>,
);

/// `search` of the prelude: [`pattern::search`] until the time ends.
fn define_search(lua: &Lua, shared: &Arc<Shared>) -> mlua::Result<Function> {
    let sh = shared.clone();
    lua.create_function(move |lua, args: SearchArgs| {
        let (text, pattern, first, plain, anchor, not_at) = args;
        let (text, pattern) = (text.as_bytes(), pattern.as_bytes());
        let length = text.len() as i64;
        let from = match first {
            1.. => first - 1,
            0 => 0,
            _ => (length + first).max(0),
        };
        if from > length {
            return Ok(mlua::MultiValue::from_iter([mlua::Value::Nil]));
        }
        let options = Options {
            plain,
            anchor,
            not_at,
        };
        let found = pattern::search(&text, &pattern, from as usize, &options, &mut || {
            sh.time_ended()
        });
        Ok(match found {
            Ok(None) => mlua::MultiValue::from_iter([mlua::Value::Nil]),
            Ok(Some(found)) => {
                let place = |at: usize| mlua::Value::Integer(at as i64 + 1);
                let ends = [
                    Ok(place(found.start)),
                    Ok(mlua::Value::Integer(found.end as i64)),
                ];
                let captures = found.captures.iter().map(|c| match *c {
                    Capture::Place(at) => Ok(place(at)),
                    Capture::Text(a, b) => lua.create_string(&text[a..b]).map(mlua::Value::String),
                });
                ends.into_iter()
                    .chain(captures)
                    .collect::<mlua::Result<_>>()?
            }
            Err(Fault::Pattern(reason)) => mlua::MultiValue::from_iter([
                mlua::Value::Boolean(false),
                mlua::Value::String(lua.create_string(reason)?),
            ]),
            Err(Fault::Time) => return Err(time_error(lua, &sh)),
        })
    })
}

/// `defer(fn [, need])`: `fn` runs after the end of the script, in reverse order of the calls.
/// `need` is nil, "player" or an entity. Without the need the entry is dropped.
fn define_defer(lua: &Lua, shared: &Arc<Shared>) -> mlua::Result<()> {
    let sh = shared.clone();
    let defer = lua.create_function(move |_, (f, need): (Function, Option<mlua::Value>)| {
        let need = match need {
            None | Some(mlua::Value::Nil) => Need::Nothing,
            Some(mlua::Value::String(s)) if s.to_str().is_ok_and(|s| s == "player") => Need::Player,
            Some(v) => match entity::of(&v) {
                Some(e) => Need::Entity(e.0),
                None => {
                    return Err(mlua::Error::runtime(
                        "defer: the need is nil, \"player\" or an entity",
                    ));
                }
            },
        };
        sh.push_undo(Undo::lua("a deferred function", need, f))
            .map_err(mlua::Error::runtime)
    })?;
    lua.globals().set("defer", defer)
}

/// The longest line of `print` and the longest error text, in bytes. The rest is cut.
const TEXT_LIMIT: usize = 4096;

/// `line`, cut at [`TEXT_LIMIT`].
fn cut(mut line: String) -> String {
    if line.len() > TEXT_LIMIT {
        line.truncate(line.floor_char_boundary(TEXT_LIMIT));
        line.push_str(" [cut]");
    }
    line
}

/// `print(...)` writes one line to the host log.
fn define_print(lua: &Lua, shared: &Arc<Shared>, tostring: Function) -> mlua::Result<()> {
    let sh = shared.clone();
    let print = lua.create_function(move |_, args: Variadic<mlua::Value>| {
        // The Lua memory limit does not count this text: take no more than the line can show.
        let mut line = Vec::new();
        for (i, a) in args.iter().enumerate() {
            if line.len() > TEXT_LIMIT {
                break;
            }
            if i > 0 {
                line.push(b'\t');
            }
            let text = tostring.call::<mlua::LuaString>(a.clone())?;
            line.extend(text.as_bytes().iter().take(TEXT_LIMIT + 1));
        }
        let line = cut(String::from_utf8_lossy(&line).into_owned());
        sh.with_host(|h| h.log(&line));
        Ok(())
    })?;
    lua.globals().set("print", print)
}

/// Make a global Lua function `name` that calls the own function `name` of the host.
pub(crate) fn define_own(lua: &Lua, name: &str) -> mlua::Result<()> {
    let make: Function = lua.globals().get("make_own")?;
    let f: Function = make.call(name)?;
    lua.globals().set(name, f)
}

/// Make a global Lua function `name` that calls the native with this id.
pub(crate) fn define_native(lua: &Lua, name: &str, id: u64) -> mlua::Result<()> {
    let make: Function = lua.globals().get("make_native")?;
    let f: Function = make.call(id as i64)?;
    lua.globals().set(name, f)
}

/// Make the bindings `bindings`: one function per binding, in the Lua table of its binding table.
/// A binding table with the name of a library table goes into that table. A binding never
/// replaces a name of the table: a test lists such a clash.
pub(crate) fn define_bindings(lua: &Lua, bindings: &[&'static Binding]) -> mlua::Result<()> {
    let make: Function = lua.globals().get("make_binding")?;
    // A binding with the return `e+` returns nil for an entity with the handle zero: the title
    // gives that handle for no entity.
    let none = lua.create_function(|_, v: mlua::Value| {
        Ok(match entity::of(&v) {
            Some(e) if e.0 == [0, 0] => mlua::Value::Nil,
            _ => v,
        })
    })?;
    let mut defined = Vec::with_capacity(bindings.len());
    for b in bindings {
        let name = format!("{}.{}", b.table, b.name);
        // A `degrees` binding converts radians to degrees, the angle unit of the library.
        let scale = b.degrees.then_some(180.0 / std::f64::consts::PI);
        let none = (b.ret == "e+").then(|| none.clone());
        let table = table_global(lua, b.table)?;
        if table.contains_key(b.name)? {
            continue;
        }
        let f: Function = make.call((b.id as i64, b.count(), name.as_str(), scale, none))?;
        table.set(b.name, f)?;
        defined.push(*b);
    }
    define_help(lua, defined)
}

/// The global `help` ([`crate::help::help`]) with the bindings `bindings` after the library.
fn define_help(lua: &Lua, bindings: Vec<&'static Binding>) -> mlua::Result<()> {
    let help = lua.create_function(move |_, topic: Option<String>| {
        Ok(crate::help::help(topic.as_deref(), &bindings))
    })?;
    lua.globals().set("help", help)
}

/// The global table `name`. A new table when the global is nil, an error when it is no table.
fn table_global(lua: &Lua, name: &str) -> mlua::Result<mlua::Table> {
    let globals = lua.globals();
    if let Some(table) = globals.get::<Option<mlua::Table>>(name)? {
        return Ok(table);
    }
    let table = lua.create_table()?;
    globals.set(name, &table)?;
    Ok(table)
}

/// Compile `source` in a Lua state of its own with the limit `memory_bytes`. Nothing runs.
pub(crate) fn compiles(file_name: &str, source: &str, memory_bytes: usize) -> mlua::Result<()> {
    refuse_close(file_name, source)?;
    let lua = Lua::new_with(StdLib::NONE, LuaOptions::new())?;
    lua.set_memory_limit(memory_bytes)?;
    lua.load(source)
        .set_name(format!("@{file_name}"))
        .into_function()
        .map(|_| ())
}

/// Refuse a source with `<close>` variables, as a syntax error at their line.
pub(crate) fn refuse_close(shown_name: &str, source: &str) -> mlua::Result<()> {
    match closes::close_line(source.as_bytes()) {
        Some(line) => Err(mlua::Error::SyntaxError {
            message: format!("{shown_name}:{line}: {}", closes::CLOSE_TEXT),
            incomplete_input: false,
        }),
        None => Ok(()),
    }
}

/// Reduce an mlua error to one text without the Rust wrapper and without the stack traceback. A
/// text above [`TEXT_LIMIT`] is cut.
pub(crate) fn error_text(e: &mlua::Error, shared: &Shared) -> String {
    let memory = || {
        format!(
            "memory limit: the script needs more than {} bytes",
            shared.limits.memory_bytes
        )
    };
    let text = match e {
        mlua::Error::CallbackError { cause, .. } => return error_text(cause, shared),
        mlua::Error::MemoryError(_) => return memory(),
        mlua::Error::RuntimeError(s) => s.clone(),
        mlua::Error::SyntaxError { message, .. } => message.clone(),
        other => other.to_string(),
    };
    if text.contains("not enough memory") {
        return memory();
    }
    match text.find("\nstack traceback:") {
        Some(i) => cut(text[..i].to_string()),
        None => cut(text),
    }
}
