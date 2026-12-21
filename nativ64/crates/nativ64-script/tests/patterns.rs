//! The string functions with patterns against those of the Lua library: the same results and the
//! same errors.

use mlua::{Lua, LuaOptions, StdLib};
use nativ64_script::{Engine, Host, Limits, Refusal, Value};

struct NoHost;

impl Host for NoHost {
    fn call_native(&mut self, _: u64, _: &[Value]) -> Result<Vec<Value>, Refusal> {
        Ok(vec![])
    }
    fn game_time_ms(&self) -> u64 {
        0
    }
    fn log(&mut self, _: &str) {}
}

/// Every result of the four functions for one text, pattern and first place, as one text.
const ALL: &str = r#"
local s, p, init = ...
local function show(ok, ...)
  if not ok then return "error " .. tostring((...)):gsub("^[^ ]+:%d+: ", "") end
  local out = { tostring(select('#', ...)) }
  for i = 1, select('#', ...) do
    local v = select(i, ...)
    out[#out + 1] = math.type(v) or type(v)
    out[#out + 1] = tostring(v)
  end
  return table.concat(out, "|")
end
local function all(s, p, init)
  local list = {}
  for a, b, c in s:gmatch(p, init) do list[#list + 1] = tostring(a) .. "," .. tostring(b) .. "," .. tostring(c) end
  return table.concat(list, ";")
end
return table.concat({
  show(pcall(string.find, s, p, init)),
  show(pcall(string.find, s, p, init, true)),
  show(pcall(string.match, s, p, init)),
  show(pcall(all, s, p, init)),
  show(pcall(string.gsub, s, p, "<%0%%>")),
  show(pcall(string.gsub, s, p, "[%1]", 2)),
  show(pcall(string.gsub, s, p, function(a, b) return b and a end)),
  show(pcall(string.gsub, s, p, { a = "A", ab = 7, [1] = "one", b = false })),
}, "\n")
"#;

/// A small generator with a fixed start: the same cases in each run.
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
    fn join(&mut self, parts: &[&str], most: usize) -> String {
        (0..self.below(most + 1))
            .map(|_| parts[self.below(parts.len())])
            .collect()
    }
}

fn quoted(s: &str) -> String {
    s.bytes().map(|b| format!("\\{b:03}")).collect()
}

#[test]
fn patterns_give_the_results_of_the_lua_library() {
    const TEXT: [&str; 10] = ["\0", "a", "b", "ab", "1", " ", "(", ")", "-", "B"];
    const ITEMS: [&str; 36] = [
        "a", "b", ".", "%a", "%d", "%s", "%W", "%u", "%(", "[ab]", "[^a]", "[a-c1]", "[]a]",
        "[%a-]", "[^%s]", "(", ")", "()", "(a", "b)", "*", "+", "-", "?", "^", "$", "%1", "%2",
        "%b()", "%bab", "%f[%a]", "%z", "\0", "%f[^a]", "[", "%",
    ];
    let lua = Lua::new_with(
        StdLib::STRING | StdLib::TABLE | StdLib::MATH,
        LuaOptions::new(),
    )
    .unwrap();
    let original = lua.load(ALL).into_function().unwrap();
    let mut e = Engine::new(Limits {
        tick_budget: std::time::Duration::from_secs(1),
        ..Limits::default()
    });
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let mut found = 0;
    for case in 0..20_000 {
        let (text, pattern) = (random.join(&TEXT, 8), random.join(&ITEMS, 5));
        let init = random.below(12) as i64 - 5;
        let expected: String = original
            .call((text.as_str(), pattern.as_str(), init))
            .unwrap();
        let call = format!(
            "return (function(...) {ALL} end)(\"{}\", \"{}\", {init})",
            quoted(&text),
            quoted(&pattern)
        );
        let got = e.eval(&mut NoHost, &call).unwrap();
        // The Lua library reports an open capture only when the replacement reads it.
        if expected.contains("unfinished capture") {
            assert!(got.contains("unfinished capture"), "case {case}: {got}");
            continue;
        }
        assert_eq!(
            got, expected,
            "case {case}: text {text:?}, pattern {pattern:?}, first place {init}"
        );
        found += usize::from(!expected.starts_with("error") && !expected.starts_with("1|nil"));
    }
    assert!(found > 2000, "only {found} cases match");
}

#[test]
fn an_error_names_the_function_and_the_line_of_the_script() {
    let mut e = Engine::new(Limits::default());
    for (line, text) in [
        ("string.rep()", "lua:1: bad argument #1 to 'rep'"),
        (
            "table.concat({{}})",
            "lua:1: invalid value (table) at index 1 in table for 'concat'",
        ),
        ("('a'):find('[')", "lua:1: malformed pattern (missing ']')"),
        (
            "string.find(nil, 'a')",
            "lua:1: bad argument #1 to 'find' (string expected",
        ),
        (
            "('a'):gsub('a', '%2')",
            "lua:1: invalid capture index %2 in replacement string",
        ),
        (
            "('a'):find('a', false)",
            "lua:1: bad argument #3 to 'find' (number expected, got boolean)",
        ),
        (
            "('a'):gsub('a', 'b', 1.5)",
            "lua:1: bad argument #4 to 'gsub' (number has no integer representation)",
        ),
        ("('a'):gsub('a')", "lua:1: bad argument #3 to 'gsub'"),
        (
            "table.sort({2, 1}, function() error('own') end)",
            "lua:1: own",
        ),
    ] {
        let err = e
            .eval(&mut NoHost, &format!("{line} return 1"))
            .unwrap_err();
        assert!(err.starts_with(text), "{line}: {err}");
    }
}

#[test]
fn the_time_limit_names_the_line_for_each_library_call() {
    for call in [
        "s:rep(1)",
        "s:lower()",
        "s:upper()",
        "s:reverse()",
        "s:format()",
        "string.pack('s', s)",
        "string.unpack('z', s)",
        "s:find('.-b')",
        "s:match('.-b')",
        "s:gmatch('.-b')()",
        "s:gsub('.-b', '')",
        "table.concat(t)",
        "table.insert(t, 1, 'a')",
        "table.remove(t, 1)",
        "table.unpack(t, 1, 100)",
        "table.sort(t)",
        "table.move(t, 1, #t, 2)",
        "utf8.len(s)",
        "load(s)",
        "collectgarbage()",
    ] {
        let mut e = Engine::new(Limits::default());
        let source = format!(
            "local s, t = ('a'):rep(60000), {{}} for i = 1, 5000 do t[i] = 'a' end Wait(0)\n\
             while true do\n pcall(function() {call} end) end"
        );
        e.load_script(&mut NoHost, "p.lua", &source).unwrap();
        let error = (0..9).find_map(|_| e.tick(&mut NoHost).limit);
        let error = error.unwrap_or_else(|| panic!("{call}: no limit"));
        assert!(error.contains("p.lua:3"), "{call}: {error}");
    }
}

#[test]
fn metatables_and_long_texts_do_not_hold_a_tick() {
    let started = std::time::Instant::now();
    for (line, text) in [
        (
            "local t = setmetatable({}, {__len = function() return 2^40 // 1 | 0 end}) table.insert(t, 1, 0)",
            "table.insert: more than",
        ),
        (
            "local t = setmetatable({}, {__len = function() return 1 << 40 end}) table.remove(t, 1)",
            "table.remove: more than",
        ),
        (
            "local t = setmetatable({}, {__index = function() return '' end}) table.concat(t, '', 1, 1 << 40)",
            "table.concat: more than",
        ),
        (
            "local t = setmetatable({}, {__len = function() return 1 << 40 end}) table.sort(t)",
            "table.sort: more than",
        ),
        (
            "local c, t = 0, {} for i = 1, 1000 do t[i] = ('x'):rep(60000) .. i % 3 end setmetatable(t, {__len = function() c = c + 1 return c == 1 and 0 or 1000 end}) for i = 1, 1000 do table.sort(t) end",
            "time limit",
        ),
        (
            "local s = ('x'):rep(8000000) local a, b, t = s .. 'a', s .. 'b', {} for i = 1, 1000 do t[i] = i % 2 == 0 and a or b end table.sort(t, rawequal)",
            "time limit",
        ),
        (
            "load('local function d(n) if n == 0 then while true do end end return d(n - 1) + 0 end return d', '=prelude')()(150000)",
            "time limit",
        ),
        (
            "local s, n = ('-'):rep(8000000), 0 load(function() n = n + 1 return n == 1 and '--' or s end)",
            "time limit",
        ),
        (
            "local s, t = ('x'):rep(8000000), {} local a, b = s .. 'a', s .. 'b' for i = 1, 1000 do t[i] = i % 2 == 0 and a or b end table.sort(t)",
            "time limit",
        ),
        (
            "local t = {} for i = 1, 70000 do t[i] = -i end while true do table.sort(t) end",
            "time limit",
        ),
    ] {
        let mut e = Engine::new(Limits::default());
        let err = e.eval(&mut NoHost, line).unwrap_err();
        assert!(err.contains(text), "{line}: {err}");
    }
    assert!(started.elapsed().as_secs() < 5, "{:?}", started.elapsed());
}

#[test]
fn the_memory_limit_in_a_library_call_stops_the_script() {
    let mut e = Engine::new(Limits::default());
    let source =
        "CreateThread(function() while true do Wait(0) end end) Wait(0) string.rep('x', 100000000)";
    e.load_script(&mut NoHost, "p.lua", source).unwrap();
    let limit = (0..5).find_map(|_| e.tick(&mut NoHost).limit);
    assert!(limit.unwrap().contains("memory limit"));
}

#[test]
fn the_time_limit_names_the_line_of_the_script() {
    let mut e = Engine::new(Limits::default());
    let err = e
        .load_script(
            &mut NoHost,
            "p.lua",
            "\nlocal s = ('a'):rep(60000)\ns:find('.-b')",
        )
        .unwrap_err();
    assert!(
        err.contains("time limit") && err.contains("p.lua:3"),
        "{err}"
    );
}

#[test]
fn the_time_limit_in_the_library_names_the_line_of_the_script() {
    let mut e = Engine::new(Limits::default());
    let source = "local p, t = { at = vector3(0, 0, 0), look = vector3(1, 0, 0) }, {}
for i = 1, 20000 do t[i] = p end
camera.path(t)";
    let err = e.load_script(&mut NoHost, "p.lua", source).unwrap_err();
    assert!(
        err.contains("time limit") && err.contains("p.lua:3"),
        "{err}"
    );
}

#[test]
fn a_length_that_changes_counts_one_time() {
    let mut e = Engine::new(Limits::default());
    let line = "(function()
        local calls = 0
        local mt = {__len = function() calls = calls + 1 return calls == 1 and 2 or 1 << 40 end}
        local out = {}
        for name, args in pairs{insert = {1, 'n'}, remove = {1}, sort = {}, concat = {}} do
            calls = 0
            local t = setmetatable({'b', 'a'}, mt)
            table[name](t, table.unpack(args))
            out[#out + 1] = name .. calls .. (t[1] or '') .. (t[2] or '') .. (t[3] or '')
        end
        table.sort(out)
        return table.concat(out, ' ')
    end)()";
    let text = e.eval(&mut NoHost, line).unwrap();
    assert_eq!(text, "concat2ba insert1nba remove1a sort1ab");
}

#[test]
fn table_functions_give_the_results_and_errors_of_the_lua_library() {
    let plain = mlua::Lua::new();
    let mut e = Engine::new(Limits::default());
    // The engine adds the line to some errors of the library. The test compares the rest.
    for body in [
        "local t = {1, 2, 3} table.insert(t, 4) table.insert(t, 1, 0) table.insert(t, 6, 5) table.insert(t, '2', 9) return table.concat(t, ',')",
        "local t = {} table.insert(t, nil) table.insert(t, 1, nil) return #t",
        "table.insert({1}, 3, 0)",
        "table.insert({1}, 0, 0)",
        "table.insert({1}, 1.5, 0)",
        "table.insert({1}, {}, 0)",
        "table.insert({1}, nil, 0)",
        "table.insert({1})",
        "table.insert({1}, 1, 2, 3)",
        "table.insert(nil, 1)",
        "local t = {1, 2, 3} return table.remove(t), table.remove(t, 1), table.remove(t, 2), #t, table.remove(t, 1), table.remove(t), #t",
        "local t = {[0] = 'z'} return table.remove(t), t[0]",
        "table.remove({1, 2}, 4)",
        "table.remove({1, 2}, -1)",
        "table.remove({1, 2}, 'x')",
        "table.remove(5)",
        "local t = {3, 1, 2.5} table.sort(t) return table.concat(t, ' ')",
        "local t = {'b', 'c', 'a'} table.sort(t, function(a, b) return a > b end) return table.concat(t)",
        "local mt = {__lt = function(a, b) return a[1] < b[1] end} local t = {} for i = 1, 9 do t[i] = setmetatable({i * 5 % 9}, mt) end table.sort(t) local s = '' for i = 1, 9 do s = s .. t[i][1] end return s",
        "table.sort({1, 'a', 2})",
        "table.sort({{}, {}})",
        "table.sort({3, nil, 1})",
        "local t = setmetatable({}, {__len = function() return 1.5 end}) table.insert(t, 1)",
        "local t = setmetatable({}, {__len = function() return 1.5 end}) table.remove(t)",
        "local t = setmetatable({}, {__len = function() return 1.5 end}) table.sort(t)",
        "table.sort({1, 2}, 5)",
        "table.sort({1, 2, 3}, function() error('mine', 0) end)",
        "table.sort(nil)",
        "return table.concat({1, 2.5, 'x'}, '-', 2), table.concat({}, 'x'), table.concat({1, 2, 3}, ',', 2, 3)",
        "table.concat({1, {}, 3})",
        "table.concat({1}, ',', 1, 2)",
        "return load('error(\\'x\\')', '=name')()",
        "return load('error(\\'x\\')', '@name')()",
        "local n = 0 return load(function() n = n + 1 return n == 1 and 'error(\\'x\\')' or nil end)()",
    ] {
        let line = format!(
            "(function() local r = table.pack(pcall(function()\n{body}\nend)) for i = 1, r.n do r[i] = tostring(r[i]):gsub('^lua:%d+: ', '') end return table.concat(r, '|') end)()"
        );
        let want: String = plain
            .load(format!("return {line}"))
            .set_name("=lua")
            .eval()
            .unwrap();
        assert_eq!(e.eval(&mut NoHost, &line).unwrap(), want, "{body}");
    }
}
