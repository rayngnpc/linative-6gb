-- bench.lua: measured sections, pictures and notes for a benchmark script.
--
-- The functions send events to the launcher (bench_event). The launcher builds the report
-- sections from them. Section times are wall time (CLOCK_MONOTONIC), not game time.
--
-- A picture never falls into a measured section:
--   1. bench.shot raises an error while a section is open.
--   2. bench.shot returns only after the control thread took the picture.
--   3. The next section starts after bench.shot returned.
-- The order is: end of a section, picture request, picture taken, start of the next section.

bench = {}

local NAME_MAX = 40
local SECONDS_MAX = 3600
-- The longest wait of bench.shot for the picture of the launcher, in seconds.
local PHOTO_WAIT = 30

-- bench.settle looks at the script ticks of the last SETTLE_SPAN seconds as two halves.
-- Each half needs SETTLE_MIN_TICKS ticks: below 5 ticks a second no section measures a useful
-- rate. No gap between two ticks is longer than SETTLE_GAP seconds: a longer gap is a stall
-- while the title streams. The mean tick intervals of the halves differ by SETTLE_TOLERANCE or
-- less: the rate does not climb any more.
local SETTLE_SPAN = 4
local SETTLE_MIN_TICKS = 10
local SETTLE_GAP = 1
local SETTLE_TOLERANCE = 0.15
-- The longest wait of bench.settle in seconds, when the script gives no timeout.
local SETTLE_TIMEOUT = 60
-- bench.settle removes old ticks from its list when this many are old, so that a long wait
-- does not fill the memory.
local SETTLE_DROP = 1000

-- The open section, and the section and picture names that this run used.
local open = nil
local sections = {}
local shots = {}

local function check_name(who, name)
  if type(name) ~= "string" or #name < 1 or #name > NAME_MAX or name:find("[^A-Za-z0-9_%-]") then
    error(who .. ": the name must be 1 to " .. NAME_MAX .. " letters, digits, - or _, given "
          .. (type(name) == "string" and ("\"" .. name .. "\"") or type(name)), 3)
  end
end

-- bench.measure(name, seconds_or_function): measure one section in wall time. `what` is a
-- number of seconds (above 0, at most 3600) or a function. Sections do not nest. `name` has 1 to
-- 40 letters, digits, - or _, and is used once per run.
function bench.measure(name, what)
  check_name("bench.measure", name)
  if open then
    error("bench.measure: the section \"" .. open .. "\" is still open: sections do not nest", 2)
  end
  if sections[name] then
    error("bench.measure: the section \"" .. name .. "\" ran already: use a new name", 2)
  end
  local seconds
  if type(what) == "number" then
    if what ~= what or what <= 0 or what > SECONDS_MAX then
      error("bench.measure: seconds must be above 0 and at most " .. SECONDS_MAX .. ", given " .. tostring(what), 2)
    end
    seconds = what
  elseif type(what) ~= "function" then
    error("bench.measure: the second argument is a number of seconds or a function, given " .. type(what), 2)
  end
  sections[name] = true
  open = name
  local start = bench_event("section_begin", name)
  if seconds then
    while bench_now() - start < seconds do
      Wait(0)
    end
  else
    what()
  end
  bench_event("section_end", name)
  open = nil
end

-- bench.shot(name): ask the launcher for a picture and wait until it is taken. It is an error
-- inside a section. `name` follows the rules of bench.measure and is used once per run.
function bench.shot(name)
  check_name("bench.shot", name)
  if open then
    error("bench.shot: not inside the section \"" .. open .. "\": a picture inside a measured section "
          .. "would disturb its frames. Take it before or after the section.", 2)
  end
  if shots[name] then
    error("bench.shot: the picture \"" .. name .. "\" was taken already: use a new name", 2)
  end
  shots[name] = true
  local asked = bench_event("shot", name)
  while true do
    local code = bench_photo(name)
    if code ~= nil then
      if code ~= 0 then
        error("bench.shot: the picture \"" .. name .. "\" failed with code " .. code
              .. " (1: no frame in time, -2: not read back)", 2)
      end
      return
    end
    if bench_now() - asked > PHOTO_WAIT then
      error("bench.shot: no picture \"" .. name .. "\" within " .. PHOTO_WAIT .. " s: does the launcher run this script?", 2)
    end
    Wait(0)
  end
end

-- Whether the ticks at `times` (wall seconds, ascending, first index `first`) ran steadily in
-- the last SETTLE_SPAN seconds before `now`.
local function ticks_steady(times, first, now)
  local middle = now - SETTLE_SPAN / 2
  local halves = { {}, {} }
  for i = first, #times do
    if i > first and times[i] - times[i - 1] > SETTLE_GAP then
      return false
    end
    local half = times[i] < middle and halves[1] or halves[2]
    half[#half + 1] = times[i]
  end
  local means = {}
  for i, half in ipairs(halves) do
    if #half < SETTLE_MIN_TICKS then
      return false
    end
    means[i] = (half[#half] - half[1]) / (#half - 1)
  end
  return math.abs(means[2] - means[1]) <= SETTLE_TOLERANCE * math.max(means[1], means[2])
end

-- bench.settle([timeout_seconds]): wait until the script ticks run at a steady rate, for
-- example after player.teleport. Return the seconds of the wait. Raise an error after
-- timeout_seconds (default 60, at most 3600).
-- A script tick does not run in every frame of the title. The check uses the tick rate, not the
-- frame rate. A steady rate does not show that all models and textures of the place are in
-- memory.
function bench.settle(timeout)
  if not coroutine.isyieldable() then
    error("bench.settle waits: call it in a script or a thread, not in a console line", 2)
  end
  timeout = timeout == nil and SETTLE_TIMEOUT or timeout
  if type(timeout) ~= "number" or timeout ~= timeout or timeout <= 0 or timeout > SECONDS_MAX then
    error("bench.settle: the timeout must be above 0 and at most " .. SECONDS_MAX .. " seconds, given "
          .. tostring(timeout), 2)
  end
  local start = bench_now()
  local times, first = {}, 1
  while true do
    Wait(0)
    local now = bench_now()
    times[#times + 1] = now
    while times[first] < now - SETTLE_SPAN do
      first = first + 1
    end
    if first > SETTLE_DROP then
      local kept = {}
      for i = first, #times do kept[#kept + 1] = times[i] end
      times, first = kept, 1
    end
    if now - start >= SETTLE_SPAN and ticks_steady(times, first, now) then
      return now - start
    end
    if now - start > timeout then
      error(("bench.settle: the ticks did not run steadily within %g s"):format(timeout), 2)
    end
  end
end

-- bench.note(text): add a line to the notes of the report.
function bench.note(text)
  bench_event("note", tostring(text))
end
