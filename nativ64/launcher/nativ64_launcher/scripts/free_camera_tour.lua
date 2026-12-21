-- Benchmark: the camera drives low through the traffic around a city block.
-- Run it with: nativ64-launcher --bench --bench-script free_camera_tour.lua
--
-- Each section is the same drive:
--   road_clear_a   the reference: 12:00, clear, normal traffic
--   road_fog       fog
--   road_people2   twice the people
--   road_clear_b   the reference again: the drift of this run
--   road_rain      rain; last, because the roads stay wet after it
-- The camera stops only while a change of the weather or the traffic takes effect.

local PLACE = vector3(-948.54, -1453.19, 3.0) -- a crossing with many roads around it
local HEADING = 187.4
local FOV_DEG = 60

local options = bench.options or {}
local WARMUP_SECONDS = args.warmup or options.warmup or 10
local SECTION_SECONDS = 20   -- a section has full laps and is at least this long
local SECTIONS = 5
local RAMP_SECONDS = 2.5     -- soft start and soft stop
local NOTICE_SECONDS = 2

-- The script cannot read when these changes are complete: fixed waits.
local FOG_SECONDS = 2
local TRAFFIC_SECONDS = 12
local RAIN_SECONDS = 25      -- until the roads are wet

local cam, lap
local lap_time = 0 -- the time on the lap in seconds
local due          -- the game time at which the last part of the drive ended; nil: the camera stands

-- Drive for `seconds` of game time. The lap runs from `slow` to `fast` times as fast as the game
-- time. A part starts at the time at which the last part ended, so no frame repeats a position.
local function drive(seconds, slow, fast)
    local from, start = lap_time, due or GetGameTimer()
    local t = 0
    while t < seconds do
        t = math.min((GetGameTimer() - start) / 1000, seconds)
        lap_time = from + slow * t + (fast - slow) * t * t / (2 * seconds)
        if t < seconds then
            local at, rot = lap:pose(lap_time)
            cam:move(at)
            cam:turn(rot)
            Wait(0)
        end
    end
    due = start + seconds * 1000
end

-- A picture is taken in a thread while the camera drives on. A section waits for it.
local pictures = 0
local function picture(name)
    pictures = pictures + 1
    CreateThread(function()
        local ok, err = pcall(bench.shot, name)
        if not ok then bench.note(("no picture %s: %s"):format(name, err)) end
        pictures = pictures - 1
    end)
end

local number = 0
local function section(name, label, change)
    if change then
        drive(RAMP_SECONDS, 1, 0)
        change()
        due = nil
        drive(RAMP_SECONDS, 0, 1)
    end
    number = number + 1
    notice(("Benchmark %d/%d: %s"):format(number, SECTIONS, label), NOTICE_SECONDS)
    drive(NOTICE_SECONDS, 1, 1)
    while pictures > 0 do drive(0.5, 1, 1) end
    local laps = math.ceil(SECTION_SECONDS / lap.seconds)
    bench.measure(name, function() drive(laps * lap.seconds, 1, 1) end)
    picture(name)
end

world.time(12, 0, { freeze = true })
world.weather("clear")
world.traffic(1)
player.teleport(PLACE, HEADING)
player.freeze(true)
player.hide(true)
bench.settle()

local loop, why = road.loop{ at = PLACE }
if not loop then error("no drive at this place: " .. why) end
lap = road.lap(loop)
bench.note(("drive: %.0f m in %.1f s"):format(lap.length, lap.seconds))

local at, rot = lap:pose(0)
cam = camera.create{ at = at, rot = rot, fov = FOV_DEG }
cam:show()
drive(RAMP_SECONDS, 0, 1)
drive(math.max(WARMUP_SECONDS, lap.seconds), 1, 1) -- one lap loads the places of the drive

section("road_clear_a", "clear")
section("road_fog", "fog", function()
    world.weather("fog")
    Wait(FOG_SECONDS * 1000)
end)
section("road_people2", "twice the people", function()
    world.weather("clear")
    world.traffic{ people = 2 }
    Wait(TRAFFIC_SECONDS * 1000)
end)
section("road_clear_b", "clear, repeat", function()
    world.traffic(1)
    Wait(TRAFFIC_SECONDS * 1000)
end)
section("road_rain", "rain", function()
    world.weather("rain")
    Wait(RAIN_SECONDS * 1000)
end)
drive(RAMP_SECONDS, 1, 0)
while pictures > 0 do Wait(0) end
world.traffic(nil) -- ends the thread that holds the factors, so that the script ends
notice("Benchmark done", 5)
