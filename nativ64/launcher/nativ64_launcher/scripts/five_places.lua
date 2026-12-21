-- The benchmark route of five places. At each place: 20 s standing still, 10 s turning right,
-- 10 s turning left. Clear weather, and the clock at 12:00 before each place.
-- Run it with: nativ64-launcher --bench --bench-script five_places.lua

local PLACES = {
    { name = "place1", x = -5271.6, y = 135.92, z = 2.06, heading = 187.4 },
    { name = "place2", x = -948.54, y = -1453.19, z = 3.0, heading = 187.4 },
    { name = "place3", x = -931.25, y = -333.27, z = 34.16, heading = 38.7 },
    { name = "place4", x = -2543.83, y = -6012.82, z = 5.94, heading = 284.0 },
    { name = "place5", x = -8039.94, y = 4308.55, z = 34.22, heading = 358.5 },
}
local STILL_SECONDS = 20
local TURN_SECONDS = 10
-- One full turn in TURN_SECONDS: each turn section shows every direction of the place.
local TURN_DEGREES_PER_SECOND = 36
-- The longest wait for the load and for a steady rate at each place, in seconds.
local LOAD_TIMEOUT = 60

world.weather("clear")
for _, place in ipairs(PLACES) do
    world.time(12, 0)
    player.teleport(place, nil, { timeout_ms = LOAD_TIMEOUT * 1000 })
    bench.note(("%s: steady after %.1f s"):format(place.name, bench.settle(LOAD_TIMEOUT)))
    bench.shot(place.name)
    bench.measure(place.name .. "_still", STILL_SECONDS)
    bench.measure(place.name .. "_turn_right", function()
        player.turn(TURN_DEGREES_PER_SECOND * TURN_SECONDS, TURN_SECONDS)
    end)
    bench.measure(place.name .. "_turn_left", function()
        player.turn(-TURN_DEGREES_PER_SECOND * TURN_SECONDS, TURN_SECONDS)
    end)
end
