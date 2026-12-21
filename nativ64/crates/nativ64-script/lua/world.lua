-- world.lua: time, weather and traffic of the world, and the position, view and body of the
-- player, for scripts.
--
-- Uses the host functions clock_*, weather_set, traffic_density and player_*. The host records
-- an undo entry for each change except traffic and the view, so a stopped script restores the
-- world.
-- All angles are degrees. A heading is 0 to 360: 0 is north and 90 is west (counter-clockwise).
-- A call that acts on the host script (clock pause, teleport, weather) waits for the next
-- script tick.

world = {}
player = {}

local HOURS, MINUTES = 24, 60
local FULL_TURN = 360

-- player.teleport: the longest wait for the loaded check of the title, in game milliseconds.
-- A far place can load slowly. The option timeout_ms overrides it.
local TELEPORT_TIMEOUT_MS = 60000
-- The time that the loaded check must stay true. The title can report "loaded" for a moment
-- before the streaming of the new place starts.
local TELEPORT_SETTLE_MS = 1000
-- The time between two loaded checks.
local TELEPORT_POLL_MS = 100
-- The largest distance in metres between the place and the player after the load. The player
-- settles onto the ground: the title places a probed player 1 m above the ground, and a vehicle
-- is a few metres long. A fall through the map or a respawn moves the player much farther.
local TELEPORT_TOLERANCE_M = 3.0
-- The values of one bookmark from player_places: the number, the position and the heading.
local PLACE_VALUES = 3
-- The largest pitch of the gameplay camera in degrees. The title clamps it to 90.
local LOOK_PITCH_MAX = 90
-- The time that world.time waits after it set the clock and before it freezes the clock, in
-- game milliseconds. The title applies a new clock value in its next update.
local CLOCK_SETTLE_MS = 100
-- The longest duration of player.turn and world.weather in seconds. A longer one is a typing
-- error.
local SECONDS_MAX = 3600

-- Argument checks. `level` is the error level of the library function that was called.
local function number(value, name, level)
    if type(value) ~= "number" or value ~= value or value == math.huge or value == -math.huge then
        error(("%s must be a finite number, got %s"):format(name, tostring(value)), level + 1)
    end
    return value
end

local function whole(value, name, low, high, level)
    number(value, name, level + 1)
    if value ~= math.floor(value) or value < low or value > high then
        error(("%s must be a whole number from %d to %d, got %s"):format(name, low, high, tostring(value)), level + 1)
    end
    return math.floor(value)
end

-- The heading in degrees from 0 up to 360.
local function wrap_heading(degrees)
    return degrees % FULL_TURN
end

-- ---------------------------------------------------------------------------------------------
-- world

-- world.time(hour, minute [, { freeze = true }]): set the time of day. Hour is 0 to 23, minute
-- is 0 to 59. With freeze the clock stands still after the set, until world.release_time() or
-- the end of the script. The date does not change.
-- world.time(): return the hour and the minute.
function world.time(hour, minute, options)
    if hour == nil and minute == nil then
        return clock_get()
    end
    hour = whole(hour, "hour", 0, HOURS - 1, 2)
    minute = whole(minute, "minute", 0, MINUTES - 1, 2)
    clock_set(hour, minute)
    if options and options.freeze then
        if coroutine.isyieldable() then Wait(CLOCK_SETTLE_MS) end
        clock_pause(true)
    end
end

-- world.freeze_time(): stop the clock at the current time.
function world.freeze_time()
    clock_pause(true)
end

-- world.release_time(): let the clock run again.
function world.release_time()
    clock_pause(false)
end

-- world.weather(name) forces a weather: "sunny", "clear", "cloudy", "overcast", "rain" or "fog".
-- world.weather("live") returns to the title's weather schedule. An unknown name raises an
-- error that lists the allowed names.
-- world.weather(name, { seconds = 20 }) starts a blend to the weather and returns at once. The
-- blend takes `seconds` of game time, up to 3600. A later call replaces a running blend.
function world.weather(name, options)
    if type(name) ~= "string" then
        error("world.weather needs a name, as \"clear\" or \"live\"", 2)
    end
    if options ~= nil and type(options) ~= "table" then
        error("world.weather takes its seconds in a table, as { seconds = 20 }", 2)
    end
    local seconds = options and options.seconds
    if seconds == nil then return weather_set(name) end
    number(seconds, "seconds", 2)
    if seconds < 0 or seconds > SECONDS_MAX then
        error(("seconds must be from 0 to %d, got %s"):format(SECONDS_MAX, tostring(seconds)), 2)
    end
    return weather_set(name, seconds)
end

-- The title keeps a traffic factor for one frame only. A script thread calls the native in each
-- tick while a factor is set. That thread keeps the script alive until world.traffic(nil) or a
-- stop. In a frame without a tick, the host writes the factors again.
local traffic = nil
local pumping = false

local function pump()
    while traffic do
        traffic_density(traffic.people, traffic.vehicles)
        Wait(0)
    end
    pumping = false
end

-- world.traffic(factor): scale the people and the vehicles, from 0 (none) to 1 (normal).
-- world.traffic{ people = 2, vehicles = 1 } sets the two factors apart. The people go up to 2.
-- world.traffic(nil) ends it.
-- A vehicle factor of 0 stops new random vehicles. Vehicles on the road stay until the title
-- removes them. For an empty street, set the factor before a teleport.
function world.traffic(factors)
    if factors == nil then
        traffic = nil
        return
    end
    local people, vehicles
    if type(factors) == "table" then
        people, vehicles = factors.people, factors.vehicles
        if people == nil and vehicles == nil then
            error("world.traffic needs people or vehicles in the table", 2)
        end
        -- A missing part keeps the normal amount.
        people = people == nil and 1 or number(people, "people", 2)
        vehicles = vehicles == nil and 1 or number(vehicles, "vehicles", 2)
    else
        people = number(factors, "factor", 2)
        if people < 0 or people > 1 then
            error(("factor must be from 0 to 1, got %s: the people alone go up to 2"):format(tostring(people)), 2)
        end
        vehicles = people
    end
    -- Call once now, so that the caller gets an error of the native or of the range.
    traffic_density(people, vehicles)
    traffic = { people = people, vehicles = vehicles }
    if not pumping then
        pumping = true
        CreateThread(pump)
    end
end

-- ---------------------------------------------------------------------------------------------
-- player

-- player.position(): the position of the player, or of its vehicle, as a vector3.
function player.position()
    local at = player_pos()
    return at
end

-- player.heading(): the heading in degrees from 0 up to 360.
function player.heading()
    local _, heading = player_pos()
    return wrap_heading(heading)
end

-- player.waypoint(): the waypoint of the map as a vector3, or nil when no waypoint is set.
-- The z is the height of the map marker, not a ground height. A teleport to it can end in the
-- air or under the ground.
function player.waypoint()
    local at = player_waypoint()
    return at
end

-- player.ground(at): the height of the first ground below the vector3 `at`, or nil when the title
-- finds none. The title knows only the ground of loaded places.
function player.ground(at)
    return (player_ground(at))
end

-- player.places(): the bookmarks of the Cheats page, as a list of { id =, at =, heading = }.
-- `at` is a vector3. `heading` is in degrees, or nil when the bookmark has none.
-- player.teleport(p.at, p.heading) moves the player to a bookmark p.
function player.places()
    local values = table.pack(player_places())
    local list = {}
    for i = 1, values.n, PLACE_VALUES do
        list[#list + 1] = { id = values[i], at = values[i + 1], heading = values[i + 2] }
    end
    return list
end

-- Split a place into a vector3 and an optional heading. The place is a vector3 or a table with
-- x, y, z and an optional heading.
local function place_parts(place, heading)
    local at
    if type(place) == "table" then
        at = vector3(number(place.x, "place.x", 3), number(place.y, "place.y", 3), number(place.z, "place.z", 3))
        if heading == nil then heading = place.heading end
    elseif type(place) == "userdata" then
        at = place
    else
        error("player.teleport needs a vector3 or a table with x, y, z, got " .. type(place), 3)
    end
    return at, heading
end

-- Wait until the title reports the place as loaded for `settle` milliseconds. Return the player
-- position. Raise an error (at the level of the teleport caller) after `timeout` milliseconds or
-- when the player is farther than `tolerance` metres from the target.
local function wait_loaded(target, timeout, settle, tolerance)
    local start = GetGameTimer()
    local loaded_since = nil
    while true do
        Wait(TELEPORT_POLL_MS)
        local loaded, at = player_loaded()
        local now = GetGameTimer()
        if loaded then
            loaded_since = loaded_since or now
            if now - loaded_since >= settle then
                local distance = #(at - target)
                if distance > tolerance then
                    error(("the player is %.1f m from the place after the load (at most %g m)"):format(distance, tolerance), 3)
                end
                return at
            end
        else
            loaded_since = nil
        end
        if now - start > timeout then
            error(("the place is not loaded within %g s"):format(timeout / 1000), 3)
        end
    end
end

-- player.teleport(place [, heading [, options]]): move the player and wait until the title
-- reports the place as loaded. Return the position after the load. Call it in a script or a
-- thread, because it waits.
-- `place` is a vector3 or { x =, y =, z =, heading = }. Without a heading the player keeps its
-- heading. Options:
--   timeout_ms  the longest wait for the load (default 60000)
--   settle_ms   the time that the loaded check must stay true (default 1000)
--   tolerance   the largest distance in metres between the place and the player after the load
--               (default 3)
--   stay        true: the player stays at the place after the script (default false: the engine
--               moves the player back). A teleport without `stay` before it is still undone.
function player.teleport(place, heading, options)
    if not coroutine.isyieldable() then
        error("player.teleport waits until the place is loaded: call it in a script or a thread, not in a console line", 2)
    end
    options = options or {}
    local target
    target, heading = place_parts(place, heading)
    if heading == nil then
        heading = player.heading()
    else
        heading = wrap_heading(number(heading, "heading", 2))
    end
    local timeout = number(options.timeout_ms or TELEPORT_TIMEOUT_MS, "options.timeout_ms", 2)
    local settle = number(options.settle_ms or TELEPORT_SETTLE_MS, "options.settle_ms", 2)
    local tolerance = number(options.tolerance or TELEPORT_TOLERANCE_M, "options.tolerance", 2)
    player_place(target, heading, options.stay == true)
    -- Not a tail call: the error level of wait_loaded counts this function.
    local at = wait_loaded(target, timeout, settle, tolerance)
    return at
end

-- player.look(heading [, pitch]): turn the gameplay camera once to a world heading in degrees.
-- The pitch is -90 (down) to 90 (up) and is 0 without a value. The player can turn the view
-- again. The engine does not undo the turn.
function player.look(heading, pitch)
    heading = number(heading, "heading", 2)
    pitch = pitch == nil and 0 or number(pitch, "pitch", 2)
    if pitch < -LOOK_PITCH_MAX or pitch > LOOK_PITCH_MAX then
        error(("pitch must be from %d to %d degrees, got %s"):format(-LOOK_PITCH_MAX, LOOK_PITCH_MAX, tostring(pitch)), 2)
    end
    -- The title wraps the heading itself. Pass a value from -180 to 180.
    local wrapped = (heading + FULL_TURN / 2) % FULL_TURN - FULL_TURN / 2
    player_look(math.rad(wrapped), math.rad(pitch))
end

-- player.turn(degrees, seconds): turn the gameplay camera by `degrees` at a constant rate in
-- game time, and return after `seconds`. A positive value turns right (clockwise seen from
-- above). The turn starts level at the heading of the player. Call it in a script or a thread,
-- because it waits. The camera moves in each script tick. A frame without a tick shows no move.
function player.turn(degrees, seconds)
    if not coroutine.isyieldable() then
        error("player.turn waits until the turn ends: call it in a script or a thread, not in a console line", 2)
    end
    degrees = number(degrees, "degrees", 2)
    seconds = number(seconds, "seconds", 2)
    if seconds <= 0 or seconds > SECONDS_MAX then
        error(("seconds must be above 0 and at most %d, got %s"):format(SECONDS_MAX, tostring(seconds)), 2)
    end
    local heading = player.heading()
    local start = GetGameTimer()
    local fraction = 0
    while true do
        -- The heading grows counter-clockwise: a turn to the right makes it smaller.
        player.look(heading - degrees * fraction)
        if fraction >= 1 then
            return
        end
        Wait(0)
        fraction = math.min((GetGameTimer() - start) / (seconds * 1000), 1)
    end
end

-- player.freeze(on): hold the player in place. The engine releases the player at the end of the
-- script. `on` is true by default.
function player.freeze(on)
    entity_freeze(player_ped(), on ~= false)
end

-- player.hide(on): make the player invisible. The engine shows the player at the end of the
-- script. `on` is true by default.
function player.hide(on)
    entity_visible(player_ped(), on == false)
end
