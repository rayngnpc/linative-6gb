-- road.lua: the road network for scripts, and camera paths along the roads.
--
-- Uses the host function road_node. It only reads: there is no undo entry.
-- A heading is degrees: 0 looks along +y, 90 along -x, as camera.ROTATION and player.heading.

road = {}

-- road.path: defaults. The options of road.path override them.
road.defaults = {
    length = 600,     -- metres of road that the path follows
    step = 20,        -- metres between two points of the path
    height = 2.5,     -- metres above the road: low, through the traffic
    pitch = -5,       -- degrees: the camera looks a little down at the road
    turn = "alternate", -- at a crossing: "left", "right", "alternate" or "straight"
}

-- The nodes near each probe point that road.path compares. More nodes cost more calls of the
-- title; fewer can miss the road of a turn.
local CANDIDATES = 8
-- From this angle in degrees between the way and a node's heading, the node is on another road.
local TURN_ANGLE = 35
-- A node nearer than this part of the step does not move the path forward.
local MIN_ADVANCE = 0.4
-- The number of the closest node. road_node counts the nodes from 1, as road.node does.
local FIRST = 1
-- A node's heading is the drive direction of its lane. On the same road, a node counts only when
-- the move to it is within this angle of its heading: the opposite carriageway does not count.
local SAME_ROAD_ALIGN = 45
-- A node of another road counts when the move to it is within this angle of its heading: its lane
-- leads away from the crossing. The lane of the same road that comes toward it does not count.
local TURN_ALIGN = 90
-- The largest angle of a turn: a sharper one goes back.
local MAX_TURN = 135
-- A move to a node turns at most this much from the way.
local MAX_MOVE_ANGLE = 100
-- The start node: the closest node whose heading is within this angle of `heading`.
local START_ALIGN = 60
-- Besides the point ahead, road.path looks half a step ahead and this part of the step to the left
-- and to the right of it: there the roads of a crossing are.
local SIDE_PROBE = 0.75
-- After a turn, the next turn needs this many steps of road: the slip lanes of one junction are
-- not several crossings.
local TURN_GAP_STEPS = 2
-- Where no node is found one step ahead, road.path looks up to this many steps ahead.
local GAP_REACH = 2
-- A node more than this height per metre above or below is on another level (a bridge).
local MAX_CLIMB = 0.25

local function finite(n)
    return type(n) == "number" and n == n and n > -1e12 and n < 1e12
end

local function is_vector(v)
    if type(v) ~= "userdata" then return false end
    local ok, x = pcall(function() return v.x end)
    return ok and type(x) == "number"
end

-- road.node(at [, n]): the n-th closest road node to `at` (1, the default, is the closest), as
-- { at = vector3, heading = degrees }, or nil and the reason when no node is loaded there.
-- `at` is on the road surface. `heading` is the heading of the node's road, one of its two ways.
function road.node(at, n)
    if not is_vector(at) then error("road.node needs a vector3", 2) end
    n = n or FIRST
    if math.type(n) ~= "integer" or n < FIRST then error("road.node: n must be an integer from 1", 2) end
    local pos, heading = road_node(at, n)
    if pos == nil then return nil, heading end
    return { at = pos, heading = heading }
end

-- The heading in degrees of the flat way from a to b.
local function heading_of(a, b)
    return math.deg(math.atan(-(b.x - a.x), b.y - a.y)) % 360
end

-- The signed difference b - a of two headings in degrees, from -180 to 180. Positive is left.
local function turn_of(a, b)
    return (b - a + 180) % 360 - 180
end

local function flat_distance(a, b)
    local dx, dy = b.x - a.x, b.y - a.y
    return math.sqrt(dx * dx + dy * dy)
end

-- The key of a node: its position. Two calls give the same node the same key.
local function key(v)
    return string.format("%.2f %.2f %.2f", v.x, v.y, v.z)
end

-- The helpers for flat positions and headings, for the other library files and for scripts.
road.math = { heading = heading_of, turn = turn_of, distance = flat_distance, key = key }

-- Whether the lane of node c crosses the way from cur within one step ahead, with c at most one
-- step beyond that crossing point: then the turn to c is at the crossing and does not cut
-- through the block in front of it.
local function at_crossing(cur, fwd, c, step)
    local cf = camera.math.forward(c.heading, 0)
    local det = fwd.x * cf.y - fwd.y * cf.x
    if math.abs(det) < 1e-6 then return false end
    -- c.at = cur + fwd * t + cf * u: the crossing point is t ahead of cur and u behind c.
    local rx, ry = c.at.x - cur.x, c.at.y - cur.y
    local t = (rx * cf.y - ry * cf.x) / det
    local u = (fwd.x * ry - fwd.y * rx) / det
    return t >= 0 and t <= step and u >= 0 and u <= step
end

-- road.path{ from = vector3, heading =, length =, step =, height =, pitch =, turn = }
-- A list of points along the roads, from the road node closest to `from`, ready for
-- camera.path: { { at = vector3, rot = vector3(pitch, 0, heading) }, ... }. `heading` (degrees)
-- picks the start: the closest node whose lane drives within START_ALIGN of it; without it, the
-- closest node. The path drives with the traffic: it keeps the lane of a node heading and never
-- takes the opposite carriageway, and it turns only where another road crosses within one step. At a crossing the path
-- turns as `turn` says: "alternate" turns left, then right at the next crossing. The same start
-- gives the same path. The path ends early where no node ahead is loaded or the road ends.
-- Returns the points and the metres of road, or nil and the reason.
function road.path(o)
    if type(o) ~= "table" then error("road.path needs a table: { from = vector3, length = metres, ... }", 2) end
    if not is_vector(o.from) then error("road.path: from must be a vector3", 2) end
    local d = road.defaults
    local length = o.length or d.length
    local step = o.step or d.step
    local height = o.height or d.height
    local pitch = o.pitch or d.pitch
    local turn = o.turn or d.turn
    for name, v in pairs({ length = length, step = step, height = height, pitch = pitch }) do
        if not finite(v) then error("road.path: " .. name .. " must be a number", 2) end
    end
    if length <= 0 or step <= 0 then error("road.path: length and step must be above 0", 2) end
    if turn ~= "left" and turn ~= "right" and turn ~= "alternate" and turn ~= "straight" then
        error("road.path: turn must be \"left\", \"right\", \"alternate\" or \"straight\", got " .. tostring(turn), 2)
    end

    -- The start: the closest node that drives in the way of `heading`, else the closest.
    local start, why = road.node(o.from)
    if start == nil then return nil, why end
    if o.heading ~= nil then
        if not finite(o.heading) then error("road.path: heading must be a number of degrees", 2) end
        for n = FIRST, CANDIDATES do
            local c = road.node(o.from, n)
            if c == nil then break end
            if math.abs(turn_of(o.heading, c.heading)) <= START_ALIGN then start = c break end
        end
    end
    local way = start.heading
    local cur = start.at
    local seen = { [key(cur)] = true }
    local nodes = { cur }
    local travelled = 0
    local since_turn = math.huge
    local turn_from = way -- the way before the last turn
    local next_left = true -- the side of the next turn for "alternate"
    local up = vector3(0, 0, height)

    while travelled < length do
        local fwd = camera.math.forward(way, 0)
        local pick, same
        -- Where the nodes ahead leave a gap, look once more at twice the distance.
        for reach = 1, GAP_REACH do
            local stride = step * reach
            local ahead = cur + fwd * stride
            local half = cur + fwd * (stride / 2)
            local side = vector3(-fwd.y, fwd.x, 0) * (step * SIDE_PROBE) -- to the left of the way
            -- The same road: nodes ahead that drive this way. Other roads: nodes at an angle that lead
            -- away. Nodes on another level, nodes behind and nodes seen are left out.
            same = nil
            local left, right = nil, nil
            local got = {}
            for probe = 1, 3 do
                local at = probe == 1 and ahead or probe == 2 and half + side or half - side
                for n = FIRST, CANDIDATES do
                    local c = road.node(at, n)
                    if c == nil then break end
                    local k = key(c.at)
                    local dist = flat_distance(cur, c.at)
                    if not seen[k] and not got[k] and dist >= step * MIN_ADVANCE
                            and math.abs(c.at.z - cur.z) <= MAX_CLIMB * dist then
                        got[k] = true
                        local move = heading_of(cur, c.at)
                        local bend = turn_of(way, c.heading)
                        local drift = math.abs(turn_of(move, c.heading))
                        if math.abs(turn_of(way, move)) <= MAX_MOVE_ANGLE then
                            if math.abs(bend) < TURN_ANGLE then
                                if probe == 1 and drift <= SAME_ROAD_ALIGN then
                                    -- The lane nearest the line of the way: the same lane.
                                    local lateral = math.abs((c.at.x - cur.x) * fwd.y - (c.at.y - cur.y) * fwd.x)
                                    if same == nil or lateral < same.lateral then
                                        same = { at = c.at, heading = c.heading, dist = dist, key = k, lateral = lateral }
                                    end
                                end
                            elseif drift <= TURN_ALIGN and math.abs(bend) <= MAX_TURN
                                    and at_crossing(cur, fwd, c, step) then
                                local o2 = { at = c.at, heading = c.heading, dist = dist, key = k }
                                if bend > 0 and (left == nil or dist < left.dist) then left = o2 end
                                if bend < 0 and (right == nil or dist < right.dist) then right = o2 end
                            end
                        end
                    end
                end
                -- Up to CANDIDATES calls of the title per probe: one probe per tick.
                if coroutine.isyieldable() then Wait(0) end
            end
            -- Soon after a turn: no new turn while the road goes on. Where it does not, the road may
            -- bend on, but two turns together must not turn back.
            if since_turn < TURN_GAP_STEPS * step then
                if same ~= nil then
                    left, right = nil, nil
                else
                    if left and math.abs(turn_of(turn_from, left.heading)) > MAX_TURN then left = nil end
                    if right and math.abs(turn_of(turn_from, right.heading)) > MAX_TURN then right = nil end
                end
            end
            pick = same
            if (left ~= nil or right ~= nil) and (turn ~= "straight" or same == nil) then
                local want_left = turn == "left" or (turn == "alternate" and next_left)
                if turn == "right" then want_left = false end
                local chosen = want_left and (left or right) or (right or left)
                if turn == "alternate" then next_left = chosen ~= left end
                pick = chosen
            end

            if pick ~= nil then break end
        end
        if pick == nil then break end
        if pick ~= same and since_turn >= TURN_GAP_STEPS * step then turn_from = way end
        since_turn = pick == same and since_turn + pick.dist or 0
        way = pick.heading
        travelled = travelled + pick.dist
        cur = pick.at
        seen[pick.key] = true
        nodes[#nodes + 1] = cur
    end

    if #nodes < 2 then return nil, "no road ahead of the start is loaded" end
    local points = {}
    for i, at in ipairs(nodes) do
        local to = nodes[i + 1] or at + (at - nodes[i - 1])
        points[i] = { at = at + up, rot = vector3(pitch, 0, heading_of(at, to)) }
    end
    return points, travelled
end
