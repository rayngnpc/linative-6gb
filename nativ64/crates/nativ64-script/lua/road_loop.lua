-- road_loop.lua: closed drives along the roads.
--
-- road.loop finds a loop around a block in the road network. road.lap turns a loop into a drive
-- with a speed and a view for each moment. Both only read: there is no undo entry.

-- road.loop: defaults. The options of road.loop override them.
road.loop_defaults = {
    radius = 300,     -- metres around the place in which the search reads the road nodes
    min_length = 350, -- metres of road of the loop
    max_length = 1500,
    min_turns = 4,
}

-- road.lap: defaults. The options of road.lap override them.
road.lap_defaults = {
    speed = 16,       -- m/s on a straight
    accel = 3,        -- m/s2 to speed up and to brake
    side_accel = 4,   -- m/s2 in a corner: it sets the speed there
    height = 3,       -- metres above the road
    pitch = -5,       -- degrees: the camera looks a little down at the road
    look_ahead = 1,   -- the view turns into a corner this many seconds before the camera
    sweep = 35,       -- degrees that the view sweeps to each side
    sweeps = 2,       -- sweeps to both sides per lap
    turn_seconds = 10, -- duration of one full turn of the view on the straightest part; 0: no turn
}

-- The search reads the nodes at the points of a square grid.
local PROBE_M = 25          -- distance between two grid points
local PROBE_NODES = 8       -- nodes read at each grid point at most
local START_M = 60          -- a walk starts at each node this near to the place
local CELL_M = 25           -- cell size of the node lookup

-- The next node of a lane.
local LANE_BEND_DEG = 35    -- its heading is within this angle
local LANE_MOVE_DEG = 30    -- the move to it is within this angle of both headings
local LANE_NEAR_M = 25      -- the search looks this far first
local LANE_GAP_M = 70       -- the largest gap in a lane, for example a crossing
local LANE_MIN_M = 2        -- a nearer node is the same point
local LANE_SIDE_WEIGHT = 3  -- metres of distance that one metre to the side of the lane costs

-- A turn at a crossing.
local CORNER_MIN_DEG = 50   -- it changes the heading by this much or more
local CORNER_MAX_DEG = 135  -- a larger change goes back
local CORNER_REACH_M = 35   -- the two lanes cross at most this far from both nodes
local CORNER_SLACK_M = 2    -- the crossing point may be this far behind a node
local CORNER_POINT_M = 3    -- a crossing point this far from both nodes becomes a loop point
local CORNER_GAP_M = 40     -- the lane after a turn until the next turn: no slip lanes

local CLIMB = 0.25          -- a node with more height change per metre is on another level
local LEVEL_M = 1           -- height difference that is always the same level

-- The choice between loops.
local GAP_STEP_M = 20       -- loops this close in distance to the place count as equal
local TURN_MIN_DEG = 60     -- a change of direction of this much within TURN_SPAN_M is a turn
local TURN_SPAN_M = 40
local TURN_PROBE_M = 5      -- distance between two checks for a turn

-- The lap.
local SAMPLE_M = 1          -- distance between two samples of the road line
local CORNER_SMOOTH_M = 5   -- the road line is smoothed over this distance: round corners
local LOOK_SMOOTH_SECONDS = 0.7 -- the view direction is smoothed over this time
local STEPS_PER_SECOND = 10 -- entries of the lap table; a cubic curve joins them

-- The work is spread over the ticks. One unit is the check of one node; the other values are the
-- cost of one step in this unit.
local WORK_PER_TICK = 1000
local WORK_ROAD_CALL = 40
local WORK_CURVE_SAMPLE = 20
local WORK_POSITION = 10
local WORK_WEIGHT = 5
local WORK_LAP_ENTRY = 40

local heading_of, turn_of, flat_distance = road.math.heading, road.math.turn, road.math.distance
local ORIGIN = vector3(0, 0, 0)

local work = 0
local function busy(units)
    work = work + units
    if work >= WORK_PER_TICK then
        work = 0
        if coroutine.isyieldable() then Wait(0) end
    end
end

-- The options over the defaults. Each value is a number from 0.
local function options_of(who, o, defaults)
    local out = {}
    for name, default in pairs(defaults) do
        local v = o[name]
        if v == nil then v = default end
        if type(v) ~= "number" or v ~= v or v == math.huge or (v < 0 and name ~= "pitch") then
            error(("%s: %s must be a number from 0"):format(who, name), 3)
        end
        out[name] = v
    end
    return out
end

-- Tracks ------------------------------------------------------------------------------------------
-- A track is a closed line: { at = positions, s = distance along the line at each, length = }.

local function track_of(list)
    local s, length = {}, 0
    for i, at in ipairs(list) do
        s[i] = length
        length = length + #(list[i % #list + 1] - at)
        busy(WORK_POSITION)
    end
    return { at = list, s = s, length = length }
end

-- The position at distance s along a track.
local function position(track, s)
    s = s % track.length
    local lo, hi = 1, #track.at
    while lo < hi do
        local mid = (lo + hi + 1) // 2
        if track.s[mid] <= s then lo = mid else hi = mid - 1 end
    end
    local a, b = track.at[lo], track.at[lo % #track.at + 1]
    local gap = (track.s[lo + 1] or track.length) - track.s[lo]
    busy(WORK_POSITION)
    if gap <= 0 then return a end
    return a + (b - a) * ((s - track.s[lo]) / gap)
end

-- The road network ----------------------------------------------------------------------------------
-- A node's heading is the direction of travel of its lane, and each direction of a road has its own
-- line of nodes. The search drives along these lines and turns to the same side at each crossing.
-- Around a block, this comes back to a node that it passed: a closed loop.

local function read_nodes(centre, radius)
    local nodes, seen = {}, {}
    local n = radius // PROBE_M
    for i = -n, n do
        for j = -n, n do
            local at = vector3(centre.x + i * PROBE_M, centre.y + j * PROBE_M, centre.z)
            for k = 1, PROBE_NODES do
                busy(WORK_ROAD_CALL)
                local c = road.node(at, k)
                -- A node farther away is found from the grid point nearest to it.
                if c == nil or flat_distance(at, c.at) > PROBE_M then break end
                local key = road.math.key(c.at)
                if not seen[key] then
                    seen[key] = true
                    nodes[#nodes + 1] = { at = c.at, heading = c.heading, corner = {} }
                end
            end
        end
    end
    return nodes
end

-- near(at, reach, visit) calls visit for each node in the square cells within reach of at.
local function node_lookup(nodes)
    local cells = {}
    local function cell(v) return math.floor(v / CELL_M) end
    for _, p in ipairs(nodes) do
        local cx, cy = cell(p.at.x), cell(p.at.y)
        cells[cx] = cells[cx] or {}
        cells[cx][cy] = cells[cx][cy] or {}
        table.insert(cells[cx][cy], p)
    end
    return function(at, reach, visit)
        local cx, cy, r = cell(at.x), cell(at.y), math.ceil(reach / CELL_M)
        for i = cx - r, cx + r do
            for j = cy - r, cy + r do
                local nodes_here = cells[i] and cells[i][j] or {}
                for _, p in ipairs(nodes_here) do visit(p) end
                busy(#nodes_here)
            end
        end
    end
end

-- A bridge or an underpass is not a crossing.
local function same_level(a, b, distance)
    return math.abs(b.at.z - a.at.z) <= CLIMB * distance + LEVEL_M
end

-- The next node of the lane of a: ahead, with about the same heading, nearest to the line of the
-- lane. The result is kept in a.lane (false: none).
local function lane_next(near, a)
    if a.lane ~= nil then return a.lane or nil end
    local f = camera.math.forward(a.heading, 0)
    local best, score
    for _, reach in ipairs({ LANE_NEAR_M, LANE_GAP_M }) do
        near(a.at, reach, function(b)
            if b == a or math.abs(turn_of(a.heading, b.heading)) >= LANE_BEND_DEG then return end
            local d = flat_distance(a.at, b.at)
            if d < LANE_MIN_M or d > reach or not same_level(a, b, d) then return end
            local move = heading_of(a.at, b.at)
            if math.abs(turn_of(a.heading, move)) > LANE_MOVE_DEG
                    or math.abs(turn_of(move, b.heading)) > LANE_MOVE_DEG then
                return
            end
            local side = math.abs((b.at.x - a.at.x) * f.y - (b.at.y - a.at.y) * f.x)
            local s = d + LANE_SIDE_WEIGHT * side
            if score == nil or s < score then best, score = b, s end
        end)
        if best then break end
    end
    a.lane = best or false
    return best
end

-- The turn at a crossing from node a into a lane that leads away to `side` (1 left, -1 right), as
-- { node =, ahead =, behind = }: the two lanes cross `ahead` metres after a and `behind` metres
-- before the node. The result is kept in a.corner[side] (false: none).
local function corner_next(near, a, side)
    if a.corner[side] ~= nil then return a.corner[side] or nil end
    local f = camera.math.forward(a.heading, 0)
    -- The lanes cross before the next node of the lane: the turn does not cut through a block.
    local limit = CORNER_REACH_M
    local nxt = lane_next(near, a)
    if nxt then limit = math.min(limit, (nxt.at.x - a.at.x) * f.x + (nxt.at.y - a.at.y) * f.y) end
    local best, score
    near(a.at, 2 * CORNER_REACH_M, function(b)
        local bend = turn_of(a.heading, b.heading) * side
        if bend < CORNER_MIN_DEG or bend > CORNER_MAX_DEG then return end
        local d = flat_distance(a.at, b.at)
        if d > 2 * CORNER_REACH_M or not same_level(a, b, d) then return end
        -- b = a + f * ahead + g * behind, solved for ahead and behind.
        local g = camera.math.forward(b.heading, 0)
        local dx, dy = b.at.x - a.at.x, b.at.y - a.at.y
        local det = f.x * g.y - f.y * g.x
        local ahead = (dx * g.y - dy * g.x) / det
        local behind = (f.x * dy - f.y * dx) / det
        if ahead < -CORNER_SLACK_M or ahead > limit then return end
        if behind < -CORNER_SLACK_M or behind > CORNER_REACH_M then return end
        if score == nil or ahead + behind < score then
            best, score = { node = b, ahead = ahead, behind = behind }, ahead + behind
        end
    end)
    a.corner[side] = best or false
    return best
end

-- Drive from start and turn to `side` at each crossing until the way comes back to a node that it
-- passed. Returns the loop as a list of positions, or nil at a dead end or after max_length.
-- Marks each node of the way in `passed`.
local function walk(near, start, side, max_length, passed)
    local way, index = {}, {}
    local cur, length, since_turn = start, 0, math.huge
    while index[cur] == nil do
        way[#way + 1] = cur.at
        index[cur] = #way
        passed[cur] = true
        local corner = since_turn >= CORNER_GAP_M and corner_next(near, cur, side) or nil
        local nxt
        if corner then
            nxt, since_turn = corner.node, 0
            if corner.ahead >= CORNER_POINT_M and corner.behind >= CORNER_POINT_M then
                local f = camera.math.forward(cur.heading, 0)
                way[#way + 1] = vector3(cur.at.x + f.x * corner.ahead, cur.at.y + f.y * corner.ahead,
                    (cur.at.z + nxt.at.z) / 2)
            end
        else
            nxt = lane_next(near, cur)
            if nxt == nil then return nil end
            since_turn = since_turn + flat_distance(cur.at, nxt.at)
        end
        length = length + flat_distance(cur.at, nxt.at)
        -- The way into the loop counts too, so the limit is twice the length of a loop.
        if length > 2 * max_length then return nil end
        cur = nxt
    end
    return table.move(way, index[cur], #way, 1, {})
end

-- The number of turns of a track: corners at crossings and tight bends.
local function turns_of(track)
    local function direction(s) return heading_of(position(track, s), position(track, s + TURN_PROBE_M)) end
    local n = math.max(1, math.floor(track.length / TURN_PROBE_M))
    local bent = {}
    for i = 1, n do
        local s = (i - 1) * track.length / n
        local change = turn_of(direction(s - TURN_SPAN_M / 2), direction(s + TURN_SPAN_M / 2))
        bent[i] = math.abs(change) >= TURN_MIN_DEG
    end
    local turns = 0
    for i = 1, n do
        if bent[i] and not bent[(i - 2) % n + 1] then turns = turns + 1 end
    end
    return turns
end

-- road.loop{ at = vector3, radius =, min_length =, max_length =, min_turns = }
-- A closed loop around a block near `at`, in the drive direction of the lanes: a list of vector3
-- on the road. The loop nearest to `at` wins, then the shortest. The same place gives the same
-- loop. The title knows only the roads near the player: move the player there first. Call it in a
-- script or a thread, because it takes several seconds.
-- Returns the points and the metres of road, or nil and the reason.
function road.loop(o)
    if type(o) ~= "table" or type(o.at) ~= "userdata" then
        error("road.loop needs a table: { at = vector3, ... }", 2)
    end
    local d = options_of("road.loop", o, road.loop_defaults)
    local nodes = read_nodes(o.at, d.radius)
    if #nodes == 0 then return nil, "no road node is loaded near this place" end
    local near = node_lookup(nodes)
    local best
    for _, side in ipairs({ -1, 1 }) do -- right first: a right turn does not cross the other lanes
        local passed = {}
        for _, start in ipairs(nodes) do
            -- A start on an earlier way gives the same way again.
            if not passed[start] and flat_distance(start.at, o.at) <= START_M then
                local points = walk(near, start, side, d.max_length, passed)
                local track = points and track_of(points)
                if track and track.length >= d.min_length and track.length <= d.max_length
                        and turns_of(track) >= d.min_turns then
                    local gap = math.huge
                    for _, at in ipairs(points) do gap = math.min(gap, flat_distance(at, o.at)) end
                    gap = gap // GAP_STEP_M
                    if best == nil or gap < best.gap or (gap == best.gap and track.length < best.length) then
                        best = { points = points, length = track.length, gap = gap }
                    end
                end
            end
        end
    end
    if best == nil then return nil, "no loop of this length around a block near this place" end
    return best.points, best.length
end

-- The lap -----------------------------------------------------------------------------------------

-- A centripetal Catmull-Rom curve from p1 to p2: no loops and no cusps at short segments.
local function catmull(p0, p1, p2, p3, f)
    local function knot(t, a, b) return t + math.sqrt(math.max(#(b - a), 1e-3)) end
    local t0 = 0
    local t1 = knot(t0, p0, p1)
    local t2 = knot(t1, p1, p2)
    local t3 = knot(t2, p2, p3)
    local t = t1 + (t2 - t1) * f
    local function mix(a, b, from, to) return a * ((to - t) / (to - from)) + b * ((t - from) / (to - from)) end
    local a1, a2, a3 = mix(p0, p1, t0, t1), mix(p1, p2, t1, t2), mix(p2, p3, t2, t3)
    return mix(mix(a1, a2, t0, t2), mix(a2, a3, t1, t3), t1, t2)
end

-- A smooth closed curve through the points, sampled every SAMPLE_M or so.
local function curve_through(points)
    local n, list = #points, {}
    local function at(i) return points[(i - 1) % n + 1] end
    for i = 1, n do
        local samples = math.max(1, math.ceil(#(at(i + 1) - at(i)) / SAMPLE_M))
        for j = 0, samples - 1 do
            list[#list + 1] = catmull(at(i - 1), at(i), at(i + 1), at(i + 2), j / samples)
            busy(WORK_CURVE_SAMPLE)
        end
    end
    return list
end

-- A closed list with each value replaced by the Gaussian mean of its neighbours. `round` is what
-- one round adds to the value, `sigma` the width in entries.
local function smoothed(list, sigma, round)
    local n, reach = #list, math.ceil(3 * sigma)
    local weights, total = {}, 0
    for k = -reach, reach do
        weights[k] = math.exp(-0.5 * (k / sigma) ^ 2)
        total = total + weights[k]
    end
    local out = {}
    for i = 1, n do
        local sum = list[i] * 0
        for k = -reach, reach do
            local j = i - 1 + k
            sum = sum + (list[j % n + 1] + round * (j // n)) * weights[k]
        end
        out[i] = sum * (1 / total)
        busy(WORK_WEIGHT * (2 * reach + 1))
    end
    return out
end

-- The value of a closed list at the entry number q (0 is the first), on a cubic curve.
local function at_entry(list, q, round)
    local n, i = #list, math.floor(q)
    local f = q - i
    local function v(k) return list[(i + k) % n + 1] + round * ((i + k) // n) end
    local a, b, c, d = v(-1), v(0), v(1), v(2)
    return b + ((c - a) + ((a * 2 - b * 5 + c * 4 - d) + (b * 3 - a - c * 3 + d) * f) * f) * (0.5 * f)
end

-- The angles of a closed list without jumps, and what one round adds.
local function unwrapped(angles)
    local out = { angles[1] }
    for i = 2, #angles do out[i] = out[i - 1] + turn_of(out[i - 1], angles[i]) end
    return out, out[#out] + turn_of(out[#out], angles[1]) - out[1]
end

-- The speed at each point of a closed line: the corner sets it, then braking and speeding up.
-- `step` is the distance to the next point and `heading` the direction to it.
local function speeds_of(step, heading, d)
    local n, speed = #step, {}
    for i = 1, n do
        local bend = math.rad(math.abs(turn_of(heading[(i - 2) % n + 1], heading[i]))) / step[i]
        speed[i] = math.min(d.speed, math.sqrt(d.side_accel / math.max(bend, 1e-6)))
    end
    for _ = 1, 2 do -- two rounds: the limits also pass the start of the lap
        for i = 1, n do
            local j = i % n + 1
            speed[j] = math.min(speed[j], math.sqrt(speed[i] ^ 2 + 2 * d.accel * step[i]))
        end
        for i = n, 1, -1 do
            speed[i] = math.min(speed[i], math.sqrt(speed[i % n + 1] ^ 2 + 2 * d.accel * step[i]))
        end
        busy(WORK_PER_TICK)
    end
    return speed
end

-- The first entry of the `span` entries in which the heading changes least.
local function straightest(heading, span)
    local from, least = 0, math.huge
    for k = 0, #heading - 1 - span do
        local turned = 0
        for j = k + 1, k + span do
            turned = turned + math.abs(heading[math.min(j + 1, #heading)] - heading[j])
        end
        if turned < least then from, least = k, turned end
        busy(span)
    end
    return from
end

-- The view at each entry: along the road, with the sweeps and one full turn. Returns the headings
-- and what one lap adds.
local function view_of(heading, round, rate, d)
    local n, view = #heading, {}
    local span = math.min(math.floor(d.turn_seconds * rate), n - 1)
    local from = span > 0 and straightest(heading, span) or 0
    local full = span > 0 and (round < 0 and -360 or 360) or 0
    for i = 1, n do
        local f = span > 0 and math.max(0, math.min(1, (i - 1 - from) / span)) or 0
        view[i] = at_entry(heading, i - 1 + d.look_ahead * rate, round)
            + d.sweep * math.sin(2 * math.pi * d.sweeps * (i - 1) / n)
            - full * f * f * (3 - 2 * f)
    end
    return view, round - full
end

local Lap = {}
Lap.__index = Lap

-- road.lap(points [, options]): a drive around the closed loop `points`, for example of road.loop.
-- It slows down before a corner and speeds up after it. The view follows the road, sweeps to both
-- sides and turns once around on the straightest part. Call it in a script or a thread, because it
-- takes several ticks. Options, with the defaults in road.lap_defaults: speed and accel and
-- side_accel (m/s, m/s2), height (metres above the road), pitch and sweep (degrees), sweeps (per
-- lap), look_ahead and turn_seconds (seconds).
-- Returns a lap with the fields `seconds` and `length` (metres) and the method pose.
function road.lap(points, options)
    if type(points) ~= "table" or #points < 3 then error("road.lap needs a list of 3 points or more", 2) end
    local d = options_of("road.lap", options or {}, road.lap_defaults)
    if d.speed == 0 or d.accel == 0 or d.side_accel == 0 then
        error("road.lap: speed, accel and side_accel must be above 0", 2)
    end

    -- The road line in equal steps.
    local track = track_of(curve_through(points))
    local n, line = math.max(3, math.floor(track.length / SAMPLE_M)), {}
    for i = 1, n do line[i] = position(track, (i - 1) * track.length / n) end
    line = smoothed(line, CORNER_SMOOTH_M / SAMPLE_M, ORIGIN)
    local step, heading, length = {}, {}, 0
    for i = 1, n do
        local nxt = line[i % n + 1]
        step[i], heading[i] = #(nxt - line[i]), heading_of(line[i], nxt)
        length = length + step[i]
        busy(WORK_POSITION)
    end
    local speed = speeds_of(step, heading, d)
    local time = { 0 }
    for i = 1, n do time[i + 1] = time[i] + 2 * step[i] / (speed[i] + speed[i % n + 1]) end

    -- The same lap in equal steps of time.
    local seconds = time[n + 1]
    local count = math.max(3, math.floor(seconds * STEPS_PER_SECOND))
    local rate = count / seconds
    local round
    heading, round = unwrapped(heading)
    local at, ahead, i = {}, {}, 1
    for k = 1, count do
        local t = (k - 1) / rate
        while time[i + 1] <= t do i = i + 1 end
        local q = i - 1 + (t - time[i]) / (time[i + 1] - time[i])
        at[k], ahead[k] = at_entry(line, q, ORIGIN), at_entry(heading, q, round)
        busy(WORK_LAP_ENTRY)
    end
    ahead = smoothed(ahead, LOOK_SMOOTH_SECONDS * rate, round)
    local view, view_round = view_of(ahead, round, rate, d)
    return setmetatable({
        seconds = seconds,
        length = length,
        _at = smoothed(at, 1, ORIGIN),
        _view = view,
        _view_round = view_round,
        _up = vector3(0, 0, d.height),
        _pitch = d.pitch,
    }, Lap)
end

-- Lap:pose(seconds): the position and the rotation of the camera at this time of the drive, for
-- Camera:move and Camera:turn. The drive starts again after each lap, without a jump.
function Lap:pose(seconds)
    local q = seconds / self.seconds * #self._at
    return at_entry(self._at, q, ORIGIN) + self._up,
        vector3(self._pitch, 0, at_entry(self._view, q, self._view_round) % 360)
end
