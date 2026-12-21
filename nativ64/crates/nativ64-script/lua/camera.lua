-- camera.lua: free camera and camera path for scripts.
--
-- Uses the host functions cam_*, focus_* and player_pos. The host records an undo entry for each
-- change, so a stopped script hands the camera back.
-- All angles are degrees. native_rotation converts them to radians.
-- A call that acts on the host script (create, destroy, render) waits for the next script tick.

local camera = {}

-- The axes of a rotation vector and the order of the three turns, as the title uses them:
-- x = pitch, y = roll, z = heading, rotation order 2.
-- Heading 0 looks along +y. A positive heading turns counter-clockwise seen from above, so
-- heading 90 looks along -x. A positive pitch looks up.
-- heading_sign is +1 for this convention and -1 for the compass direction.
camera.ROTATION = {
    order = 2,
    pitch = "x",
    roll = "y",
    heading = "z",
    heading_sign = 1,
}

-- The camera type name for CREATE_CAM. Pass `type = "NAME"` to camera.create to change it.
camera.TYPE = "DEFAULT_SCRIPTED_CAMERA"

-- Default options. camera.create can override `focus` and `focus_distance`.
camera.defaults = {
    -- The title streams the map around the player. A camera farther away shows unloaded
    -- ground. 100 m is well inside the loaded area (not confirmed for every place).
    focus_distance = 100,
    -- Minimum time between two reads of the player position. A native call in each frame costs
    -- time, and a vehicle at 60 m/s moves only 15 m in 250 ms.
    focus_poll_ms = 250,
    -- The focus follows again after the camera moved this part of focus_distance.
    -- A small move needs no new streaming centre.
    focus_step_ratio = 0.25,
    -- The focus is released when the camera is nearer than this part of focus_distance.
    -- The gap to 1 prevents a flicker of set and clear at the border.
    focus_release_ratio = 0.9,
}

local FOV_MIN, FOV_MAX = 1, 130 -- the range that SET_CAM_FOV accepts
local EPS = 1e-9
local ARC_SAMPLES = 32 -- points per path segment for the length table

local math_ = {}
camera.math = math_

-- Errors ------------------------------------------------------------------------------------

-- Raise an error at the line of the script that called the camera function.
-- `inner` is 1 when a checking helper calls fail: the helper is one more call level.
local function fail(text, inner)
    error(text, 3 + (inner or 0))
end

local function is_vector(v)
    if type(v) ~= "userdata" then return false end
    local ok, x = pcall(function() return v.x end)
    return ok and type(x) == "number"
end

local function finite(n)
    return type(n) == "number" and n == n and n > -1e12 and n < 1e12
end

-- `outer` is the number of helper levels between the camera function and this check.
local function need_vector(v, what, outer)
    if not is_vector(v) or not (finite(v.x) and finite(v.y) and finite(v.z)) then
        fail(what .. " must be a vector3 with finite numbers", 1 + (outer or 0))
    end
    return v
end

local function need_fov(fov, what, outer)
    if not finite(fov) or fov < FOV_MIN or fov > FOV_MAX then
        fail(what .. " must be a number from " .. FOV_MIN .. " to " .. FOV_MAX .. " degrees, got " .. tostring(fov),
            1 + (outer or 0))
    end
    return fov
end

-- Angles -------------------------------------------------------------------------------------

-- Convert a rotation vector from degrees to the radians and axes of the native.
local function native_rotation(deg)
    local r = math.rad
    local axes = camera.ROTATION
    local out = { x = 0, y = 0, z = 0 }
    out[axes.pitch] = r(deg.x)
    out[axes.roll] = r(deg.y)
    out[axes.heading] = r(deg.z)
    return vector3(out.x, out.y, out.z)
end
math_.native_rotation = native_rotation

-- Heading and pitch in degrees that look from `from` to `to`. `keep` is the heading to use
-- when the target is straight above or below. Returns nil when both points are the same.
local function heading_pitch(from, to, keep)
    local dx, dy, dz = to.x - from.x, to.y - from.y, to.z - from.z
    local flat = math.sqrt(dx * dx + dy * dy)
    if flat < EPS and math.abs(dz) < EPS then return nil end
    local heading = keep or 0
    if flat >= EPS then
        heading = camera.ROTATION.heading_sign * math.deg(math.atan(-dx, dy))
    end
    return heading, math.deg(math.atan(dz, flat))
end
math_.heading_pitch = heading_pitch

-- The unit vector that a camera with this heading and pitch (degrees) looks along.
local function forward(heading, pitch)
    local h, p = math.rad(heading), math.rad(pitch)
    local s = camera.ROTATION.heading_sign
    return vector3(-s * math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p))
end
math_.forward = forward

-- The level unit vector to the right of a camera with this heading (degrees).
local function right(heading)
    local h = math.rad(heading)
    local s = camera.ROTATION.heading_sign
    return vector3(math.cos(h), s * math.sin(h), 0)
end
math_.right = right

-- The joaat hash of a name in lower case.
local function joaat(text)
    local h = 0
    for i = 1, #text do
        h = (h + text:lower():byte(i)) & 0xFFFFFFFF
        h = (h + (h << 10)) & 0xFFFFFFFF
        h = h ~ (h >> 6)
    end
    h = (h + (h << 3)) & 0xFFFFFFFF
    h = h ~ (h >> 11)
    h = (h + (h << 15)) & 0xFFFFFFFF
    return h
end
math_.joaat = joaat

-- Spline math on plain tables of numbers (no vector3) -----------------------------------------

-- Tangents (change per unit of knot) for values[i] = {n numbers} at knots[i].
-- limited = false: Catmull-Rom tangents from the two neighbours. Used for positions.
-- limited = true: monotone tangents. The curve never leaves the range of its two points. Used
-- for angles and field of view.
-- The first and last tangent is the slope of the first and last segment: no overshoot.
local function tangents(knots, values, limited)
    local n, dim = #values, #values[1]
    local m = {}
    for i = 1, n do m[i] = {} end
    for d = 1, dim do
        if n == 1 then
            m[1][d] = 0
        else
            local slope = {}
            for i = 1, n - 1 do
                local h = knots[i + 1] - knots[i]
                slope[i] = h > EPS and (values[i + 1][d] - values[i][d]) / h or 0
            end
            m[1][d], m[n][d] = slope[1], slope[n - 1]
            for i = 2, n - 1 do
                local a, b = slope[i - 1], slope[i]
                local h0, h1 = knots[i] - knots[i - 1], knots[i + 1] - knots[i]
                if limited then
                    if a * b <= 0 then
                        m[i][d] = 0
                    else
                        local w1, w2 = 2 * h1 + h0, h1 + 2 * h0
                        m[i][d] = (w1 + w2) / (w1 / a + w2 / b)
                    end
                else
                    local span = h0 + h1
                    m[i][d] = span > EPS and (values[i + 1][d] - values[i - 1][d]) / span or 0
                end
            end
        end
    end
    return m
end

-- The segment i with knots[i] <= q < knots[i+1]. The last segment holds q = last knot.
local function segment(knots, q)
    local n = #knots
    if q >= knots[n] then return n - 1 end
    local lo, hi = 1, n - 1
    while lo < hi do
        local mid = (lo + hi + 1) // 2
        if knots[mid] <= q then lo = mid else hi = mid - 1 end
    end
    return lo
end

-- Value of the cubic Hermite curve at q. Returns a new table.
local function hermite(knots, values, m, q)
    local n, dim = #values, #values[1]
    local out = {}
    if n == 1 or q <= knots[1] then
        for d = 1, dim do out[d] = values[1][d] end
        return out
    end
    if q >= knots[n] then
        for d = 1, dim do out[d] = values[n][d] end
        return out
    end
    local i = segment(knots, q)
    local h = knots[i + 1] - knots[i]
    local u = h > EPS and (q - knots[i]) / h or 0
    local u2, u3 = u * u, u * u * u
    local h00, h10 = 2 * u3 - 3 * u2 + 1, u3 - 2 * u2 + u
    local h01, h11 = -2 * u3 + 3 * u2, u3 - u2
    for d = 1, dim do
        out[d] = h00 * values[i][d] + h10 * h * m[i][d] + h01 * values[i + 1][d] + h11 * h * m[i + 1][d]
    end
    return out
end

local function dist(a, b)
    local s = 0
    for d = 1, #a do s = s + (a[d] - b[d]) ^ 2 end
    return math.sqrt(s)
end

-- A curve through points. `positions` is a list of {x, y, z}. `attrs` is a list of tables of
-- numbers (aim and field of view) or nil. The result has `length` (metres) and
-- `sample(fraction)`. A fraction from 0 to 1 is the part of the length, so a constant step gives
-- a constant speed. A curve of length 0 uses the number of the point instead of the length.
local function build_curve(positions, attrs)
    local n = #positions
    local chord = { 0 }
    for i = 2, n do chord[i] = chord[i - 1] + dist(positions[i - 1], positions[i]) end
    local degenerate = chord[n] < EPS
    if degenerate then
        for i = 1, n do chord[i] = i - 1 end
    end
    local pm = tangents(chord, positions, false)

    -- Length table: the chord parameter q and the curve length s at each sample.
    local qs, ss, at_point = { chord[1] }, { 0 }, { 0 }
    if degenerate then
        for i = 1, n do at_point[i] = chord[i] end
    else
        local prev = positions[1]
        local total = 0
        for i = 1, n - 1 do
            for j = 1, ARC_SAMPLES do
                local q = chord[i] + (chord[i + 1] - chord[i]) * j / ARC_SAMPLES
                local p = hermite(chord, positions, pm, q)
                total = total + dist(prev, p)
                prev = p
                qs[#qs + 1], ss[#ss + 1] = q, total
            end
            at_point[i + 1] = total
        end
    end
    local length = at_point[n]

    local am
    if attrs then am = tangents(at_point, attrs, true) end

    -- The chord parameter for a curve length s: binary search, linear inside one sample.
    local function q_of(s)
        if degenerate then return s end
        local lo, hi = 1, #ss
        while lo < hi do
            local mid = (lo + hi) // 2
            if ss[mid] < s then lo = mid + 1 else hi = mid end
        end
        if lo == 1 then return qs[1] end
        local s0, s1 = ss[lo - 1], ss[lo]
        local t = s1 > s0 and (s - s0) / (s1 - s0) or 0
        return qs[lo - 1] + (qs[lo] - qs[lo - 1]) * t
    end

    local curve = { length = length, points = n }
    -- Position and attributes at fraction f of the length. f = 0 and f = 1 give the first and
    -- the last point exactly.
    function curve.sample(f)
        if f < 0 then f = 0 elseif f > 1 then f = 1 end
        local s = f * length
        local pos = hermite(chord, positions, pm, q_of(s))
        local attr
        if attrs then attr = hermite(at_point, attrs, am, s) end
        return pos, attr
    end
    return curve
end
math_.build_curve = build_curve

-- Easing of the time fraction: "linear" or "smooth" (zero speed at both ends).
local function ease(kind, x)
    if x <= 0 then return 0 end
    if x >= 1 then return 1 end
    if kind == "smooth" then return x * x * (3 - 2 * x) end
    return x
end
math_.ease = ease

-- Streaming focus: the streaming centre follows a camera that is far from the player ----------

local focus = {
    owner = nil,    -- the camera that set the focus, or nil when it is released
    at = nil,       -- the last focus point (vector3)
    player = nil,   -- the last read position of the player
    polled = nil,   -- the game time of that read
}

local function focus_release(cam)
    if focus.owner ~= nil and (cam == nil or focus.owner == cam) then
        focus.owner, focus.at = nil, nil
        focus_clear()
    end
end

local function focus_follow(cam, pos, velocity)
    local o = cam._opts
    if not o.focus then return end
    if focus.owner ~= nil and focus.owner ~= cam then return end
    local now = GetGameTimer()
    if focus.player == nil or now - focus.polled >= o.focus_poll_ms then
        focus.player, focus.polled = player_pos(), now
    end
    local away = #(pos - focus.player)
    if away > o.focus_distance then
        if focus.owner == nil or #(pos - focus.at) >= o.focus_distance * o.focus_step_ratio then
            focus_at(pos, velocity)
            focus.owner, focus.at = cam, pos
        end
    elseif focus.owner == cam and away <= o.focus_distance * o.focus_release_ratio then
        focus_release(cam)
    end
end

-- Camera object -------------------------------------------------------------------------------

local Camera = {}
Camera.__index = Camera
Camera.__tostring = function(c) return "camera(" .. tostring(c._handle) .. ")" end

local shown = nil -- the camera that renders now

local function alive(cam)
    if cam._destroyed then fail("this camera was destroyed") end
end

-- camera.create{ at = vector3, rot = vector3 or look = vector3, fov = degrees,
--                type = "NAME", focus = true|false, focus_distance = metres }
-- Create a hidden camera. `rot` is (pitch, roll, heading) in degrees, see camera.ROTATION.
-- `look` is a point to aim at. `fov` is 1 to 130. `focus = false` turns the streaming focus off.
-- The camera does not render until `show`.
function camera.create(spec)
    if type(spec) ~= "table" then fail("camera.create needs a table: { at = vector3, rot = or look =, fov = }") end
    need_vector(spec.at, "camera.create: at")
    if spec.rot ~= nil and spec.look ~= nil then fail("camera.create: give rot or look, not both") end
    if spec.rot ~= nil then need_vector(spec.rot, "camera.create: rot (degrees)") end
    if spec.look ~= nil then need_vector(spec.look, "camera.create: look") end
    if spec.fov ~= nil then need_fov(spec.fov, "camera.create: fov") end
    local name = spec.type or camera.TYPE
    local hash = joaat(name)
    local ok, handle = pcall(cam_create, hash, false)
    if not ok or type(handle) ~= "number" or handle == -1 then
        fail(string.format("camera.create: camera type \"%s\" (hash %#x) is not valid: %s. Pass type = \"NAME\" of a scripted camera.",
            name, hash, ok and "the native returned -1" or tostring(handle)))
    end
    local opts = { focus = spec.focus ~= false }
    for key, value in pairs(camera.defaults) do opts[key] = value end
    if spec.focus_distance ~= nil then
        if not finite(spec.focus_distance) or spec.focus_distance <= 0 then
            fail("camera.create: focus_distance must be a number of metres greater than 0")
        end
        opts.focus_distance = spec.focus_distance
    end
    local cam = setmetatable({ _handle = handle, _opts = opts, _rot = vector3(0, 0, 0) }, Camera)
    cam:move(spec.at)
    if spec.rot ~= nil then cam:turn(spec.rot) end
    if spec.look ~= nil then cam:look_at(spec.look) end
    if spec.fov ~= nil then cam:fov(spec.fov) end
    return cam
end

-- Camera:move(pos): place the camera and return it. The streaming focus follows a far camera.
function Camera:move(pos)
    alive(self)
    need_vector(pos, "camera:move: position")
    local now = GetGameTimer()
    local velocity = vector3(0, 0, 0)
    if self._mark == nil then
        self._mark = { pos = pos, time = now }
    elseif now > self._mark.time then
        velocity = (pos - self._mark.pos) / ((now - self._mark.time) / 1000)
        self._mark = { pos = pos, time = now }
    end
    self._pos = pos
    cam_coord(self._handle, pos)
    focus_follow(self, pos, velocity)
    return self
end

-- Camera:turn(rot): set the rotation (pitch, roll, heading) in degrees and return the camera.
function Camera:turn(rot)
    alive(self)
    need_vector(rot, "camera:turn: rotation (degrees)")
    self._rot = rot
    cam_rot(self._handle, native_rotation(rot), camera.ROTATION.order)
    return self
end

-- Camera:look_at(point): aim at a point with roll 0 and return the camera.
function Camera:look_at(point)
    alive(self)
    need_vector(point, "camera:look_at: point")
    if self._pos == nil then fail("camera:look_at: the camera has no position") end
    local heading, pitch = heading_pitch(self._pos, point, self._rot.z)
    if heading == nil then return self end -- the point is the camera: keep the rotation
    return self:turn(vector3(pitch, 0, heading))
end

-- Camera:fov([degrees]): set the field of view (1 to 130) and return the camera.
-- Without a value, return the last set value.
function Camera:fov(deg)
    alive(self)
    if deg == nil then return self._fov end
    need_fov(deg, "camera:fov")
    if deg ~= self._fov then
        self._fov = deg
        cam_fov(self._handle, deg)
    end
    return self
end

-- Camera:position(): the last position (vector3).
function Camera:position() return self._pos end
-- Camera:rotation(): the last rotation (pitch, roll, heading) in degrees.
function Camera:rotation() return self._rot end
-- Camera:is_shown(): true while this camera renders.
function Camera:is_shown() return shown == self end
-- Camera:is_destroyed(): true after destroy.
function Camera:is_destroyed() return self._destroyed == true end

-- Camera:show([ease_ms]): render this camera. `ease_ms` is the blend time from the game camera
-- (default 0).
function Camera:show(ease_ms)
    alive(self)
    ease_ms = ease_ms or 0
    if not finite(ease_ms) or ease_ms < 0 then fail("camera:show: ease_ms must be 0 or more") end
    if shown == self then return self end
    if shown ~= nil then cam_active(shown._handle, false) end
    cam_active(self._handle, true)
    cam_render(true, ease_ms)
    shown = self
    return self
end

-- Camera:hide([ease_ms]): hand the view back to the game camera and release the streaming
-- focus. `ease_ms` is the blend time (default 0).
function Camera:hide(ease_ms)
    alive(self)
    ease_ms = ease_ms or 0
    if not finite(ease_ms) or ease_ms < 0 then fail("camera:hide: ease_ms must be 0 or more") end
    if shown == self then
        cam_render(false, ease_ms)
        cam_active(self._handle, false)
        shown = nil
    end
    focus_release(self)
    return self
end

-- Camera:destroy(): remove the camera. A shown camera is hidden first.
function Camera:destroy()
    if self._destroyed then return end
    if shown == self then self:hide(0) end
    focus_release(self)
    cam_destroy(self._handle, false)
    self._destroyed = true
end

-- Path ----------------------------------------------------------------------------------------

local Path = {}
Path.__index = Path

local function triple(v) return { v.x, v.y, v.z } end

-- Remove jumps of 360 degrees, so that a rotation takes the short way between two points.
local function unwrap_angles(attrs)
    for i = 2, #attrs do
        for d = 1, 3 do
            while attrs[i][d] - attrs[i - 1][d] > 180 do attrs[i][d] = attrs[i][d] - 360 end
            while attrs[i][d] - attrs[i - 1][d] < -180 do attrs[i][d] = attrs[i][d] + 360 end
        end
    end
end

-- Give each point a field of view (field 4). A point without a value takes the value of the
-- point before it. The points before the first value take that value. Without any value, all are 0.
local function fill_fov(attrs, any_fov)
    local last
    if any_fov then
        for i = #attrs, 1, -1 do if attrs[i][4] ~= nil then last = attrs[i][4] end end
    end
    for i = 1, #attrs do
        if attrs[i][4] == nil then attrs[i][4] = last or 0 end
        last = attrs[i][4]
    end
end

-- Check one point of camera.path. Return the aim key of the point: "look" or "rot".
local function check_point(p, i, mode)
    local where = "camera.path: point " .. i
    if type(p) ~= "table" then fail(where .. " must be a table", 1) end
    need_vector(p.at, where .. ": at", 1)
    if p.look ~= nil and p.rot ~= nil then fail(where .. ": give look or rot, not both", 1) end
    local this = p.look ~= nil and "look" or p.rot ~= nil and "rot" or nil
    if this == nil then fail(where .. ": needs look or rot", 1) end
    if mode ~= nil and mode ~= this then
        fail(where .. ": uses " .. this .. ", but point 1 uses " .. mode .. ". Use one kind in all points.", 1)
    end
    need_vector(p[this], where .. ": " .. this, 1)
    if p.fov ~= nil then need_fov(p.fov, where .. ": fov", 1) end
    return this
end

-- camera.path{ { at = vector3, look = vector3 or rot = vector3, fov = degrees }, ... }
-- Build a smooth path through at least two points. Every point has `look`, or every point has
-- `rot`. `fov` is optional. A point without fov keeps the value of the point before it.
function camera.path(points)
    if type(points) ~= "table" or #points < 2 then
        fail("camera.path needs a list of at least 2 points, each { at = , look = or rot = , fov = }")
    end
    local mode
    local positions, attrs, any_fov = {}, {}, false
    for i, p in ipairs(points) do
        mode = check_point(p, i, mode)
        any_fov = any_fov or p.fov ~= nil
        positions[i] = triple(p.at)
        attrs[i] = triple(p[mode])
        attrs[i][4] = p.fov
    end
    if mode == "rot" then unwrap_angles(attrs) end
    fill_fov(attrs, any_fov)
    local path = setmetatable({ _mode = mode, _fov = any_fov }, Path)
    path._curve = math_.build_curve(positions, attrs)
    return path
end

-- Path:length(): the length of the curve in metres.
function Path:length() return self._curve.length end

-- Path:sample(fraction): the pose at a fraction from 0 to 1 of the length, as a table
-- { at = vector3, look = vector3 or rot = vector3, fov = number or nil }.
function Path:sample(fraction)
    local pos, attr = self._curve.sample(fraction)
    local out = { at = vector3(pos[1], pos[2], pos[3]) }
    out[self._mode] = vector3(attr[1], attr[2], attr[3])
    if self._fov then out.fov = attr[4] end
    return out
end

local Run = {}
Run.__index = Run
-- Run:stop(): end the playback at the next frame.
function Run:stop() self._stopped = true end
-- Run:is_playing(): true until the playback has ended.
function Run:is_playing() return not self._done end
-- Run:wait(): wait in the calling thread until the path has ended.
function Run:wait() while not self._done do Wait(0) end end

-- Check the options of Path:play and return the easing and the camera (nil for an own camera).
local function play_options(o)
    if not finite(o.seconds) or o.seconds <= 0 then
        fail("Path:play: seconds must be a number greater than 0, got " .. tostring(o.seconds), 1)
    end
    local easing = o.easing or "linear"
    if easing ~= "linear" and easing ~= "smooth" then
        fail("Path:play: easing must be \"linear\" or \"smooth\", got " .. tostring(easing), 1)
    end
    if o.camera ~= nil and getmetatable(o.camera) ~= Camera then
        fail("Path:play: camera must come from camera.create", 1)
    end
    return easing, o.camera
end

-- Put the camera on the pose of the path at a fraction of its length.
local function apply_pose(cam, path, fraction)
    local s = path:sample(fraction)
    cam:move(s.at)
    if s.look then cam:look_at(s.look) else cam:turn(s.rot) end
    if s.fov then cam:fov(s.fov) end
end

-- Path:play{ seconds, easing, camera, ease_ms, wait }
-- Play the path on a camera.
--   seconds   how long the path takes in game time (required)
--   easing    "linear" (constant speed, default) or "smooth" (slow start and end)
--   camera    a camera from camera.create. Without it, the path makes a camera, shows it
--             and, at the end, hides and destroys it.
--   ease_ms   blend time of the show and hide of that own camera (default 0)
--   wait      true (default): wait in the calling thread until the end.
--             false: play in a new thread and return at once.
-- Returns a run with stop(), is_playing() and wait().
-- The position follows the game time since the start. A missed frame skips along the path and
-- a pause of the game time stops the camera. Neither causes a jump.
-- The path moves the camera only in a script tick. A frame has no tick when no script of the title
-- calls the native that the tick uses. In such a frame the camera keeps its last pose.
function Path:play(o)
    o = o or {}
    local easing, cam = play_options(o)
    if cam ~= nil then alive(cam) end
    local ease_ms = o.ease_ms or 0
    local run = setmetatable({}, Run)

    local function body()
        local own = cam == nil
        local c = cam
        if own then
            local first = self:sample(0)
            c = camera.create{ at = first.at, rot = first.rot, look = first.look, fov = first.fov }
        end
        if not c:is_shown() then c:show(ease_ms) end
        local start = GetGameTimer()
        while not run._stopped do
            local elapsed = (GetGameTimer() - start) / 1000
            if elapsed >= o.seconds then
                apply_pose(c, self, 1)
                break
            end
            apply_pose(c, self, ease(easing, elapsed / o.seconds))
            Wait(0)
        end
        if own then
            c:hide(ease_ms)
            c:destroy()
        end
        run._done = true
    end

    if o.wait ~= false then body() else CreateThread(body) end
    return run
end

-- Saved camera points ------------------------------------------------------------------------

-- The values of one point from camera_points: the number, the position, the rotation and the
-- field of view.
local POINT_VALUES = 4

-- The write of the file waits for the disk, and the time limit does not count that wait: one
-- write per tick.
local function after_write()
    if coroutine.isyieldable() then Wait(0) end
end

-- camera.save_point(cam): append the position, rotation and field of view of `cam` to the file
-- camera-points.ini beside the bookmarks of the game. Return the number of the point. The end
-- of the script does not remove it.
function camera.save_point(cam)
    if getmetatable(cam) ~= Camera then fail("camera.save_point needs a camera from camera.create") end
    alive(cam)
    if cam._pos == nil then fail("camera.save_point: the camera has no position") end
    local id = camera_point_save(cam._pos, cam._rot, cam._fov)
    after_write()
    return id
end

-- camera.points(): the saved points as a list of { id =, at = vector3, rot = vector3, fov = }.
-- `rot` is (pitch, roll, heading) in degrees. `fov` is in degrees, or nil. The list fits
-- camera.path: camera.path(camera.points()):play{ seconds = 20 }.
function camera.points()
    local values = table.pack(camera_points())
    local list = {}
    for i = 1, values.n, POINT_VALUES do
        list[#list + 1] = { id = values[i], at = values[i + 1], rot = values[i + 2], fov = values[i + 3] }
    end
    return list
end

-- camera.remove_point(id): remove the saved point with this number.
function camera.remove_point(id)
    if math.type(id) ~= "integer" then fail("camera.remove_point needs the number of a point") end
    camera_point_remove(id)
    after_write()
end

_G.camera = camera
