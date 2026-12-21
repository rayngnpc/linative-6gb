-- The freeroam camera: a free camera that you fly with the keyboard and mouse or with a pad.
-- It saves camera points for camera.path. Start it with the row "Freeroam camera" of the Cheats
-- page, or with:
--   nativ64-launcher --script-start free_camera.lua [--script-arg point=3]
-- With the start value `point`, the camera starts at that saved point. Play the saved points
-- with play_points.lua.
--
-- Keyboard and mouse (click into the window first, so that it captures the mouse):
--   W / S forward and back along the view, A / D to the side, Space up, left Ctrl down,
--   mouse look, left Shift faster, Q / E or the mouse wheel field of view,
--   F save a point, Backspace remove the last point of this run,
--   G put the player on the ground below the camera, Esc or X end.
-- Pad:
--   left stick move, right stick look, RT up, LT down, LB slower, RB faster,
--   d-pad up / down field of view, A save a point, B end,
--   Y put the player on the ground below the camera.
--
-- The player stays frozen while the script runs. At the end the engine hands the view back,
-- and the input back and frees the player. The player stays where G or Y put it.

local MOVE_SPEED = 8           -- metres per second, forward, back and to the side
local CLIMB_SPEED = 5          -- metres per second, up and down
local FAST_FACTOR = 4          -- speed factor with left Shift or RB
local SLOW_FACTOR = 0.25       -- speed factor with LB
local MOUSE_TURN = 0.08        -- degrees per mouse count
local STICK_TURN = 120         -- degrees per second at full right stick
local STICK_DEADZONE = 0.15    -- stick values below this count as 0
local PITCH_LIMIT = 85         -- degrees up and down, short of straight up and down
local FOV_START = 50           -- degrees
local FOV_MIN, FOV_MAX = 10, 110 -- degrees
local FOV_SPEED = 30           -- degrees per second with Q / E or the d-pad
local FOV_PER_NOTCH = 2        -- degrees per mouse wheel notch
local START_BEHIND = 4         -- metres behind the player at the start
local START_UP = 1.5           -- metres above the player at the start
local STAND_UP = 1             -- metres above the ground for the player after G or Y
local CONTROLS_SECONDS = 8     -- how long the controls stay on the screen at the start

-- The controls, as the loop below reads them. At the start the screen shows the block of the
-- device that the player used last, or both blocks when the game does not know it yet.
local KEYS_CONTROLS = table.concat({
    "Freeroam camera: keyboard and mouse",
    "W / S  forward, back     A / D  left, right",
    "Space  up     Left Ctrl  down     Mouse  look",
    "Left Shift  faster     Q / E or mouse wheel  field of view",
    "F  save a point     Backspace  remove the last point",
    "G  player to the ground below     Esc or X  end",
}, "\n")
local PAD_CONTROLS = table.concat({
    "Freeroam camera: pad",
    "Left stick  move     Right stick  look",
    "RT  up     LT  down     LB  slower     RB  faster",
    "D-pad up / down  field of view",
    "A  save a point     Y  player to the ground below     B  end",
}, "\n")

-- -1 for a negative value or an inverted axis, else 1.
local function sign(negative)
    return negative and -1 or 1
end

-- A stick value with the deadzone removed, scaled back to -1 to 1.
local function stick(v)
    if math.abs(v) < STICK_DEADZONE then return 0 end
    return sign(v < 0) * (math.abs(v) - STICK_DEADZONE) / (1 - STICK_DEADZONE)
end

-- 1 while the key is held, else 0.
local function key(name)
    return input.down(name) and 1 or 0
end

local function clamp(v, low, high)
    return math.max(low, math.min(high, v))
end

-- Start just behind the player, at the player's heading, or at the saved point args.point.
local heading = player.heading()
local pitch = 0
local fov = FOV_START
local pos = player.position() - camera.math.forward(heading, 0) * START_BEHIND + vector3(0, 0, START_UP)
if args.point then
    local found = false
    for _, p in ipairs(camera.points()) do
        if p.id == args.point then
            pos, pitch, heading, fov, found = p.at, p.rot.x, p.rot.z, p.fov or FOV_START, true
        end
    end
    if not found then error(("there is no saved point %s"):format(tostring(args.point))) end
end

-- The look directions follow the settings of the title.
local inverted = input.inverted()
local stick_x, stick_y = sign(inverted.stick.x), sign(inverted.stick.y)
local mouse_x, mouse_y = sign(inverted.mouse.x), sign(inverted.mouse.y)

local cam = camera.create{ at = pos, rot = vector3(pitch, 0, heading), fov = fov }
cam:show()
player.freeze(true)
input.grab(true)

local saved = {} -- the numbers of the points saved in this run
local last = GetGameTimer()
print("freeroam camera: F or pad A saves a point, Esc, X or pad B ends")
local device = input.device()
local controls = device == "pad" and PAD_CONTROLS or device == "keys" and KEYS_CONTROLS
    or PAD_CONTROLS .. "\n" .. KEYS_CONTROLS
notice(controls, CONTROLS_SECONDS) -- once; a saved point replaces it

while true do
    Wait(0)
    local now = GetGameTimer()
    local dt = (now - last) / 1000 -- seconds of game time since the last frame
    last = now
    local i = input.read()

    if input.pressed("ESC") or input.pressed("X") or input.pressed("pad.B") then break end

    -- Look: the mouse and the right stick. A positive heading turns left.
    local turn = mouse_x * i.mouse.x * MOUSE_TURN + stick_x * stick(i.right.x) * STICK_TURN * dt
    local tilt = stick_y * stick(i.right.y) * STICK_TURN * dt - mouse_y * i.mouse.y * MOUSE_TURN
    heading = (heading - turn) % 360
    pitch = clamp(pitch + tilt, -PITCH_LIMIT, PITCH_LIMIT)

    -- Move along the view, to the side and up, at a speed in game time.
    local factor = 1
    if input.down("LSHIFT") or input.down("pad.RightShoulder") then factor = FAST_FACTOR end
    if input.down("pad.LeftShoulder") then factor = SLOW_FACTOR end
    local ahead = clamp(key("W") - key("S") + stick(i.left.y), -1, 1)
    local side = clamp(key("D") - key("A") + stick(i.left.x), -1, 1)
    local climb = clamp(key("SPACE") - key("LCTRL") + i.right_trigger - i.left_trigger, -1, 1)
    pos = pos
        + camera.math.forward(heading, pitch) * (ahead * MOVE_SPEED * factor * dt)
        + camera.math.right(heading) * (side * MOVE_SPEED * factor * dt)
        + vector3(0, 0, climb * CLIMB_SPEED * factor * dt)

    -- Field of view: Q / E, the d-pad and the wheel.
    local zoom = key("E") - key("Q") + key("pad.Down") - key("pad.Up")
    fov = clamp(fov + zoom * FOV_SPEED * dt - i.wheel * FOV_PER_NOTCH, FOV_MIN, FOV_MAX)

    cam:move(pos)
    cam:turn(vector3(pitch, 0, heading))
    cam:fov(fov)

    if input.pressed("F") or input.pressed("pad.A") then
        local id = camera.save_point(cam)
        saved[#saved + 1] = id
        print(("{ at = vector3(%.2f, %.2f, %.2f), rot = vector3(%.1f, 0, %.1f), fov = %.1f }, -- point %d")
            :format(pos.x, pos.y, pos.z, pitch, heading, fov, id))
        notice(("Point %d saved"):format(id))
    end
    if input.pressed("BACKSPACE") and #saved > 0 then
        local id = table.remove(saved)
        camera.remove_point(id)
        print(("point %d removed"):format(id))
        notice(("Point %d removed"):format(id))
    end
    if input.pressed("G") or input.pressed("pad.Y") then
        local ground = player.ground(pos)
        if ground then
            player.teleport(vector3(pos.x, pos.y, ground + STAND_UP), heading, { stay = true })
            last = GetGameTimer() -- the teleport waited for the load: no jump of the camera
            notice("Player put on the ground below the camera")
        else
            print("no ground found below the camera: the player stays")
            notice("No ground below the camera: the player stays")
        end
    end
end

-- Wait until the end key is up. Else the title gets the input back and sees the key as pressed.
while input.down("ESC") or input.down("X") or input.down("pad.B") do Wait(0) end

print(("freeroam camera: %d points saved in this run"):format(#saved))
