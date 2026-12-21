-- input.lua: the real keyboard, mouse and pad input for scripts.
--
-- Uses the host functions input_*. While a script grabs the input, the title reads a pad at
-- rest. The host records an undo entry for the grab, so every end of the script gives the input
-- back. While the F10 menu or the Cheats page is open, the script reads nothing.

input = {}

-- input.grab(on): take the input from the title (true) or give it back (false).
function input.grab(on)
    input_grab(on ~= false)
end

-- input.read(): the input of this tick as a table:
--   left, right     the pad's sticks, { x =, y = } from -1 to 1, x right and y up
--   left_trigger, right_trigger   the pad's triggers from 0 to 1
--   mouse           the mouse motion since the last call in device counts, { x =, y = },
--                   x right and y down. The mouse moves only while the window has captured it.
--   wheel           the mouse wheel notches since the last call, positive away from the player
-- All values are 0 without a grab.
function input.read()
    local lx, ly, rx, ry, lt, rt, mx, my, wheel = input_read()
    return {
        left = { x = lx, y = ly },
        right = { x = rx, y = ry },
        left_trigger = lt,
        right_trigger = rt,
        mouse = { x = mx, y = my },
        wheel = wheel,
    }
end

-- input.inverted(): the look settings of the player in the title, as a table
-- { stick = { x =, y = }, mouse = { x =, y = } }. true: the axis is inverted. x is left and
-- right, y is up and down.
function input.inverted()
    local sx, sy, mx, my = input_inverted()
    return { stick = { x = sx, y = sy }, mouse = { x = mx, y = my } }
end

-- input.down(name): true while the key or pad button is held. A key name is the place on a US
-- keyboard: "W", "SPACE", "LCTRL", "LSHIFT", "ESC", "MOUSE1". A pad button is "pad." and A, B,
-- X, Y, LeftShoulder, RightShoulder, LeftStick, RightStick, Menu, View, Up, Down, Left, Right.
function input.down(name)
    return input_down(name)
end

-- input.pressed(name): true when the key or pad button was pressed since the last tick, also
-- for a press shorter than a tick.
function input.pressed(name)
    return input_pressed(name)
end

-- input.device(): the device that the player used last, "pad" or "keys" (keyboard or mouse),
-- or nil when the player has used neither yet. It needs no grab.
function input.device()
    return input_device()
end
