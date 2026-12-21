-- A free camera rises 10 m, circles the player once in 20 s and hands the view back.
-- Start it with: nativ64-launcher --script-start camera_orbit.lua

local RADIUS = 8     -- metres from the player
local RISE = 10      -- metres of height gained
local RISE_S = 4     -- seconds for the rise
local ORBIT_S = 20   -- seconds for one circle
local EASE_MS = 1000 -- blend time into and out of the camera

local centre = player.position()
local eye = centre + vector3(0, -RADIUS, 2)
local cam = camera.create{ at = eye, look = centre + vector3(0, 0, 1), fov = 50 }
cam:show(EASE_MS)
Wait(EASE_MS)

-- Rise: a straight path with smooth start and end.
local rise = camera.path{
    { at = eye, look = centre + vector3(0, 0, 1) },
    { at = eye + vector3(0, 0, RISE), look = centre + vector3(0, 0, 1) },
}
rise:play{ seconds = RISE_S, easing = "smooth", camera = cam }

-- Circle: the angle follows the game time, so a missed frame or a pause causes no jump.
local top = eye.z + RISE
local start = GetGameTimer()
while true do
    local t = (GetGameTimer() - start) / 1000
    if t >= ORBIT_S then break end
    local angle = 2 * math.pi * t / ORBIT_S
    -- The angle 0 is the start point: the player's south side.
    cam:move(vector3(centre.x + RADIUS * math.sin(angle), centre.y - RADIUS * math.cos(angle), top))
    cam:look_at(centre + vector3(0, 0, 1))
    Wait(0)
end
cam:move(vector3(centre.x, centre.y - RADIUS, top))
cam:look_at(centre + vector3(0, 0, 1))

cam:hide(EASE_MS)
Wait(EASE_MS)
cam:destroy()
print("camera_orbit done")
