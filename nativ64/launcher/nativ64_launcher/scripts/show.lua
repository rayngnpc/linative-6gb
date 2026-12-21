-- A tour of the script library: view, free camera, camera path, time of day, weather.
-- The script takes about 100 s. Stand in an open place: the camera flies 400 m to the north.
-- Start it with: nativ64-launcher --script-start show.lua

local p = player.position()
local chest = p + vector3(0, 0, 1)
local start_point = p + vector3(0, -8, 3)

-- Move the camera one full circle around the player. Distances are in metres.
local function circle(cam, seconds, radius, height)
    local start = GetGameTimer()
    while true do
        local t = (GetGameTimer() - start) / 1000
        if t >= seconds then return end
        local a = 2 * math.pi * t / seconds
        cam:move(p + vector3(radius * math.sin(a), -radius * math.cos(a), height))
        cam:look_at(chest)
        Wait(0)
    end
end

-- The player looks north, west, south and east.
world.time(12, 0, { freeze = true })
world.weather("clear")
for _, heading in ipairs{ 0, 90, 180, 270 } do
    player.look(heading, 0)
    Wait(1500)
end

-- The free camera takes over and circles the player.
local cam = camera.create{ at = start_point, look = chest, fov = 50 }
cam:show(1500)
Wait(2000)
circle(cam, 20, 8, 3)

-- The camera flies along a path. The focus of the world follows the camera.
camera.path{
    { at = start_point,              look = chest },
    { at = p + vector3(20, 150, 50), look = p + vector3(0, 300, 10) },
    { at = p + vector3(0, 400, 60),  look = p + vector3(0, 500, 20) },
}:play{ seconds = 25, easing = "smooth", camera = cam }

-- Go back to the player. Wait until the surroundings are loaded again.
cam:move(p + vector3(0, -14, 7))
cam:look_at(chest)
Wait(4000)

-- The same place in the evening, at night and in the rain.
world.time(19, 0, { freeze = true })
circle(cam, 12, 14, 7)
world.time(23, 0, { freeze = true })
circle(cam, 12, 14, 7)
world.time(12, 0, { freeze = true })
world.weather("rain")
circle(cam, 15, 10, 4)

-- The script ends while the camera is shown. The engine then undoes all changes.
print("show done")
