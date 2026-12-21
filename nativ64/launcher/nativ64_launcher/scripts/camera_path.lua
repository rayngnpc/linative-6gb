-- A camera path through three points in 8 s. The path hands the view back at its end.
-- Start it with: nativ64-launcher --script-start camera_path.lua
local here = player.position()
local target = here + vector3(0, 0, 1)

local path = camera.path{
    { at = here + vector3(-10, -10, 4), look = target },
    { at = here + vector3(0, -14, 8), look = target },
    { at = here + vector3(10, -10, 4), look = target },
}
print(("the path is %.1f m long"):format(path:length()))
path:play{ seconds = 8, easing = "smooth", ease_ms = 500 }
print("camera_path done")
