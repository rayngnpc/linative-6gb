-- Plays the camera points saved with free_camera.lua as one smooth path.
-- Start it from the Camera points page of the Cheats page, or with:
--   nativ64-launcher --script-start play_points.lua [--script-arg seconds=30]
-- nativ64-launcher --camera-points prints the same points as Lua lines.

local SECONDS = args.seconds or 20 -- the time for the whole path, in game seconds
local EASE_MS = 500 -- blend time into and out of the path camera

local points = camera.points()
if #points < 2 then
    error(("play_points needs at least 2 saved points, the file has %d: save them with free_camera.lua"):format(#points))
end
print(("playing %d points"):format(#points))
camera.path(points):play{ seconds = SECONDS, easing = "smooth", ease_ms = EASE_MS }
print("play_points done")
