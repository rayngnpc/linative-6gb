-- A function that defer registers runs after the script ends, in reverse order of the calls.
-- Start it with: nativ64-launcher --script-start defer_cleanup.lua
local hour, minute = world.time()
-- "player": the function is dropped if the player is gone when the undo runs.
defer(function() print(("cleanup: the clock was %02d:%02d at the start"):format(hour, minute)) end, "player")
defer(function() print("cleanup: this runs first") end)

print("working for 3 s")
Wait(3000)
print("end of the script")
