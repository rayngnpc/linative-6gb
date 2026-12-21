-- Noon, clear weather, a frozen clock and a fixed view. The engine undoes them at the end.
-- Start it with: nativ64-launcher --script-start noon_view.lua
CreateThread(function()
    world.time(12, 0, { freeze = true })
    world.weather("clear")
    -- Look west and level. The player can turn the view again.
    player.look(90, 0)
    Wait(1000)
    local at = player.position()
    print(("position %.2f %.2f %.2f, heading %.1f degrees"):format(at.x, at.y, at.z, player.heading()))
    local hour, minute = world.time()
    print(("time of day %02d:%02d"):format(hour, minute))
    Wait(10000)
    print("end")
end)
