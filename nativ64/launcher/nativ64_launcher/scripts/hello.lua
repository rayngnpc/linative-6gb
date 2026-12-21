-- A small script that ships with the launcher: it prints one line every two seconds.
-- Start it with: nativ64-launcher --script-start hello.lua
local count = 0
CreateThread(function()
    while true do
        count = count + 1
        print("hello " .. count)
        Wait(2000)
    end
end)
