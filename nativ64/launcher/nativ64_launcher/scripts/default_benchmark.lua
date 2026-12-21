-- The benchmark of the game scene: a warm-up, then one measured section "window" while the
-- camera turns at a constant rate. A picture before and one after the window.
-- The launcher sets bench.options from --bench-seconds, --bench-warmup and --bench-turn.
-- Without the launcher the defaults below apply.
local options = bench.options or {}
-- The measured window in seconds.
local SECONDS = options.seconds or 60
-- The wait before the window in seconds: the title streams and compiles after the load.
local WARMUP = options.warmup or 30
-- Degrees per second; a positive value turns right. 6 makes one full turn in 60 s.
local TURN = options.turn or 6

Wait(WARMUP * 1000)
bench.shot("window-start")
if TURN == 0 then
    bench.measure("window", SECONDS)
else
    bench.measure("window", function()
        player.turn(TURN * SECONDS, SECONDS)
    end)
end
bench.shot("window-end")
