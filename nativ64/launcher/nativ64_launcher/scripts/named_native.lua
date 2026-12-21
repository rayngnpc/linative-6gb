-- Example: natives by names from a name file. Load names.example.tsv first (see docs/scripting.md),
-- then each name in the file is a Lua function that calls its native.
-- Start it with: nativ64-launcher --script-start named_native.lua
local ped = my_player_ped()
print("the player entity exists:", my_entity_exists(ped))
