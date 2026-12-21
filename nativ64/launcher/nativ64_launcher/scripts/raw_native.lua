-- Two raw natives by id. A raw call has no undo entry: use defer to undo its effects.
-- Start it with: nativ64-launcher --script-start raw_native.lua
local PLAYER_PED = 0x6471f11ff69d8a77   -- no arguments, returns the player entity
local ENTITY_EXISTS = 0xd1f0e9882bd42914 -- takes an entity, returns true or false

local ped = native(PLAYER_PED)
print("the player entity exists:", native(ENTITY_EXISTS, ped))
