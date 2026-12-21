---@meta
-- Definitions for editor suggestions. Generated from the library of nativ64-script and the
-- title's bindings. Do not edit: run the nativ64-title test `the_definition_file_is_current`
-- with NATIV64_UPDATE_DEFINITIONS=1.

---Run a function in a new thread. It runs until it ends or calls Wait.
---@param fn function
function CreateThread(fn) end

---Pause the thread for the given game milliseconds. Only inside a script or a thread.
---@param ms integer
function Wait(ms) end

---The game timer in milliseconds. It is the clock of the title, not wall time.
---@return integer
function GetGameTimer() end

---Run `fn` after the end of the script, in reverse order of the calls.
---`need` is nil, "player" or an entity.
---@param fn function
---@param need? any
function defer(fn, need) end

---Show lines over the game for `seconds` (default 3, at most 30), in place of earlier ones. A
---newline starts a new line; at most 12 lines of 80 characters. Without the vkx renderer the text
---goes to the log.
---@param text string
---@param seconds? number
function notice(text, seconds) end

---The start values of the script: from the Cheats page, or `--script-arg KEY=VALUE` of the
---launcher. A value that reads as a number is a number. Empty without start values.
---@type table
args = {}

---Call a native by its id. The call gets no undo entry.
---@param id integer
---@param ... any
---@return any ...
function native(id, ...) end

---A vector of three numbers. Supports +, -, * by a number and # for the length.
---@param x number
---@param y number
---@param z number
---@return vector3
function vector3(x, y, z) end

---@class vector3
---@field x number
---@field y number
---@field z number

---@class camera
camera = {}

---camera.create{ at = vector3, rot = vector3 or look = vector3, fov = degrees,
---               type = "NAME", focus = true|false, focus_distance = metres }
---Create a hidden camera. `rot` is (pitch, roll, heading) in degrees, see camera.ROTATION.
---`look` is a point to aim at. `fov` is 1 to 130. `focus = false` turns the streaming focus off.
---The camera does not render until `show`.
---@param spec any
function camera.create(spec) end

---camera.path{ { at = vector3, look = vector3 or rot = vector3, fov = degrees }, ... }
---Build a smooth path through at least two points. Every point has `look`, or every point has
---`rot`. `fov` is optional. A point without fov keeps the value of the point before it.
---@param points any
function camera.path(points) end

---camera.save_point(cam): append the position, rotation and field of view of `cam` to the file
---camera-points.ini beside the bookmarks of the game. Return the number of the point. The end
---of the script does not remove it.
---@param cam any
function camera.save_point(cam) end

---camera.points(): the saved points as a list of { id =, at = vector3, rot = vector3, fov = }.
---`rot` is (pitch, roll, heading) in degrees. `fov` is in degrees, or nil. The list fits
---camera.path: camera.path(camera.points()):play{ seconds = 20 }.
function camera.points() end

---camera.remove_point(id): remove the saved point with this number.
---@param id any
function camera.remove_point(id) end

---@class Camera
Camera = {}

---Camera:move(pos): place the camera and return it. The streaming focus follows a far camera.
---@param pos any
function Camera:move(pos) end

---Camera:turn(rot): set the rotation (pitch, roll, heading) in degrees and return the camera.
---@param rot any
function Camera:turn(rot) end

---Camera:look_at(point): aim at a point with roll 0 and return the camera.
---@param point any
function Camera:look_at(point) end

---Camera:fov([degrees]): set the field of view (1 to 130) and return the camera.
---Without a value, return the last set value.
---@param deg any
function Camera:fov(deg) end

---Camera:position(): the last position (vector3).
function Camera:position() end

---Camera:rotation(): the last rotation (pitch, roll, heading) in degrees.
function Camera:rotation() end

---Camera:is_shown(): true while this camera renders.
function Camera:is_shown() end

---Camera:is_destroyed(): true after destroy.
function Camera:is_destroyed() end

---Camera:show([ease_ms]): render this camera. `ease_ms` is the blend time from the game camera
---(default 0).
---@param ease_ms any
function Camera:show(ease_ms) end

---Camera:hide([ease_ms]): hand the view back to the game camera and release the streaming
---focus. `ease_ms` is the blend time (default 0).
---@param ease_ms any
function Camera:hide(ease_ms) end

---Camera:destroy(): remove the camera. A shown camera is hidden first.
function Camera:destroy() end

---@class Path
Path = {}

---Path:length(): the length of the curve in metres.
function Path:length() end

---Path:sample(fraction): the pose at a fraction from 0 to 1 of the length, as a table
---{ at = vector3, look = vector3 or rot = vector3, fov = number or nil }.
---@param fraction any
function Path:sample(fraction) end

---Path:play{ seconds, easing, camera, ease_ms, wait }
---Play the path on a camera.
---  seconds   how long the path takes in game time (required)
---  easing    "linear" (constant speed, default) or "smooth" (slow start and end)
---  camera    a camera from camera.create. Without it, the path makes a camera, shows it
---            and, at the end, hides and destroys it.
---  ease_ms   blend time of the show and hide of that own camera (default 0)
---  wait      true (default): wait in the calling thread until the end.
---            false: play in a new thread and return at once.
---Returns a run with stop(), is_playing() and wait().
---The position follows the game time since the start. A missed frame skips along the path and
---a pause of the game time stops the camera. Neither causes a jump.
---The path moves the camera only in a script tick. A frame has no tick when no script of the title
---calls the native that the tick uses. In such a frame the camera keeps its last pose.
---@param o any
function Path:play(o) end

---@class Run
Run = {}

---Run:stop(): end the playback at the next frame.
function Run:stop() end

---Run:is_playing(): true until the playback has ended.
function Run:is_playing() end

---Run:wait(): wait in the calling thread until the path has ended.
function Run:wait() end

---@class world
world = {}

---world.time(hour, minute [, { freeze = true }]): set the time of day. Hour is 0 to 23, minute
---is 0 to 59. With freeze the clock stands still after the set, until world.release_time() or
---the end of the script. The date does not change.
---world.time(): return the hour and the minute.
---@param hour any
---@param minute any
---@param options any
function world.time(hour, minute, options) end

---world.freeze_time(): stop the clock at the current time.
function world.freeze_time() end

---world.release_time(): let the clock run again.
function world.release_time() end

---world.weather(name) forces a weather: "sunny", "clear", "cloudy", "overcast", "rain" or "fog".
---world.weather("live") returns to the title's weather schedule. An unknown name raises an
---error that lists the allowed names.
---world.weather(name, { seconds = 20 }) starts a blend to the weather and returns at once. The
---blend takes `seconds` of game time, up to 3600. A later call replaces a running blend.
---@param name any
---@param options any
function world.weather(name, options) end

---world.traffic(factor): scale the people and the vehicles, from 0 (none) to 1 (normal).
---world.traffic{ people = 2, vehicles = 1 } sets the two factors apart. The people go up to 2.
---world.traffic(nil) ends it.
---A vehicle factor of 0 stops new random vehicles. Vehicles on the road stay until the title
---removes them. For an empty street, set the factor before a teleport.
---@param factors any
function world.traffic(factors) end

---@class player
player = {}

---player.position(): the position of the player, or of its vehicle, as a vector3.
function player.position() end

---player.heading(): the heading in degrees from 0 up to 360.
function player.heading() end

---player.waypoint(): the waypoint of the map as a vector3, or nil when no waypoint is set.
---The z is the height of the map marker, not a ground height. A teleport to it can end in the
---air or under the ground.
function player.waypoint() end

---player.ground(at): the height of the first ground below the vector3 `at`, or nil when the title
---finds none. The title knows only the ground of loaded places.
---@param at any
function player.ground(at) end

---player.places(): the bookmarks of the Cheats page, as a list of { id =, at =, heading = }.
---`at` is a vector3. `heading` is in degrees, or nil when the bookmark has none.
---player.teleport(p.at, p.heading) moves the player to a bookmark p.
function player.places() end

---player.teleport(place [, heading [, options]]): move the player and wait until the title
---reports the place as loaded. Return the position after the load. Call it in a script or a
---thread, because it waits.
---`place` is a vector3 or { x =, y =, z =, heading = }. Without a heading the player keeps its
---heading. Options:
---  timeout_ms  the longest wait for the load (default 60000)
---  settle_ms   the time that the loaded check must stay true (default 1000)
---  tolerance   the largest distance in metres between the place and the player after the load
---              (default 3)
---  stay        true: the player stays at the place after the script (default false: the engine
---              moves the player back). A teleport without `stay` before it is still undone.
---@param place any
---@param heading any
---@param options any
function player.teleport(place, heading, options) end

---player.look(heading [, pitch]): turn the gameplay camera once to a world heading in degrees.
---The pitch is -90 (down) to 90 (up) and is 0 without a value. The player can turn the view
---again. The engine does not undo the turn.
---@param heading any
---@param pitch any
function player.look(heading, pitch) end

---player.turn(degrees, seconds): turn the gameplay camera by `degrees` at a constant rate in
---game time, and return after `seconds`. A positive value turns right (clockwise seen from
---above). The turn starts level at the heading of the player. Call it in a script or a thread,
---because it waits. The camera moves in each script tick. A frame without a tick shows no move.
---@param degrees any
---@param seconds any
function player.turn(degrees, seconds) end

---player.freeze(on): hold the player in place. The engine releases the player at the end of the
---script. `on` is true by default.
---@param on any
function player.freeze(on) end

---player.hide(on): make the player invisible. The engine shows the player at the end of the
---script. `on` is true by default.
---@param on any
function player.hide(on) end

---@class input
input = {}

---input.grab(on): take the input from the title (true) or give it back (false).
---@param on any
function input.grab(on) end

---input.read(): the input of this tick as a table:
---  left, right     the pad's sticks, { x =, y = } from -1 to 1, x right and y up
---  left_trigger, right_trigger   the pad's triggers from 0 to 1
---  mouse           the mouse motion since the last call in device counts, { x =, y = },
---                  x right and y down. The mouse moves only while the window has captured it.
---  wheel           the mouse wheel notches since the last call, positive away from the player
---All values are 0 without a grab.
function input.read() end

---input.inverted(): the look settings of the player in the title, as a table
---{ stick = { x =, y = }, mouse = { x =, y = } }. true: the axis is inverted. x is left and
---right, y is up and down.
function input.inverted() end

---input.down(name): true while the key or pad button is held. A key name is the place on a US
---keyboard: "W", "SPACE", "LCTRL", "LSHIFT", "ESC", "MOUSE1". A pad button is "pad." and A, B,
---X, Y, LeftShoulder, RightShoulder, LeftStick, RightStick, Menu, View, Up, Down, Left, Right.
---@param name any
function input.down(name) end

---input.pressed(name): true when the key or pad button was pressed since the last tick, also
---for a press shorter than a tick.
---@param name any
function input.pressed(name) end

---input.device(): the device that the player used last, "pad" or "keys" (keyboard or mouse),
---or nil when the player has used neither yet. It needs no grab.
function input.device() end

---@class road
road = {}

---road.node(at [, n]): the n-th closest road node to `at` (1, the default, is the closest), as
---{ at = vector3, heading = degrees }, or nil and the reason when no node is loaded there.
---`at` is on the road surface. `heading` is the heading of the node's road, one of its two ways.
---@param at any
---@param n any
function road.node(at, n) end

---road.path{ from = vector3, heading =, length =, step =, height =, pitch =, turn = }
---A list of points along the roads, from the road node closest to `from`, ready for
---camera.path: { { at = vector3, rot = vector3(pitch, 0, heading) }, ... }. `heading` (degrees)
---picks the start: the closest node whose lane drives within START_ALIGN of it; without it, the
---closest node. The path drives with the traffic: it keeps the lane of a node heading and never
---takes the opposite carriageway, and it turns only where another road crosses within one step. At a crossing the path
---turns as `turn` says: "alternate" turns left, then right at the next crossing. The same start
---gives the same path. The path ends early where no node ahead is loaded or the road ends.
---Returns the points and the metres of road, or nil and the reason.
---@param o any
function road.path(o) end

---road.loop{ at = vector3, radius =, min_length =, max_length =, min_turns = }
---A closed loop around a block near `at`, in the drive direction of the lanes: a list of vector3
---on the road. The loop nearest to `at` wins, then the shortest. The same place gives the same
---loop. The title knows only the roads near the player: move the player there first. Call it in a
---script or a thread, because it takes several seconds.
---Returns the points and the metres of road, or nil and the reason.
---@param o any
function road.loop(o) end

---road.lap(points [, options]): a drive around the closed loop `points`, for example of road.loop.
---It slows down before a corner and speeds up after it. The view follows the road, sweeps to both
---sides and turns once around on the straightest part. Call it in a script or a thread, because it
---takes several ticks. Options, with the defaults in road.lap_defaults: speed and accel and
---side_accel (m/s, m/s2), height (metres above the road), pitch and sweep (degrees), sweeps (per
---lap), look_ahead and turn_seconds (seconds).
---Returns a lap with the fields `seconds` and `length` (metres) and the method pose.
---@param points any
---@param options any
function road.lap(points, options) end

---@class Lap
Lap = {}

---Lap:pose(seconds): the position and the rotation of the camera at this time of the drive, for
---Camera:move and Camera:turn. The drive starts again after each lap, without a jump.
---@param seconds any
function Lap:pose(seconds) end

---@class bench
bench = {}

---bench.measure(name, seconds_or_function): measure one section in wall time. `what` is a
---number of seconds (above 0, at most 3600) or a function. Sections do not nest. `name` has 1 to
---40 letters, digits, - or _, and is used once per run.
---@param name any
---@param what any
function bench.measure(name, what) end

---bench.shot(name): ask the launcher for a picture and wait until it is taken. It is an error
---inside a section. `name` follows the rules of bench.measure and is used once per run.
---@param name any
function bench.shot(name) end

---bench.settle([timeout_seconds]): wait until the script ticks run at a steady rate, for
---example after player.teleport. Return the seconds of the wait. Raise an error after
---timeout_seconds (default 60, at most 3600).
---A script tick does not run in every frame of the title. The check uses the tick rate, not the
---frame rate. A steady rate does not show that all models and textures of the place are in
---memory.
---@param timeout any
function bench.settle(timeout) end

---bench.note(text): add a line to the notes of the report.
---@param text any
function bench.note(text) end

---World position of the game camera
---@return vector3
function camera.position() end

---Heading of the game camera relative to the player in degrees; positive is left
---@return number
function camera.relative_heading() end

---Pitch of the game camera relative to the player in degrees; positive is up
---@return number
function camera.relative_pitch() end

---Field of view in degrees of the camera that renders, a script camera included
---@return number
function camera.rendered_fov() end

---Turn the game camera back behind the player; relative_heading then falls to near 0
function camera.reset_relative_heading() end

---Tilt the game camera back to level; relative_pitch then falls to near 0
function camera.reset_relative_pitch() end

---@class clock
clock = {}

---Move the game clock forward by hours, minutes and seconds
---@param hours integer
---@param minutes integer
---@param seconds integer
function clock.advance(hours, minutes, seconds) end

---Move the game clock forward to the time of day hour (0 to 23), minute, second
---@param hour integer
---@param minute integer
---@param second integer
function clock.advance_to(hour, minute, second) end

---Day of the month of a time in seconds since 1970-01-01; 1 is the first day
---@param seconds integer
---@return integer
function clock.day(seconds) end

---Frame counter of the game; rises by 1 each frame
---@return integer
function clock.frame_count() end

---Duration of the last frame in seconds
---@return number
function clock.frame_time() end

---Hour, 0 to 23, of a time in seconds since 1970-01-01
---@param seconds integer
---@return integer
function clock.hour(seconds) end

---True when the game date and time is past the time in seconds since 1970-01-01
---@param seconds integer
---@return boolean
function clock.is_past(seconds) end

---Minute of a time in seconds since 1970-01-01
---@param seconds integer
---@return integer
function clock.minute(seconds) end

---Month of a time in seconds since 1970-01-01; 0 is January, 1 is February
---@param seconds integer
---@return integer
function clock.month(seconds) end

---Set the length of one game minute back to its start value
function clock.reset_minute_length() end

---Second of a time in seconds since 1970-01-01
---@param seconds integer
---@return integer
function clock.second(seconds) end

---Set the length of one game minute in real milliseconds
---@param milliseconds integer
function clock.set_minute_length(milliseconds) end

---Set the speed of game time as a fraction of real time; 1 is normal speed, below 1 is slower
---@param scale number
function clock.set_time_scale(scale) end

---Year of a time in seconds since 1970-01-01
---@param seconds integer
---@return integer
function clock.year(seconds) end

---@class easing
easing = {}

---from + (to - from) * fraction(curve, t): from at t 0, to at t 1
---@param curve integer
---@param t number
---@param from number
---@param to number
---@return number
function easing.between(curve, t, from, to) end

---Eased t for curve 0 to 7: 0 linear, 1-3 power 2, 4-6 power 3 (in, out, in-out), 7 power 4 in
---@param curve integer
---@param t number
---@return number
function easing.fraction(curve, t) end

---Map x from from_low..from_high onto to_low..to_high along fraction(curve)
---@param curve integer
---@param x number
---@param from_low number
---@param from_high number
---@param to_low number
---@param to_high number
---@return number
function easing.map_range(curve, x, from_low, from_high, to_low, to_high) end

---@class entity
entity = {}

---Add the tag (a hash) to the entity; has_tag is true for it afterwards
---@param entity any
---@param tag integer
function entity.add_tag(entity, tag) end

---Alpha of the entity; reset_alpha sets it back to 255
---@param entity any
---@return integer
function entity.alpha(entity) end

---Angular velocity of the entity in degrees per second; z is the turn rate about the up axis
---@param entity any
---@return vector3
function entity.angular_velocity(entity) end

---Entity that the entity is attached to, or nil; a seated ped is attached to its vehicle
---@param entity any
---@return any
function entity.attached_to(entity) end

---World position of a bone of the entity; index comes from ped.bone_index
---@param entity any
---@param index integer
---@return vector3
function entity.bone_position(entity, index) end

---True while the entity exists; false after its deletion
---@param entity any
---@return boolean
function entity.exists(entity) end

---True when the entity has the tag (a hash); add_tag and remove_tag change it
---@param entity any
---@param tag integer
---@return boolean
function entity.has_tag(entity, tag) end

---Health of the entity; equal to maximum_health when undamaged, lower after damage
---@param entity any
---@return integer
function entity.health(entity) end

---True when the collision of the entity is off
---@param entity any
---@return boolean
function entity.is_collision_disabled(entity) end

---True when the entity can take damage
---@param entity any
---@return boolean
function entity.is_damageable(entity) end

---True when the position of the entity is frozen
---@param entity any
---@return boolean
function entity.is_frozen(entity) end

---True when the entity is an object; false on peds and vehicles
---@param entity any
---@return boolean
function entity.is_object(entity) end

---True when the entity is in the view of the rendering camera
---@param entity any
---@return boolean
function entity.is_on_screen(entity) end

---True when the entity is a ped
---@param entity any
---@return boolean
function entity.is_ped(entity) end

---True when the entity touches the other entity
---@param entity any
---@param other any
---@return boolean
function entity.is_touching(entity, other) end

---True when the entity is upside down
---@param entity any
---@return boolean
function entity.is_upside_down(entity) end

---True when the entity is a vehicle
---@param entity any
---@return boolean
function entity.is_vehicle(entity) end

---Level-of-detail distance of the entity; set_lod_distance sets it
---@param entity any
---@return integer
function entity.lod_distance(entity) end

---Mass of the entity; one value per model
---@param entity any
---@return number
function entity.mass(entity) end

---Maximum health of the entity; set_maximum_health sets it on a ped
---@param entity any
---@return integer
function entity.maximum_health(entity) end

---Remove the tag (a hash) from the entity; has_tag is false for it afterwards
---@param entity any
---@param tag integer
function entity.remove_tag(entity, tag) end

---Set the alpha of the entity back to 255
---@param entity any
function entity.reset_alpha(entity) end

---Unit vector to the right side of the entity, level (z is 0)
---@param entity any
---@return vector3
function entity.right_direction(entity) end

---Allow (true) or stop (false) damage to the entity; is_damageable returns it
---@param entity any
---@param on boolean
function entity.set_damageable(entity, on) end

---Freeze (true) or release (false) the position of the entity; is_frozen returns it
---@param entity any
---@param on boolean
function entity.set_frozen(entity, on) end

---Turn gravity for the entity on (true) or off (false); with false a vehicle does not fall
---@param entity any
---@param on boolean
function entity.set_gravity(entity, on) end

---Set the level-of-detail distance of the entity; lod_distance returns it
---@param entity any
---@param distance integer
function entity.set_lod_distance(entity, distance) end

---Set the maximum health of a ped; maximum_health returns it; no effect on a vehicle
---@param entity any
---@param health integer
function entity.set_maximum_health(entity, health) end

---Set the velocity of the entity as a world vector in m/s
---@param entity any
---@param velocity vector3
function entity.set_velocity(entity, velocity) end

---Speed of the entity in m/s
---@param entity any
---@return number
function entity.speed(entity) end

---Offset of a world position from the entity: x right, y front, z up (inverse of to_world)
---@param entity any
---@param position vector3
---@return vector3
function entity.to_local(entity, position) end

---World position of an offset from the entity in metres: x right, y front, z up
---@param entity any
---@param offset vector3
---@return vector3
function entity.to_world(entity, offset) end

---Type of the entity: 1 ped, 2 vehicle, another value for an object
---@param entity any
---@return integer
function entity.type(entity) end

---Z part of the up vector of the entity: 1 upright, negative upside down
---@param entity any
---@return number
function entity.uprightness(entity) end

---@class geometry
geometry = {}

---Angle between the 2D vectors (x1, y1) and (x2, y2) in degrees, 0 to 180
---@param x1 number
---@param y1 number
---@param x2 number
---@param y2 number
---@return number
function geometry.angle(x1, y1, x2, y2) end

---Closest point to point on the line from-to; clamp true keeps it on the segment, false does not
---@param point vector3
---@param from vector3
---@param to vector3
---@param clamp boolean
---@return vector3
function geometry.closest_point(point, from, to, clamp) end

---Fraction of closest_point along from-to, 0 at from, 1 at to; clamp 1 keeps it 0 to 1, 0 does not
---@param point vector3
---@param from vector3
---@param to vector3
---@param clamp integer
---@return number
function geometry.closest_point_fraction(point, from, to, clamp) end

---Heading of the direction (x, y) in degrees: north 0, west 90, south 180, east 270
---@param x number
---@param y number
---@return number
function geometry.heading(x, y) end

---Smooth noise at a 3D point, 0 to 1; 0.5 at whole-number coordinates; same point, same value
---@param position vector3
---@return number
function geometry.noise(position) end

---@class ped
ped = {}

---Shooting accuracy of the ped; set_accuracy sets it
---@param ped any
---@return integer
function ped.accuracy(ped) end

---Accuracy factor of the ped against the player; 1 is normal
---@param ped any
---@return number
function ped.accuracy_against_player(ped) end

---Rounds of the ammo type (a hash, see weapon.default_ammo) that the ped carries
---@param ped any
---@param ammo_type integer
---@return integer
function ped.ammo(ped, ammo_type) end

---Base maximum health of the ped; set_base_maximum_health sets it
---@param ped any
---@return integer
function ped.base_maximum_health(ped) end

---Index of a bone of the ped from the bone id of its skeleton; entity.bone_position takes it
---@param ped any
---@param bone_id integer
---@return integer
function ped.bone_index(ped, bone_id) end

---Ped that the ped is in combat with, or nil
---@param ped any
---@return any
function ped.combat_target(ped) end

---Damage factor of the ped from attackers other than the player; 1 is normal
---@param ped any
---@return number
function ped.damage_from_non_players(ped) end

---Entity that damaged the ped last, or nil for a ped without damage
---@param ped any
---@return any
function ped.damage_source(ped) end

---Health that the ped lost to damage from source; 0 when source did not damage it
---@param ped any
---@param source any
---@return number
function ped.damage_taken_from(ped, source) end

---Entity that killed the ped, or nil while the ped lives
---@param ped any
---@return any
function ped.death_source(ped) end

---Hash of the weapon that killed the ped; 0 while it lives
---@param ped any
---@return integer
function ped.death_weapon(ped) end

---Hash of the default relationship group of the ped
---@param ped any
---@return integer
function ped.default_relationship_group(ped) end

---Defense factor of the ped against the player; 1 is normal
---@param ped any
---@return number
function ped.defense_against_player(ped) end

---Desired heading of the ped in degrees; equal to the heading while the ped stands
---@param ped any
---@return number
function ped.desired_heading(ped) end

---Drunkenness of the ped; 0 is sober
---@param ped any
---@return number
function ped.drunkenness(ped) end

---Drunkenness of the ped in whole steps: 0 when sober, higher at higher drunkenness
---@param ped any
---@return integer
function ped.drunkenness_step(ped) end

---Fall height of the ped; set_fall_height sets it
---@param ped any
---@return number
function ped.fall_height(ped) end

---Put handcuffs on the ped until remove_handcuffs; is_handcuffed returns true
---@param ped any
function ped.handcuff(ped) end

---True when the ped has endless ammo for all weapons; set_endless_ammo sets it
---@param ped any
---@return boolean
function ped.has_endless_ammo(ped) end

---True when the clip of the ped does not run empty; set_endless_clip sets it
---@param ped any
---@return boolean
function ped.has_endless_clip(ped) end

---True when the ped is an animal; false for a human
---@param ped any
---@return boolean
function ped.is_animal(ped) end

---True when the ped is a bird; false for a human and for other animals
---@param ped any
---@return boolean
function ped.is_bird(ped) end

---True when the ped ignores events that are not temporary
---@param ped any
---@return boolean
function ped.is_blocking_permanent_events(ped) end

---True when the map collision around the ped is loaded; false for a ped far from the player
---@param ped any
---@return boolean
function ped.is_collision_loaded_around(ped) end

---True when the ped is dead (health 0); false while it lives
---@param ped any
---@return boolean
function ped.is_dead(ped) end

---True when the ped is drunk; false when sober (drunkenness 0)
---@param ped any
---@return boolean
function ped.is_drunk(ped) end

---True while the ped gets into a vehicle; false while it walks or stands
---@param ped any
---@return boolean
function ped.is_entering_vehicle(ped) end

---True when the ped wears handcuffs
---@param ped any
---@return boolean
function ped.is_handcuffed(ped) end

---True when the ped is a human; false for an animal
---@param ped any
---@return boolean
function ped.is_human(ped) end

---True when the ped sits in the driver seat of a boat; false on foot and in other vehicles
---@param ped any
---@return boolean
function ped.is_in_boat(ped) end

---True while the ped is in combat with the target ped
---@param ped any
---@param target any
---@return boolean
function ped.is_in_combat_with(ped, target) end

---True while the ped performs a scenario task; false before it starts and after its tasks are cleared
---@param ped any
---@return boolean
function ped.is_in_scenario(ped) end

---True when the ped sits in a vehicle
---@param ped any
---@return boolean
function ped.is_in_vehicle(ped) end

---True when the ped is male; one value per ped model
---@param ped any
---@return boolean
function ped.is_male(ped) end

---True when the world, for instance the ground, hides the ped from the rendering camera
---@param ped any
---@return boolean
function ped.is_occluded(ped) end

---True when the ped is on foot, not in a vehicle
---@param ped any
---@return boolean
function ped.is_on_foot(ped) end

---True when the pain sounds of the ped are marked as muted; set_pain_muted sets it
---@param ped any
---@return boolean
function ped.is_pain_muted(ped) end

---True when the ped is the player
---@param ped any
---@return boolean
function ped.is_player(ped) end

---True when the ped runs; false while it walks
---@param ped any
---@return boolean
function ped.is_running(ped) end

---True when the ped sits in this vehicle; false on foot and in another vehicle
---@param ped any
---@param vehicle any
---@return boolean
function ped.is_sitting_in(ped, vehicle) end

---True when the ped sprints; false while it walks
---@param ped any
---@return boolean
function ped.is_sprinting(ped) end

---True when the ped does not move; a frozen ped is still
---@param ped any
---@return boolean
function ped.is_still(ped) end

---True when the visible part of the ped is tracked; track_visibility starts it
---@param ped any
---@return boolean
function ped.is_visibility_tracked(ped) end

---True when the ped is visible; false after set_visible false
---@param ped any
---@return boolean
function ped.is_visible(ped) end

---True when at least percent of the tracked ped is visible
---@param ped any
---@param percent number
---@return boolean
function ped.is_visible_at_least(ped, percent) end

---True while the ped walks; false while it stands
---@param ped any
---@return boolean
function ped.is_walking(ped) end

---True when the weapon in the hand of the ped is in weapon_group (a hash, see weapon.group)
---@param ped any
---@param weapon_group integer
---@return boolean
function ped.is_weapon_group_in_hand(ped, weapon_group) end

---Vehicle that the ped sat in last, or nil for a new ped
---@param ped any
---@return any
function ped.last_vehicle(ped) end

---Put the ped into a seat of the vehicle at once; seat -1 is the driver seat
---@param ped any
---@param vehicle any
---@param seat integer
function ped.put_in_vehicle(ped, vehicle, seat) end

---Hash of the relationship group of the ped
---@param ped any
---@return integer
function ped.relationship_group(ped) end

---Set the drunkenness of the ped to 0 (sober)
---@param ped any
function ped.remove_drunkenness(ped) end

---Move the ped out of its vehicle at once; the ped is on foot afterwards
---@param ped any
function ped.remove_from_vehicle(ped) end

---Take the handcuffs off the ped; is_handcuffed returns false afterwards
---@param ped any
function ped.remove_handcuffs(ped) end

---Lift the cap of set_maximum_move_ratio; a ped stopped by ratio 0 walks again
---@param ped any
function ped.remove_maximum_move_ratio(ped) end

---Set the sweat of the ped to 0
---@param ped any
function ped.remove_sweat(ped) end

---Set the wetness of the ped to 0 (dry)
---@param ped any
function ped.remove_wetness(ped) end

---Set the damage factor of the ped from attackers other than the player back to its start value
---@param ped any
function ped.reset_damage_from_non_players(ped) end

---Bring the dead ped back to life; its health is above 0 afterwards
---@param ped any
function ped.revive(ped) end

---Seat of the ped in its vehicle: -1 the driver seat, 0 and up passenger seats; -3 on foot
---@param ped any
---@return integer
function ped.seat(ped) end

---Set the shooting accuracy of the ped; accuracy returns it
---@param ped any
---@param accuracy integer
function ped.set_accuracy(ped, accuracy) end

---Set the accuracy factor of the ped against the player; 1 is normal
---@param ped any
---@param factor number
function ped.set_accuracy_against_player(ped, factor) end

---Set the base maximum health of the ped; base_maximum_health returns it
---@param ped any
---@param health integer
function ped.set_base_maximum_health(ped, health) end

---Make the ped ignore events that are not temporary (true), or not (false)
---@param ped any
---@param on boolean
function ped.set_blocking_permanent_events(ped, on) end

---Set the damage factor of the ped from attackers other than the player; 1 is normal
---@param ped any
---@param factor number
function ped.set_damage_from_non_players(ped, factor) end

---Set the default relationship group of the ped by the hash of the group
---@param ped any
---@param group integer
function ped.set_default_relationship_group(ped, group) end

---Set the defense factor of the ped against the player; 1 is normal
---@param ped any
---@param factor number
function ped.set_defense_against_player(ped, factor) end

---Give the ped endless ammo for all weapons (true) or not (false); has_endless_ammo returns it
---@param ped any
---@param on boolean
function ped.set_endless_ammo(ped, on) end

---Give the ped a clip that does not run empty (true) or not (false); has_endless_clip returns it
---@param ped any
---@param on boolean
function ped.set_endless_clip(ped, on) end

---Set the fall height of the ped; fall_height returns it
---@param ped any
---@param height number
function ped.set_fall_height(ped, height) end

---Cap the move ratio of the ped; 0 stops a walking ped; remove_maximum_move_ratio lifts the cap
---@param ped any
---@param ratio number
function ped.set_maximum_move_ratio(ped, ratio) end

---Mark the pain sounds of the ped as muted (on 1) or not (on 0); is_pain_muted returns true or false
---@param ped any
---@param on integer
function ped.set_pain_muted(ped, on) end

---Set the relationship group of the ped by the hash of the group
---@param ped any
---@param group integer
function ped.set_relationship_group(ped, group) end

---Set the stamina recharge factor of the ped
---@param ped any
---@param factor number
function ped.set_stamina_recharge(ped, factor) end

---Set the stamina use factor of the ped; 1 is normal
---@param ped any
---@param factor number
function ped.set_stamina_use(ped, factor) end

---Set the sweat of the ped; sweat returns it
---@param ped any
---@param sweat number
function ped.set_sweat(ped, sweat) end

---Show (true) or hide (false) the ped; is_visible returns it
---@param ped any
---@param on boolean
function ped.set_visible(ped, on) end

---Set the weapon damage factor of the ped against the player; 1 is normal
---@param ped any
---@param factor number
function ped.set_weapon_damage_against_player(ped, factor) end

---Set the wetness of the ped
---@param ped any
---@param wetness number
function ped.set_wetness(ped, wetness) end

---Stamina recharge factor of the ped
---@param ped any
---@return number
function ped.stamina_recharge(ped) end

---Stamina use factor of the ped; 1 is normal
---@param ped any
---@return number
function ped.stamina_use(ped) end

---Sweat of the ped; set_sweat sets it
---@param ped any
---@return number
function ped.sweat(ped) end

---Start to track the visible part of the ped; is_visible_at_least needs it
---@param ped any
function ped.track_visibility(ped) end

---Hash of the unarmed weapon of the ped
---@param ped any
---@return integer
function ped.unarmed_weapon(ped) end

---True after a ped damaged the ped; false for a new ped
---@param ped any
---@return boolean
function ped.was_damaged_by_ped(ped) end

---Hash of the ammo type of the weapon of the ped; 0 when the ped does not have the weapon
---@param ped any
---@param weapon integer
---@return integer
function ped.weapon_ammo_type(ped, weapon) end

---Weapon damage factor of the ped against the player; 1 is normal
---@param ped any
---@return number
function ped.weapon_damage_against_player(ped) end

---Hash of the weapon in the hand of the ped; 0 when it holds no weapon
---@param ped any
---@return integer
function ped.weapon_in_hand(ped) end

---Wetness of the ped; 0 is dry
---@param ped any
---@return number
function ped.wetness(ped) end

---Hash of the name of the character in control
---@return integer
function player.character() end

---Hash of the name of the partner character
---@return integer
function player.partner_character() end

---@class vehicle
vehicle = {}

---True when no window of the vehicle is broken
---@param vehicle any
---@return boolean
function vehicle.are_windows_intact(vehicle) end

---Break the window at this index; is_window_intact is false for it afterwards
---@param vehicle any
---@param window integer
function vehicle.break_window(vehicle, window) end

---Number of parts broken off the vehicle; 0 for a new vehicle; one door can be several parts
---@param vehicle any
---@return integer
function vehicle.broken_part_count(vehicle) end

---Number of doors of the vehicle
---@param vehicle any
---@return integer
function vehicle.door_count(vehicle) end

---How far the door at this index is open: 0 shut, 1 fully open
---@param vehicle any
---@param door integer
---@return number
function vehicle.door_open_ratio(vehicle, door) end

---Engine damage of the vehicle, 0 to 1: equal to 1 minus the engine health
---@param vehicle any
---@return number
function vehicle.engine_damage(vehicle) end

---Fuel tank health of the vehicle, 0 to 1; 1 is new
---@param vehicle any
---@return number
function vehicle.fuel_tank_health(vehicle) end

---True when the wheels of the vehicle can break
---@param vehicle any
---@return boolean
function vehicle.has_breakable_wheels(vehicle) end

---True when the tyres of the vehicle can burst
---@param vehicle any
---@return boolean
function vehicle.has_burstable_tyres(vehicle) end

---True when the body of the vehicle shows damage from a crash; false when undamaged
---@param vehicle any
---@return boolean
function vehicle.has_damage_marks(vehicle) end

---True when the vehicle has a door at this index
---@param vehicle any
---@param door integer
---@return boolean
function vehicle.has_door(vehicle, door) end

---Interior dirt level of the vehicle, 0 to 1
---@param vehicle any
---@return number
function vehicle.interior_dirt(vehicle) end

---True while the alarm of the vehicle is on
---@param vehicle any
---@return boolean
function vehicle.is_alarm_on(vehicle) end

---True when at least one tyre of the vehicle is burst
---@param vehicle any
---@return boolean
function vehicle.is_any_tyre_burst(vehicle) end

---True when the door at this index is broken
---@param vehicle any
---@param door integer
---@return boolean
function vehicle.is_door_broken(vehicle, door) end

---True when the door at this index is damaged; a broken door is damaged
---@param vehicle any
---@param door integer
---@return boolean
function vehicle.is_door_damaged(vehicle, door) end

---True when the door at this index is fully open; door_open_ratio is near 1 then
---@param vehicle any
---@param door integer
---@return boolean
function vehicle.is_door_fully_open(vehicle, door) end

---True when the vehicle has no ped in it; false while a ped sits in the driver seat
---@param vehicle any
---@return boolean
function vehicle.is_empty(vehicle) end

---True when the engine of the vehicle runs
---@param vehicle any
---@return boolean
function vehicle.is_engine_running(vehicle) end

---True while the vehicle moves backwards; false while it moves forwards
---@param vehicle any
---@return boolean
function vehicle.is_moving_backwards(vehicle) end

---True when the vehicle rests on all its wheels; false while it falls
---@param vehicle any
---@return boolean
function vehicle.is_on_all_wheels(vehicle) end

---True when the seat exists and no ped sits in it; seats -1 (driver) to passenger_seat_count-1
---@param vehicle any
---@param seat integer
---@return boolean
function vehicle.is_seat_free(vehicle, seat) end

---True when the vehicle is marked as stolen
---@param vehicle any
---@return boolean
function vehicle.is_stolen(vehicle) end

---True when the vehicle stands still
---@param vehicle any
---@return boolean
function vehicle.is_stopped(vehicle) end

---True when the window at this index is intact; break_window makes it false
---@param vehicle any
---@param window integer
---@return boolean
function vehicle.is_window_intact(vehicle, window) end

---Ped that sat in the seat of the vehicle last, or nil; seat -1 is the driver seat
---@param vehicle any
---@param seat integer
---@return any
function vehicle.last_occupant(vehicle, seat) end

---Hash of the model name of the vehicle; each model has its own value
---@param vehicle any
---@return integer
function vehicle.model(vehicle) end

---Mud level of the vehicle; remove_dirt sets it to 0
---@param vehicle any
---@return number
function vehicle.mud(vehicle) end

---Ped in a seat of the vehicle, or nil; seat -1 is the driver seat
---@param vehicle any
---@param seat integer
---@return any
function vehicle.occupant(vehicle, seat) end

---Number of passengers in the vehicle; the driver does not count
---@param vehicle any
---@return integer
function vehicle.passenger_count(vehicle) end

---Number of passenger seats: seats 0 to count-1
---@param vehicle any
---@return integer
function vehicle.passenger_seat_count(vehicle) end

---Set the dirt and the mud level of the vehicle to 0 (clean)
---@param vehicle any
function vehicle.remove_dirt(vehicle) end

---Repair the vehicle; fuel_tank_health is 1 afterwards
---@param vehicle any
function vehicle.repair(vehicle) end

---Repair the tyre at this index; the tyre is not burst afterwards
---@param vehicle any
---@param tyre integer
function vehicle.repair_tyre(vehicle, tyre) end

---Allow (true) or stop (false) breaking of the wheels; has_breakable_wheels returns it
---@param vehicle any
---@param on boolean
function vehicle.set_breakable_wheels(vehicle, on) end

---Allow (true) or stop (false) bursting of the tyres; has_burstable_tyres returns it
---@param vehicle any
---@param on boolean
function vehicle.set_burstable_tyres(vehicle, on) end

---Set the dirt level of the vehicle, 0 (clean) to 1
---@param vehicle any
---@param dirt number
function vehicle.set_dirt(vehicle, dirt) end

---Set the fuel tank health of the vehicle, 0 to 1; fuel_tank_health returns it
---@param vehicle any
---@param health number
function vehicle.set_fuel_tank_health(vehicle, health) end

---Set the interior dirt level of the vehicle, 0 to 1
---@param vehicle any
---@param dirt number
function vehicle.set_interior_dirt(vehicle, dirt) end

---Keep the engine on (true) or let it stop (false) when the driver climbs out
---@param vehicle any
---@param on boolean
function vehicle.set_keep_engine_on(vehicle, on) end

---Set the mud level of the vehicle; mud returns it
---@param vehicle any
---@param mud number
function vehicle.set_mud(vehicle, mud) end

---Mark the vehicle as stolen (true) or not (false); is_stolen returns it
---@param vehicle any
---@param on boolean
function vehicle.set_stolen(vehicle, on) end

---Estimated top speed of the vehicle model; one value per model
---@param vehicle any
---@return number
function vehicle.top_speed(vehicle) end

---Number of wheels of the vehicle model
---@param vehicle any
---@return integer
function vehicle.wheel_count(vehicle) end

---@class weapon
weapon = {}

---Hash of the default ammo type of a weapon
---@param weapon integer
---@return integer
function weapon.default_ammo(weapon) end

---Hash of the group of a weapon
---@param weapon integer
---@return integer
function weapon.group(weapon) end

---True when the weapon is the binoculars
---@param weapon integer
---@return boolean
function weapon.is_binoculars(weapon) end

---True when the weapon is the photo camera
---@param weapon integer
---@return boolean
function weapon.is_camera(weapon) end

---True when the weapon is a firearm
---@param weapon integer
---@return boolean
function weapon.is_firearm(weapon) end

---True when the weapon is a fishing rod
---@param weapon integer
---@return boolean
function weapon.is_fishing_rod(weapon) end

---True when the weapon is a knife
---@param weapon integer
---@return boolean
function weapon.is_knife(weapon) end

---True when the weapon is in the melee group
---@param weapon integer
---@return boolean
function weapon.is_melee(weapon) end

---True when the weapon is in the pistol group
---@param weapon integer
---@return boolean
function weapon.is_pistol(weapon) end

---True when the weapon is in the revolver group
---@param weapon integer
---@return boolean
function weapon.is_revolver(weapon) end

---True when the weapon is in the rifle group
---@param weapon integer
---@return boolean
function weapon.is_rifle(weapon) end

---True when the weapon is in the shotgun group
---@param weapon integer
---@return boolean
function weapon.is_shotgun(weapon) end

---True when the weapon is in the sniper group
---@param weapon integer
---@return boolean
function weapon.is_sniper(weapon) end

---True when the weapon is in the submachine gun group
---@param weapon integer
---@return boolean
function weapon.is_submachine_gun(weapon) end

---True when the weapon is thrown, for example a grenade
---@param weapon integer
---@return boolean
function weapon.is_throwable(weapon) end

---True when the weapon is a tool, for example the binoculars or the photo camera
---@param weapon integer
---@return boolean
function weapon.is_tool(weapon) end

---True when the hash is a known weapon
---@param weapon integer
---@return boolean
function weapon.is_valid(weapon) end

---True at night by the game clock
---@return boolean
function world.is_night() end

---True when the weather type is marked as frozen; set_weather_frozen sets it
---@return boolean
function world.is_weather_frozen() end

---Hash of the language code of the game
---@return integer
function world.language() end

---Weapon damage factor of non-player peds; 1 is normal
---@return number
function world.non_player_weapon_damage() end

---Rain level: 0 in clear weather, above 0 while it rains
---@return number
function world.rain() end

---Hash of the season name
---@return integer
function world.season() end

---Set the weapon damage factor of non-player peds; non_player_weapon_damage returns it
---@param factor number
function world.set_non_player_weapon_damage(factor) end

---Mark the weather type as frozen (true) or not (false); is_weather_frozen returns it
---@param on boolean
function world.set_weather_frozen(on) end
