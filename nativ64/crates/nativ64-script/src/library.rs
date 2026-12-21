//! The shipped Lua library. Each file loads into a new Lua state before the user's script.

/// File name and text of each library file, in load order: a file can use the files before it.
pub const LIBRARY: &[(&str, &str)] = &[
    ("camera.lua", include_str!("../lua/camera.lua")),
    ("world.lua", include_str!("../lua/world.lua")),
    ("input.lua", include_str!("../lua/input.lua")),
    ("road.lua", include_str!("../lua/road.lua")),
    ("road_loop.lua", include_str!("../lua/road_loop.lua")),
    ("bench.lua", include_str!("../lua/bench.lua")),
];

/// Load every library file into `lua`. A file that fails to load is a build error of the crate.
pub(crate) fn load(lua: &mlua::Lua) -> mlua::Result<()> {
    for (name, text) in LIBRARY {
        lua.load(*text).set_name(format!("={name}")).exec()?;
    }
    Ok(())
}
