# Texture layouts

Larp uses `larp_formats::texture` for both XG and drawing. The CPU test `xg_compare`
replays 11,530 descriptions against a fixture recorded at `dd4436c`. It checks return
codes, layouts, offsets, tiling and copy results. Where larp already differed, the test
accepts the recorded difference or a match with the old renderer, but not a third answer.
