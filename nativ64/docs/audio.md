# Audio: `AcpHal.dll`, `xapu.dll`, `chad.dll` and the endpoint

Code: `crates/nativ64/src/acphal.rs`, `shape_xma.rs`, `xapu.rs`, `opus.rs`, `mmdevapi.rs`,
`audio_out.rs`, `pulse.rs`, `chad.rs`; in the runner, the XMA decoder adapter in
`crates/nativ64-title/src/xma.rs` and the DSP's convolution in `crates/nativ64-title/src/dsp.rs`
and `dsp/convolve.rs`. The three DLLs are console DLLs, not API sets.

## Role

The console has an audio processor (ACP, with the SHAPE mixer and XMA decoder) and a separate
decoder queue (xapu, Opus). A title's audio engine talks to both at startup and then polls them;
it reaches the output device through COM (`MMDeviceEnumerator`, `ISpatialAudioClient`).

What plays now:

- **Output.** nativ64 mixes what the title writes into its spatial audio objects to stereo
  float32 at 48 kHz and plays it on the default sink of the host's sound server, over the
  PulseAudio protocol (PipeWire's pulse layer or PulseAudio). The server's requests set the
  render stream's event.
- **Opus.** The host's libopus decodes xapu `Process` commands into the title's buffers.
- **XMA.** A build that installs a codec decodes enabled SHAPE XMA contexts into their output
  rings. Today that is `nativ64-run`, which installs the XMA decoder in `nativ64-title`
  (`src/formats/xma.rs`, from larp). A plain nativ64 build leaves XMA rings alone, so XMA voices
  stay silent there.
- **DSP streams.** The title sends some sound through the console's DSP (`chad.dll`) and mixes
  what comes back: reverb, and speakers in the world such as TVs, radios and phone calls.
  nativ64 answers the calls as the console does. A build that installs a processor computes
  the streams. Today that is `nativ64-run` (`nativ64-title`), which computes mono convolutions of
  1024-frame blocks with VIctory's GPL code. Every other stream, and every stream in a plain
  nativ64 build, gets blocks of zeros, so the title hears silence from it. See "`chad.dll`"
  below. Nobody has heard this in a run yet.
- **Not emulated.** SHAPE's other units (rate conversion, EQ/compression, filters, flowgraph
  mixing). VIctory says this title uses only XMA contexts and mixes on the CPU; nativ64 has not
  checked this yet (see "Open questions").

Switches: `NATIV64_AUDIO=null` keeps the null endpoint (events from a 10 ms clock, nothing
played). `NATIV64_DSP=0` makes the DSP calls the stubs they were before 2026-11-29.
`VICTORY_DSP_CONVOLVE=0` keeps the calls and leaves the convolution out (silence).
`VICTORY_DSP_GAIN=<number>` scales the convolution (default 2).

Switches added on 2026-11-30 for the console's behaviour, each described below. Two are on by
default since 2026-12-17 (`0` turns them off): `NATIV64_APU_MAP_ONE_ARG` (`ApuMapVirtualAddress`
as the console's, without which this title's XMA voices decode nothing) and `NATIV64_XAPU_WORKER`
(Opus decoded off the title's thread). The rest are off by default: `NATIV64_ACP_MESSAGES=1`
(HAL messages as the console's), `NATIV64_XMA_CROSS=1` (a frame
cut by the end of an input read on into the other), `NATIV64_XMA_UPDATES=1` (XMA update
commands 14, 19, 20, 27), `NATIV64_THREAD_PRIORITY=1` or `rt` (priorities applied within the
process's limits) and `NATIV64_AUDIO_LATE_POLICY=1` (grace from the device's buffer, late
periods dropped after a silence).

`NATIV64_XMA_DUMP=<folder>` (2026-12-06, diagnostics, unset by default) saves the context
words (`NN-<index>.ctx`) and input 0 (`.xma`) of the first 32 XMA contexts enabled, the
files VIctory's `walks_saved_streams` test reads (`VICTORY_XMA_STREAMS=<folder>`).

Added on 2026-12-06, on by default: `NATIV64_XMA_OVERLAP=0` turns off the overlap buffers
(a voice's decoder kept from one XMA context to the next, see "Design"), so each context
starts from a cold decoder again. `NATIV64_XMA_PRIORITY=<-2..2>` sets the Windows priority
level of our XMA decoding thread (default 1, above normal; 0 leaves it as before), see
"Thread priority".

Runs of 2026-11-30 with this title: with `NATIV64_APU_MAP_ONE_ARG=1` up to 26 XMA voices
played (53,615 frames in one 5 s line, none bad), where every earlier run had none. With
`NATIV64_XAPU_WORKER=1` the longest wait from enqueue to result was 4.2 ms and the deepest
queue 53. With `NATIV64_THREAD_PRIORITY=1` nine threads were raised and none refused.
`NATIV64_XMA_CROSS=1` never found a cut frame. No run had an underrun. `NATIV64_ACP_MESSAGES`,
`NATIV64_XMA_UPDATES` and `NATIV64_AUDIO_LATE_POLICY` have not been run.

## Facts

Two reference projects document these interfaces; they agree on most of it. Facts only, no code
shared. "VI" and "XCL" below name them.

- Imports used by the title: AcpHal `AcpHalAllocateShapeContexts`, `AcpHalCreate`,
  `AcpHalReleaseShapeContexts`, `ApuAlloc`, `ApuCreateHeap`, `ApuFree`,
  `ApuIsVirtualAddressValid`, `ApuMapApuAddress`, `ApuMapVirtualAddress`; xapu `XApuConnect`,
  `XApuDequeueResult`, `XApuDisconnect`, `XApuEnqueueCommand`, `XApuGetResultCount`.
- APU heap: host memory with 32-bit device addresses. `ApuCreateHeap(a, b)` (both: first size
  non-zero); `ApuAlloc(&va, &apu, size, align, flags)` returns zeroed memory; `ApuFree(va)`;
  `ApuMapApuAddress(apu) -> va`. Observed allocations: 0x5780 (align 0x100), 0x222E00 (0x800,
  flags 2), 0x1913AFA0 (0x800, flags 1).
- SHAPE contexts: a request of counts, then host pointers from +24 (both references), then (VI)
  device addresses from +72. Kinds: rate conversion, EQ/compression, filter/volume, DMA, XMA, PCM.
- HAL object from `AcpHalCreate(&hal)`: no IUnknown, vtable = Connect(commands, messages),
  Disconnect, SubmitCommand(type, id, frame, data, last), PopMessage(&msg) -> bool,
  GetNumMessages, Release. Messages: 2 audio frame (128 samples at 48 kHz), 0x10 command done
  (carries the id), 0x80 disconnected. One command (type 2, id 0xF0F0F0F0) follows `Connect`.
- xapu: `XApuConnect(&input{process, streams, commands_per_stream, data_bytes, frames_per_output,
  options}, &output{data, ready}, &handle)`; options value 8 creates the result event. Commands start
  with a 24-byte id (kind, stream, sequence, options, context u64); kinds 1 Activate (channels at
  +24), 2 Deactivate, 3 Process (ramp, pitch, first_frame, frames, input bytes/ptr, output
  bytes/ptr), 4 Notify, 5 Reset. Results are 80 bytes (id, state, state_data, time, error, frames,
  output bytes/ptr, pitch, input bytes/ptr); state bit 0 output ready, bit 1 more input wanted.
  Option bit 1 on a command signals the event. Error codes: 0x8AC81000 queue full, 0x8AC81001 no
  result yet, 0x8AC81002 invalid command, 0x8AC81003 invalid stream, 0x8AC81008 bad packet (VI).
  Connect option 4 (VI): deinterleaved output, the left channel's frames then the right's. VI
  saw this title connect with 256 streams, 2 commands each, 0x104000 bytes, frames_per_output
  0 and options 1: interleaved output, no result event.
- xapu processing kinds (larp): 1 decodes Opus, 2 decodes Opus and converts its rate, 3
  converts float PCM the title gives. A converting connection asks for outputs of 256, 480,
  512, 960 or 1024 frames (`frames_per_output`); kind 1 has none. Its activate is 56 bytes,
  the starting pitch at +40. Command option 2 gives out the converted frames there are
  without a whole output, and with a reset option 4 resets the decoder only. Connect option 2:
  the PCM of kind 3 has one channel after the other. Result state bit 2 (value 4): another
  whole output is waiting. A converting result's `state_data` holds 16-bit counts: converted
  frames kept (bits 0-15), input frames used up by the command (16-31), input frames kept
  (48-63).
- SHAPE XMA (VI): a context is 16 words (64 bytes) in the XMA context array; `shape_xma.rs`
  lists its fields. It has two inputs of 2 KiB packets (device addresses at words 5 and 6), a
  ring of 256-byte blocks of 16-bit PCM (word 7) with the processor's write block and the
  title's read block, loop points, subframe skips and an error status. HAL commands, with data
  words first: 5 enables a context, 6 enables a bit mask of them, 7 and 8 disable, 18 advances
  a context's read block (`[index, blocks]`), which makes the ring writable again.
- XMA overlap buffer (word 8): the processor's working memory for a context, 256 bytes for a
  mono stream and 512 for stereo, 128-byte aligned. It holds what the last frame leaves to be
  added to the next. A title that plays one voice through several contexts hands it from each
  to the next.
- Endpoint objects: `AudioObjectType` bits are not channel-mask bits. 1 is dynamic, 2 front
  left, 4 front right, 8 centre, 0x10 LFE, 0x20/0x40 side, 0x80/0x100 back, 0x200-0x10000 the
  top and bottom pairs, 0x20000 back centre, 0x40000/0x80000 the stereo pair. A stereo
  endpoint's native static mask is front left and right (0x6).

## Where the references disagree, and the choice

- Message layout: VI is 28 bytes (kind, dropped, usec, then a 16-byte payload: command, id, frame);
  XCL is 24 (kind, reserved, value u64, id u64). Both put the id at +16. Chosen: 24 bytes, VI's
  fields minus the frame, so a title with the smaller buffer is never overrun.
- Kind 2: XCL calls it an audio frame, VI a flowgraph completion. Chosen: audio frame (task and
  XCL's observation). VI's message mask (command 2 registers kinds) is ignored: all are delivered.
- On the console VI is right on all three: the frame message is kind 1 with the frame number at
  +12, a message is 28 bytes (a completion has the command at +12, the id at +16 and its frame
  at +24), and only kinds registered with command 2 (a mask; command 3 removes kinds) are sent.
  `NATIV64_ACP_MESSAGES=1` does it that way. This title connects with 0x1000 messages and
  registers 0xC0 (errors and the disconnect) only, and no code of its own reads the HAL pointer
  for `PopMessage` or `GetNumMessages`: it never reads a message, so the switch should change
  nothing it hears. "acp: the title asks for messages" in the log would say otherwise.
- `ApuMapVirtualAddress`: XCL `(&apu, va, size) -> HRESULT`, VI `(ptr) -> u32`. Chosen XCL, which
  says it was observed on retail titles; the VI form cannot report errors. The console's form
  is VI's: one pointer in, the 32-bit device address out, 0 for memory `ApuAlloc` did not hand
  out. This title calls it that way at all four of its call sites (`mov rcx, buffer; call;
  mov [context + word], eax`, for the XMA inputs, ring and overlap buffer), so with the older
  form its XMA contexts got 0 (or an error code) as their addresses and never decoded a frame
  ("xma voices N frames 0" in every run), and the address was written over the first four
  bytes of the buffer when the leftover registers looked like an address and size.
  `NATIV64_APU_MAP_ONE_ARG` (on by default; `0` keeps the older form) selects the console's form. The first eight calls are logged
  with their three argument registers either way.
- `ApuFree`: void in VI, HRESULT in XCL. Chosen HRESULT (a void caller ignores it).
- `ApuIsVirtualAddressValid(va, x)`: XCL always true, VI checks the heap and treats x as alignment.
  Chosen: true if a region holds the address, x ignored.
- `ApuCreateHeap`: VI fails a second call (0x8ACA0001); XCL always succeeds. Chosen: idempotent,
  because a failure made one title drop all its audio and nothing shows a retail check.
- SHAPE structure: five counts and a reserved word (XCL) or six counts (VI, one more kind and the
  device addresses). Chosen: VI's, but the sixth pointer and the addresses are written only if the
  sixth count is non-zero. A second request replaces the first; release without one succeeds.
- `SubmitCommand`'s last argument: VI a device address of a notification word (set to 1), XCL a
  size. Chosen: store 1 only when it falls in a region (regions start at 256 MB, sizes do not).
- `XApuGetResultCount` and `XApuEnqueueCommand` `total`: counts so far (VI) or results waiting
  (XCL). Chosen: VI's (commands queued, results dequeued); the return value is results waiting.
- Process on an inactive stream: VI reports an invalid-stream error in the result, XCL answers
  silence. Chosen VI's.
- Process `frames` of 0: nativ64 used to fill the connection's frames_per_output with silence;
  VI keeps nothing. Chosen VI's, the only reference that decodes; nativ64 logs the first
  process command to show what the title sends. A process without input (null or 0 bytes) is
  `E_INVALIDARG` (VI). Result state: ready | more input on success, more input after a bad
  packet, nothing on other errors.
- Result `pitch`: echoed from the command on kind 1, where pitch is not applied and Opus is
  decoded at 48 kHz. On kinds 2 and 3 it is the converter's pitch after the command.

## Design

- Heap: a map from device address to region (host pointer, size, owned or mapped title memory);
  first fit from 0x10000000 in the 32-bit space; owned blocks come from zeroed host allocation.
- HAL channel: every command completes at once; with an id it queues a "done" message, bounded by
  the queue size given to `Connect` (drops are counted in the next message). Audio frames are not
  queued: when the title polls, one is due if 2.667 ms have passed since the last. A title that
  stopped polling gets at most about 9 frames back. XMA commands go to `shape_xma`; every other
  command is only acknowledged. The first command of each kind is logged.
- xapu: commands complete when queued and results come in order; each stream's queue is bounded
  by `commands_per_stream`. The result event is a handle-table event. Activate makes a libopus
  decoder for the stream's channels, Reset makes a fresh one, Deactivate drops it. Process
  decodes the packet (up to 120 ms), keeps frames `first_frame..first_frame + frames` within
  the output size, and writes them as float32, byte by byte, since the output may be
  unaligned. Without libopus (`libopus.so.0` absent) a process writes silence as before, and
  one line is logged. That all happens inside `XApuEnqueueCommand`, on the title's thread and
  under the connection's lock, with an allocation per packet; on the console the enqueue only
  queues. `NATIV64_XAPU_WORKER` (on by default, `0` turns it off) does that: the enqueue copies the command (the title may
  reuse its struct at once) and a worker thread of the connection ("nativ64 xapu") carries
  the commands out in order and posts the results, so they come out in command order and
  sample for sample the same. A result is then missing for a moment after the enqueue
  (`XApuDequeueResult` answers 0x8AC81001 meanwhile, as the console's can). Every 5 s while
  packets come, a line says where they were decoded, how long it took, and with the worker
  how long a command waited and how deep the queue got.
- XMA contexts (`shape_xma.rs`): one decoding thread, woken by enable and read commands and
  every 2 ms; each enabled context has its own lock and pending samples. While a context's
  ring is writable, a pass fills it block by block. It takes frames from the current input,
  starting at bit 32 plus the packet's first-frame offset when the read position is 0. It
  applies the start skip, the loop cuts and the loop-start skips, and switches to the other
  input when one is used up. At the end it writes the decoder's tail and a padded last block
  and sets the "input ended" status. The bitstream itself is a hook (`shape_xma::Codec`: the
  first frame of a packet, reading a frame, a decoder per context). Without one, the commands
  are not taken and the contexts stay the title's.
- Overlap buffers. When both inputs of a context with a buffer are used up, its decoder is
  put aside, not flushed, and the buffer gets 8 bytes: a tag and the decoder's number. A
  context enabled with that tag in its buffer (the same buffer, or its bytes copied into
  another) decodes on with that decoder if its channels and rate are the same, so the seam
  sounds as decoding the whole stream in one context would. The tag is cleared when taken. A
  context given new input after it ended takes its decoder back. At most 512 decoders are
  kept, one per buffer, and all are dropped when the context array is released. Without a
  buffer, or with `NATIV64_XMA_OVERLAP=0`, a context starts cold and ends with the tail, as
  before. larp keeps half a frame of 16-bit samples in the buffer itself (1,034 bytes for
  stereo); that is more than the console's buffer, and the title's memory after it would be
  overwritten.
- A frame that the end of an input cuts in two is dropped, with the rest of that input, and
  the other input is read from its first whole frame: 512 samples lost at each switch of
  inputs when a title's chunks are not whole frames. The console's decoder reads such a frame
  on into the other input when that one is valid (its error statuses 8 and 16 are for a frame
  crossing into an input that is not valid, or crossing both). `NATIV64_XMA_CROSS=1` does that:
  the last packets of the input and the first three of the other are put together (in a buffer
  kept per voice), the frame is read and decoded from there, and decoding goes on in the
  other input right after it. A line at most every 5 s counts the cut frames dropped and the
  ones read on.
- Commands 14 (one context's fields chosen by a mask, copied from a context image at a device
  address), 19 (one input's size and address, each when asked), 27 (a table of 20-byte
  entries: context, both input addresses and sizes, read block, valid inputs ORed in; direct,
  or through 16-bit indices) and 20 (such tables for every SHAPE unit; only XMA's part, the
  seventh, is read) change XMA contexts on the console. Ours only acknowledged them.
  `NATIV64_XMA_UPDATES=1` carries them out, under the voice's lock; a table entry that moves
  the read block makes the ring writable, as command 18 does. This title never submits them
  (its code submits only 2, 5, 7 and 18; the logs list 2, 5 and 7), so the switch is for
  other titles and changes nothing here.
- Endpoint (`mmdevapi.rs`, `audio_out.rs`): each spatial render stream is a source of 10 ms
  stereo periods. `EndUpdatingAudioObjects` mixes the objects whose buffer was taken in the
  pass (static objects by type, dynamic ones panned by position; see `mmdevapi.rs`) and hands
  the period over. One output thread writes a period whenever the sound server has room for
  one, then sets every started stream's event, so the device clock paces the title's
  rendering. It asks for 30 ms of latency, sink included, with a minimum request of one
  period. A stream whose period is missing gets 4 ms of grace, then silence ("late"). A stream
  may have 3 periods waiting; beyond that the oldest are dropped ("dropped"), so latency
  cannot grow. After a late slot the late period plays at the next one, and since the title
  renders one period per event, one period stays waiting from then on: 10 ms more latency (at
  most 30), which also absorbs the next late wake without a hole. The 4 ms grace is small
  next to the 17-28 ms the server holds, and it is per stream, one after the other.
  `NATIV64_AUDIO_LATE_POLICY=1`: the grace is the device's last latency less one period and
  5 ms, from 4 to 12 ms, one deadline for every stream in the pass; a device that drained
  while waiting is refilled at once, since the loop writes as soon as there is room and the
  title's period. When silence still goes in, at the next slot the late period is dropped if a
  newer one is waiting behind it (a title that skipped a period, with only one waiting, loses
  nothing), so latency stays where it was. A line after each meter line counts late wakes
  (a period not there at once), silences inserted, late periods dropped, the longest wait and
  the grace. A helper thread opens the server on the first `Start`, with a 3 s deadline.
  Until it opens, and for good if the server is absent, refuses, fails, or asks for no data
  for 2 s, the null clock runs on absolute 10 ms deadlines. libpulse is opened with `dlopen`,
  so a host without it still starts.
- Thread priority. `SetThreadPriority` stores the value and the Linux scheduler never hears of
  it, so the title's audio threads run like any other. `NATIV64_THREAD_PRIORITY=1` maps the
  levels onto nice values: two steps a level from the process's nice (lowest +4, below normal
  +2, above normal -2, highest -4), -8 for time-critical and 19 for idle. Raising stops where
  `RLIMIT_NICE` stops it (nice `20 - limit`) and never needs privilege; with no room at all a
  higher level stays at the process's nice. A thread the title creates starts at the process's
  nice and the normal policy, whatever its creator's. Our audio output thread gets FIFO
  real-time priority 10 when `RLIMIT_RTPRIO` allows any (it only blocks, it never spins), else
  the lowest nice allowed. `NATIV64_THREAD_PRIORITY=rt` also gives the title's time-critical
  threads round-robin real-time priority 1 when allowed; a title thread that spins could then
  starve a core's normal threads, so it is a separate value. The limits are read once and
  logged. On the test machine (2026-11-30): `ulimit -e` 31 (nice down to -11) and `ulimit -r`
  98, so both work there without root. The distinct levels the title asks for are logged with
  or without the switch ("SetThreadPriority(N) first asked for"). Our XMA decoding thread
  runs at level 1 (above normal) by default, whether the switch is set or not, made a nice
  value the same way: with it set, the title's raised threads would otherwise take its turns,
  and a ring that runs dry is a gap in the sound. `NATIV64_XMA_PRIORITY` chooses the level
  (-2 to 2; 0 leaves the thread at the process's nice). It never asks past `RLIMIT_NICE`, so
  without the right it stays at the process's nice. One line at start gives the nice.
- Log lines, all prefixed `nativ64: audio:`:
  - the spatial stream's activation parameters, and the first object of each type;
  - the server stream opening (with the buffer granted), or why there is no sound output;
  - stream started and stopped;
  - while a stream runs, a meter line at most every 5 s: peak and RMS of what went to the
    device, underruns, late and dropped periods, latency range, objects in the last pass, Opus
    packets and errors, XMA voices, frames and bad frames;
  - the first non-silent output of the spatial objects, Opus, XMA, the DSP and the device mix;
  - every 5 s at most, when overlap buffers were used: decoders kept for a next context and
    contexts that went on from one (`audio: xma: overlap buffers since the last line`);
  - each `XApuConnect`: the processing kind and the other arguments, and whether it was
    refused; the first command of a converting connection;
  - the first 16 xapu commands refused in their result (kind, stream, error, first bytes of
    the input);
  - the fields of the first xapu process command, the first command of each ACP kind, and up
    to three refused Opus packets;
  - the DSP's lines (`nativ64: audio: dsp:`), listed under "`chad.dll`" below.

## Shortcuts

- SHAPE: only XMA decoding. Rate conversion, EQ, filters, DMA and flowgraph mixing do not run;
  their contexts are zeroed memory nothing reads. Flowgraph commands are only acknowledged.
- XMA: a voice that ends on a context with an overlap buffer, with no context going on from
  it, loses its last half frame (the decoder's tail, 5 ms at 48 kHz). The console's buffer
  format is not known, so a title that reads the buffer itself would read our tag.
- Opus: on kind 1, the one this title connects for, pitch is not applied. Kinds 2 and 3
  convert with linear interpolation between neighbouring frames (larp's), not the console's
  filter; their converter keeps converted frames in a growing buffer and none of it has run
  with a title. A converting connection with an output size not in the list is refused; kind
  1 takes any, as before, and an unknown kind is decoded as kind 1. Notify does nothing.
- Endpoint: objects are mixed as mono float32 at 48 kHz whatever format the stream asked for
  (a different format is logged). No object count limit, no call-order errors. Dynamic objects
  are panned by the left-right part of their direction only: no distance, height or rear cue.
  The LFE object is dropped in the downmix. Nothing reconnects after the server is lost.
  `IAudioClient` serves only `GetMixFormat`; its other slots trap.
- The HAL's audio-frame messages come from the host's monotonic clock, not the device's.
- DSP: only mono convolutions of 1024-frame blocks are computed, and only in
  `nativ64-run`. Stereo convolutions, 512-frame blocks and the other stream kinds give zeros. The
  level of the computed sound is a guess (see "`chad.dll`").

## Tests

- `cargo test -p nativ64`:
  - the endpoint driven as the title drives it: three objects written on each event, the mix
    checked sample by sample and by frequency;
  - the output's period queue and the meter line;
  - xapu: packets made by libopus's encoder, compared with libopus decoding them directly;
    `first_frame`, `frames` and output limits; deinterleaved and unaligned output; reset; a bad
    packet; the converter at pitches 1, 2 and 0.5 and with a ramp, PCM converted in whole
    outputs and flushed, Opus converted at pitch 2, a reset of the decoder only, the connect
    check of output sizes, inline and on the worker;
  - XMA contexts with a stand-in codec: ring order, start skip, a loop's cut and skip, stereo
    across two inputs, wrap of the read and write blocks; a stream split across two contexts
    through the overlap buffer (handed on as an address or as copied bytes) giving what one
    context gives, the switch off, a next context of other channels, a context given more
    input after its end;
  - the fallback (`tests/audio_fallback.rs`): with no server, events keep coming at 100 per
    second;
  - the DSP calls with a stand-in processor (`chad.rs`): the struct layouts, the out-pointers
    of an activation, tickets and the status block after each command, refused descriptions,
    the stream limit, unaligned and shared buffers, a processor that panics or gives samples
    that are not finite, submits and a deactivate from several threads, the summary line;
  - `tests/dsp_plain.rs`: no processor installed, every call answered, zeros in the output;
  - `tests/dsp_off.rs`: `NATIV64_DSP=0`, the calls write nothing and accept only a connection
    handle, as before.
- `scripts/audio-device-check.sh` runs `tests/audio_device.rs` on a private pipewire,
  pipewire-pulse and wireplumber with no devices. A null sink on the user's server is not
  enough on a desktop whose router moves new streams. It plays 440 Hz left and 660 Hz right
  through the COM endpoint for 22 s, records the null sink's monitor, and checks frequencies
  and levels, that the sine is continuous sample to sample (no gap, no lost period), 100
  events per second, bounded latency (17-37 ms seen, no growth), and no underrun, late or
  dropped period.
- The convolution tests in `crates/nativ64-title/src/dsp.rs` and `src/dsp/convolve.rs`
  use synthetic responses.

## Open questions (the next played run's log answers them)

- Does the title write finished PCM into the spatial objects? "first non-silent output from the
  spatial audio objects" and the meter's peak answer it. A meter at -inf dBFS with `objects`
  above 0 means it writes silence.
- Which object types, and how many? The "first spatial object of type ..." lines and `objects`
  in the meter.
- Does it call Begin/End once per event? `late` and `dropped` in the meter.
- Does it use XMA through SHAPE, and nothing else? The "acp: first command of kind ..." lines
  (5, 6, 7, 8 and 18 are XMA's), `xma voices`, and "first non-silent output from XMA".
- What does it ask of xapu? "opus: first process: ...". A `frames` of 0 there would mean the
  choice above keeps nothing the title wanted.
- Does it use other SHAPE units? Other command kinds in the "acp: first command" lines.
- Does it use the DSP? No run before 2026-11-29 logged an `XDsp` call, because nothing logged
  them. A "dsp: connected" line with no "stream description" line means it connects and
  activates nothing. Description lines and a summary with `commands` above 0 mean it does.
  "first non-silent input" without "first non-silent output from the DSP" means it feeds
  sound and gets silence back.

## `chad.dll` (the processor's DSP)

Imports used by the title: `XDspConnectWithMaximumStreamLimit`, `XDspActivate`,
`XDspSubmitCommand`, `XDspDeactivate`, `XDspDisconnect`. A retail title stops at a breakpoint
when connecting fails.

Until 2026-11-29 this page said, after two references, that the DSP gets no commands, and
`chad.rs` took one argument for each of activate, submit and deactivate and wrote nothing.
VIctory has since found that this title activates streams and submits a command per block
(its commit `eca45ac2`, also in the foxhound fork at `4349ab5`). The facts below are VIctory's.
No code of it is in nativ64.

### Facts

- `XDspConnectWithMaximumStreamLimit(memory, bytes, response seconds, max streams, max
  channels, &dsp)` returns a connection.
- `XDspActivate(dsp, &description, &status, &stream)` opens a stream. The description is 28
  bytes without padding: kind (+0, 1 is a convolution), options (+4), frames per block (+8),
  channels (+12), floats in the response (+16), pointer to the response (+20). It writes two
  pointers: the stream, and a status block of 16 bytes that the title reads later.
- Accepted descriptions: a convolution with 1 or 2 channels, 512 or 1024 frames and without
  option 4; any other kind with 1 channel and 512, 1024 or 2048 frames. Options 2 and 8 need 2
  channels. Others get `E_INVALIDARG`. A null out-pointer gets `E_POINTER`. A stream past the
  connection's limit gets `E_OUTOFMEMORY`.
- Status block: commands submitted (+0), ticket of the last completed command (+4), a reserved
  word (+8), result of that command (+12). The title reads it one block after a submit. A
  command that is not complete by then counts as an overrun.
- `XDspSubmitCommand(stream, &command, &ticket)`. The command is 32 bytes: scale at the first
  frame and scale at the end of the block (+0 and +4, floats), input (+8), output (+16), a
  reserved word (+24). Input and output each hold frames times channels floats. The ticket is
  the command's number on its stream, from 1; the pointer may be null.
- `XDspDeactivate(stream)`, `XDspDisconnect(dsp)`.
- A convolution's response comes in the coprocessor's own layout: blocks of 2048 floats, each
  the spectrum of a 2048-sample window of the response, then a block that starts with the
  word `0xFFFFACE1`. `crates/nativ64-title/src/dsp/convolve.rs` describes it. nativ64 does
  not read it.
- VIctory saw only mono convolutions of 1024-frame blocks from this title, in a session with
  TVs, a phone call and reverb.

### Design

- `chad.rs` keeps connections and streams in two tables. It refuses a handle that is not in
  its table with `E_INVALIDARG`, and writes nothing for a call it refuses.
- A command runs on the thread that submits it and is complete when the call returns. The
  call writes the output block, then the status block (submitted, result, completed ticket),
  then the ticket. `chad.rs` starts no thread. VIctory does the same, and it meets the
  title's check one block later.
- Buffers. `chad.rs` copies the input block to host memory, the processor works on host
  memory, and `chad.rs` copies the result to the title's output. It uses the title's pointers
  only inside the call that passes them, so it never touches a buffer the title frees or
  reuses after the call. It copies bytes, because the buffers may be unaligned, and input and
  output may be the same buffer. It copies the response once, at activation.
- A submit holds its own reference to the stream. A deactivate on another thread removes the
  stream from the table at once. The stream and its status block are freed when the submit
  ends. A stream runs its commands one at a time, in ticket order.
- The hook. `chad::set_processors` installs an object. At each activation `chad.rs` asks it
  for a processor for the stream's shape and response (`chad::Processors`,
  `chad::Processor`), and it answers with a processor or a reason. `nativ64-title` installs
  VIctory's convolution this way (`dsp::install`, next to the XMA decoder). The convolution
  takes mono streams of 1024-frame blocks whose response is whole blocks of 2048 floats.
- Without a processor the stream still opens and every command completes, with zeros in the
  output block. That is the case in a plain build, with `VICTORY_DSP_CONVOLVE=0`, and for a
  stream the processor does not take. The title hears silence from that stream and reads no
  memory that was not written.
- A command without an output buffer completes and is not run. One without an input buffer
  gets zeros. `chad.rs` makes a sample 0 if a processor gives one that is not finite. It
  drops a processor that panics, and that stream answers with zeros from then on.
- Scale and level (GPL side). The glue multiplies a block by the command's first scale at its
  first frame, moving in a straight line to the second scale at its end (VIctory `03183b82`).
  It also multiplies the result by 2. The console's own level is not known, and 2 "sounded
  right by ear" to VIctory's authors. `VICTORY_DSP_GAIN` changes it.
- Connect is no stricter than before and refuses only a null `&dsp`. VIctory also refuses
  sizes out of range, but a refused connect stops the title. Nothing uses the memory block
  given at connect. A stream outlives its connection until the title deactivates it.
- With `NATIV64_DSP=0` (read once) activate, submit and deactivate accept a live connection
  handle, write nothing and run nothing, as they did before. The glue installs nothing then.

### Log lines (`nativ64: audio: dsp:`)

Once each:

- "connected: ..." with the connect arguments and whether streams are computed;
- "stream description: ..." for each distinct description (kind, options, frames, channels,
  response size), with what became of it: "computed by ...", "not computed, its blocks are
  silence (reason)" or "refused". At most 32 are listed;
- "first command: ..." with the scales, whether input and output are set, the reserved word
  and the ticket;
- "first non-silent input ...", and "first non-silent output from the DSP ..." (the second
  without the `dsp:` prefix, with the other producers' lines);
- "refused (code): ..." for the first refused call of each kind: a null out-pointer, a handle
  that is not a connection, the stream limit, a submit or a deactivate on a handle that is
  not a stream, a disconnect on a handle that is not a connection;
- "first stream deactivated ...", "disconnected", a command without input or output, samples
  that are not finite, a processor that panicked;
- from the glue: "VIctory's convolution installed for mono 1024-frame streams (gain 2)", or
  that `VICTORY_DSP_CONVOLVE=0` left it out;
- with `NATIV64_DSP=0`: one line at connect and one for the first call of each of activate,
  submit and deactivate.

Every 5 s while a stream is active or a call came in: "5.0 s: streams active N (activated a,
deactivated d), commands c, blocks computed p, answered with silence s, refused r, input peak
..., output peak ...". The counts are for the interval. Each `XDsp` call and the output
thread check whether the line is due, so it also comes while streams are active and idle.

## `mmdevapi.rs` (the audio endpoint, over COM)

The title's audio engine calls `CoCreateInstance(MMDeviceEnumerator {BCDE0395-E52F-467C-8E3D-
C4579291692E})`; a refusal left its mix queue unallocated and later wedged the audio thread, which
stopped the command recycler and ended in an assert after ~512 frames. `CoCreateInstance` now
returns the endpoint in `mmdevapi.rs`, which plays through `audio_out.rs` (see "Design"); with
`NATIV64_AUDIO=null` or no sound server it plays nothing but answers every call like a working
device. The activation parameters it reads: object format (+0), static type mask (+8),
min/max dynamic objects (+12, +16), category (+20), event (+24). All objects share one layout (vtable, count, kind) and one `QueryInterface`; a slot not
implemented is a named trap (`unimplemented IAudioClient slot N (+0xOFF)`, then abort).

- `IMMDeviceEnumerator`: `EnumAudioEndpoints` (collection of one), `GetDefaultAudioEndpoint`
  (render and capture flows, roles 0-2), `Register`/`UnregisterEndpointNotificationCallback`
  (S_OK, the callback is never stored). `GetDevice` traps.
- `IMMDevice`: `Activate` (`IAudioClient`, `ISpatialAudioClient`; other IIDs `E_NOINTERFACE`,
  `*out` NULL), `OpenPropertyStore`, `GetId` (CoTaskMem string), `GetState` = ACTIVE.
- `IPropertyStore::GetValue`: the one key the title reads is `{1DA5D803-D492-4EDD-8C23-
  E0C0FFEE7F0E}` pid 0 = `PKEY_AudioEndpoint_FormFactor` (read from its key table). It compares the
  value with 3 (Headphones) and 5 (Headset) to choose a downmix; we answer VT_UI4 1 (Speakers).
  Other keys: VT_EMPTY, S_OK.
- `IAudioClient`: only `GetMixFormat` (float32, 48 kHz, stereo, mask 3, as WAVEFORMATEXTENSIBLE).
- `ISpatialAudioClient`: static position (unit vectors per object type: fronts at 30 degrees,
  sides at 90, backs at 150, heights at 45), native static mask 0x6 (front left and right; it
  was 3, a channel mask read as object types, which meant "dynamic" and front left), 16 dynamic
  objects, format enumerator (one format, the mix format), `GetMaxFrameCount` 480,
  `IsAudioObjectFormatSupported` (float32 48 kHz only, else `AUDCLNT_E_UNSUPPORTED_FORMAT`),
  `ActivateSpatialAudioStream` (the params PROPVARIANT is a VT_BLOB whose block gives max objects
  at +16 and the event handle at +24; IIDs of the render stream and its base).
- Render stream: `Start` registers it with the output (above), whose device clock sets the
  event each period until `Stop` or the last release. `Reset` forgets waiting periods.
  `BeginUpdatingAudioObjects` answers (max objects, 480 frames); `EndUpdatingAudioObjects`
  mixes the pass. `ActivateSpatialAudioObject(type)` refuses type 0 and returns an object
  whose `GetBuffer` is its 480-frame mono float32 period, cleared the first time it is handed
  out in a pass. `SetPosition`, `SetVolume` (clamped to 0..1), `SetEndOfStream`, `IsActive`
  and `GetAudioObjectType` keep and report what the title set. Slot orders are from the
  public headers as remembered and unverified against a real device.
