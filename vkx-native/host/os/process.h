// Running another program, running part of this one in a child process, and limits on this one.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace host::os {

// Runs `command_line` through the OS's shell (Linux /bin/sh, Windows cmd.exe; quoting a path in "" and "2>&1" mean
// the same in both), appends what it prints to `output`, and returns its exit code (-1 when it could not run or did
// not exit normally).
int run_capture(const std::string& command_line, std::string& output);

// What run_child returns for a child that could not start.
inline constexpr int kChildDidNotStart = -1;
// The exit code of a Windows child whose replay of this program did not reach its call (below): the program took
// another path the second time, so the child could not run.
inline constexpr int kChildReplayFailedExitCode = 123;

// Runs `fn(arg)` in a child process and waits for it, appending what the child writes to stderr to `err` (its stdout
// is this process's). Returns the child's exit code (0 when `fn` returns), 128 + the POSIX signal that ended it, or
// kChildDidNotStart. A child still running after `limit_seconds` is ended as if by SIGALRM (128 + 14).
//
// Linux forks: the child is this process's copy at the call. Windows cannot fork: the program starts again with the
// same arguments and environment, runs its own path silently (stdout discarded) up to the call named `key`, and runs
// `fn` there; every earlier run_child call along the way returns the outcome this process had from it. So a program
// that uses it must reach its run_child calls in the same order on every run, and `key` names one call among them
// (test_support/check.h names a call by its source line and how many times that line ran). A Windows exception that
// ends the child counts as the signal of the same meaning (an access violation as SIGSEGV, an illegal instruction as
// SIGILL, abort() as SIGABRT). The replay repeats what the program did before the call outside itself too, while this
// process waits: that work must give the same state when done again (a check that writes files starts from an emptied
// directory of its own; nothing this process holds, a lock or a device, is needed on the way), or the child runs `fn`
// in another state than this process had, silently. The replay's time counts toward `limit_seconds`.
int run_child(const std::string& key, void (*fn)(void*), void* arg, unsigned limit_seconds, std::string& err);

// True inside a Windows run_child() replay process (before or inside its target call). Always false on Linux (where
// run_child forks rather than re-running from main). Callers that hold an exclusive lock across run_child() skip
// re-acquiring that lock on the replay path because the waiting parent already holds it.
bool in_run_child();

// How run_program runs a program. A null stream is the caller's own (inherited).
struct ProgramIo {
    std::filesystem::path cwd;  // where it runs; empty: the caller's working directory
    std::string* out = nullptr; // receives its standard output, bytes as written
    std::string* err = nullptr; // receives its standard error; the same string as `out` interleaves both there
};

// Runs the program `argv[0]` with the arguments `argv` (UTF-8; no shell: nothing is expanded or split), waits for it,
// and returns its exit code (127 when it could not start, as from a shell; -1 when it did not exit normally). A name
// without a directory is
// looked up in PATH (Windows adds .exe). Scripts are run through their interpreter (`python3 script ...`): Windows
// cannot start a script itself.
int run_program(const std::vector<std::string>& argv, const ProgramIo& io = {});

// From now on a write that would grow a file of this process past `bytes` writes what fits and then fails, as on a
// full disk (Linux RLIMIT_FSIZE, its signal ignored). False when the OS has no such limit (Windows): what tests use to
// fail a write part way.
bool limit_file_size(uint64_t bytes);

// Registers handlers that run around fork() (pthread_atfork): `prepare` in the parent before it, `parent` and `child`
// after it. Windows has no fork, so they never run there. Owners whose state a forked child must not inherit
// half-held (worker threads, their locks) register them.
void at_fork(void (*prepare)(), void (*parent)(), void (*child)());

// Runs `fn(arg)` while redirecting stderr to a pipe, returning what was written to stderr.
std::string capture_stderr(void (*fn)(void*), void* arg);

} // namespace host::os
