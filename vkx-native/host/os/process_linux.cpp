#include "os/process.h"

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

namespace host::os {

// vkx-native: no shell commands. Nothing in the renderer calls this; it fails instead of running one.
int run_capture(const std::string& /*command_line*/, std::string& /*output*/) {
    return -1;
}

// The child is this process forked: `key` is not needed to find the call again. `limit_seconds` ends a child stuck on
// a lock it inherited across the fork, instead of hanging the program.
int run_child(const std::string& /*key*/, void (*fn)(void*), void* arg, unsigned limit_seconds, std::string& err) {
    int p[2];
    if (pipe(p) != 0)
        return kChildDidNotStart;
    std::fflush(stdout);
    std::fflush(stderr);
    const pid_t pid = fork();
    if (pid < 0) {
        close(p[0]);
        close(p[1]);
        return kChildDidNotStart;
    }
    if (pid == 0) {
        dup2(p[1], STDERR_FILENO);
        close(p[0]);
        close(p[1]);
        alarm(limit_seconds);
        const rlimit no_core{0, 0}; // a child that is meant to abort leaves no core file
        setrlimit(RLIMIT_CORE, &no_core);
        fn(arg);
        _exit(0);
    }
    close(p[1]);
    char buf[1024];
    ssize_t n;
    while ((n = read(p[0], buf, sizeof buf)) > 0)
        err.append(buf, static_cast<size_t>(n));
    close(p[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

namespace {

struct Pipe {
    int fd[2] = {-1, -1};
    bool open() { return pipe2(fd, O_CLOEXEC) == 0; }
    void close_end(int i) {
        if (fd[i] >= 0)
            ::close(fd[i]);
        fd[i] = -1;
    }
    ~Pipe() {
        close_end(0);
        close_end(1);
    }
};

} // namespace

// vkx-native: no external programs. Nothing in the renderer calls this; it fails instead of starting one.
int run_program(const std::vector<std::string>& /*argv*/, const ProgramIo& /*io*/) {
    return -1;
}

bool limit_file_size(uint64_t bytes) {
    std::signal(SIGXFSZ, SIG_IGN); // the write fails with EFBIG instead of ending the process
    const rlimit limit{bytes, bytes};
    return setrlimit(RLIMIT_FSIZE, &limit) == 0;
}

void at_fork(void (*prepare)(), void (*parent)(), void (*child)()) {
    pthread_atfork(prepare, parent, child);
}

std::string capture_stderr(void (*fn)(void*), void* arg) {
    int pfd[2]{-1, -1};
    if (::pipe(pfd) != 0)
        return {};
    std::fflush(stderr);
    const int saved = ::dup(STDERR_FILENO);
    ::dup2(pfd[1], STDERR_FILENO);
    ::close(pfd[1]);
    fn(arg);
    std::fflush(stderr);
    ::dup2(saved, STDERR_FILENO);
    ::close(saved);
    std::string out;
    char buf[512];
    for (;;) {
        const ssize_t n = ::read(pfd[0], buf, sizeof buf);
        if (n <= 0)
            break;
        out.append(buf, size_t(n));
    }
    ::close(pfd[0]);
    return out;
}

bool in_run_child() {
    return false;
}

} // namespace host::os
