// Windows only: what process_windows.cpp gives the launcher (platform_windows/launch) to start programs the same way.
#pragma once

#include <string>
#include <vector>

namespace host::os {

// One argument as the C runtime's command-line parser (CommandLineToArgvW) reads it back, after a space unless `line`
// is empty.
void append_quoted(std::wstring& line, const std::wstring& arg);
// UTF-8 to UTF-16.
std::wstring wide(const std::string& utf8);
// `argv` (UTF-8) as one command line that the started program's C runtime splits back into `argv`.
std::wstring windows_command_line(const std::vector<std::string>& argv);

} // namespace host::os
