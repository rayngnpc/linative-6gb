// ffx_blob_decompress.h only uses the zlib-compatible decompression API.
#pragma once
#include <zlib.h>
using mz_uint8 = unsigned char;
using mz_ulong = unsigned long;
#define mz_uncompress uncompress
#define MZ_OK Z_OK
