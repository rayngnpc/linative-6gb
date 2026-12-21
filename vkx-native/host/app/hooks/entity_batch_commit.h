#pragma once
// Post-placement CPU write commit hooks for persistent World-1 (.ymap ArenaHeap) fwPropInstanceListDef
// 64-byte instance records (*(entity->0x110 + 0x90)).
//
// All 3 World-1 persistent writers in the binary are covered directly with zero syscalls:
//   1. memory.entity_batch_update_transform_commit
//      (fwEntityBatch_UpdatePackedInstanceTransform 0x144fbbec0+0x39; commits 48 B +0x00..+0x2f
//       written by Matrix34_PackTranslationInW, then tail-calls fwEntityBatch_MarkInstanceBoundsDirty)
//   2. memory.entity_batch_adjust_z_commit
//      (fwEntityBatch_AdjustParentRecordTranslationZ 0x140a124e0+0x77; commits 4 B +0x2c)
//   3. memory.entity_batch_copy_dist_commit
//      (fwEntityBatch_CopyChildDistanceToParentRecord 0x1455c76f0+0x3e; commits 2 B +0x3c)

#include "patch_site.h"

#include <cstdint>
#include <functional>
#include <string>

namespace host::app {

void* entity_batch_update_transform_entry();
void* entity_batch_adjust_z_entry();
void* entity_batch_copy_dist_entry();

bool entity_batch_update_transform_on_applied(const PatchSite& p, std::string& err);
bool entity_batch_adjust_z_on_applied(const PatchSite& p, std::string& err);
bool entity_batch_copy_dist_on_applied(const PatchSite& p, std::string& err);

// Test seams for synthetic unit tests (offline ABI & commit behavior verification).
using EntityBatchCommitHandler = std::function<void(uint64_t va, uint64_t bytes, uint64_t site)>;
void entity_batch_set_commit_handler_for_test(EntityBatchCommitHandler fn);
void entity_batch_bind_for_test(uint64_t mark_dirty_target);
uint64_t entity_batch_commit_calls();
uint64_t entity_batch_commit_bytes();

} // namespace host::app
