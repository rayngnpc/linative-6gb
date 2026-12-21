#pragma once
#include "larp_fsr4.h"
#include "models/models.hpp"

namespace fsr4_411 { class RectAdapter; }
struct SrContext {
  std::shared_ptr<fsr4_411::RectAdapter> adapter;
  std::filesystem::path root;
  fsr4_411::QualityContextPtr runtime;
  SrConfig config;
  uint32_t model;
  bool recorded = false;
  bool poisoned = false;
  float previous[2]{};
};
