#pragma once

#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/rife/config.h"

#include <filesystem>
#include <optional>
#include <span>
#include <string_view>

namespace tela::models::rife {

std::span<const engine::OptionDef> option_defs() noexcept;
Options parse(const engine::Options& base);
void validate(const engine::Options& base);
std::filesystem::path resolve_alias(std::string_view alias, std::span<const parse::ModelRoot> roots);

}
