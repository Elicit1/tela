#pragma once

#include <filesystem>
#include <string>

namespace tela::engine::media_detail {

std::string unique_tmp_tag();
bool probe_png_rgba_dimensions(const std::filesystem::path& src, int& width, int& height);

}
