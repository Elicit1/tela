#pragma once

#include "models/h3/dit.h"

#include <cuda_runtime.h>

#include <utility>
#include <vector>

namespace tela::model {

std::vector<std::pair<int, int>> tile_regions(int length, int size, int overlap);
std::vector<float> tile_feather(const std::vector<std::pair<int, int>>& spans, std::size_t index);
Request build_tile_request(const Request& full, int y0, int y1, int x0, int x1);
Result render_tiled(Model& model, const Request& full, const plan::Settings& attention, cudaStream_t stream);

}
