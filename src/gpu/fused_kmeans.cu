#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int WarpSize = 32;
constexpr unsigned FullWarpMask = 0xffffffffu;
constexpr int AssignThreads = 128;
constexpr int WarpsPerBlock = AssignThreads / WarpSize;
constexpr int MaxPointsPerWarp = 4;
constexpr int FinalizeThreads = 256;
constexpr int MaxBlocks = 2048;
constexpr int MaxFinalizeBlocks = 65535;
constexpr std::size_t SharedBudget = 48 * 1024;
constexpr std::size_t PartialBudget = 64 * 1024 * 1024;

constexpr int FeatureTile = 16;
constexpr int CentersPerLane = 4;
constexpr int CentersPerWave = WarpSize * CentersPerLane;
constexpr int RefinementLanes = 16;
constexpr int CachedFeatureChunks = 24;

struct Tiling {
    int lanes_per_point;
    int points_per_warp;
    int prefix;
    int blocks;
    int slots;
    std::size_t shared_bytes;
    bool shared_partials;
    bool cache_centers;
    bool global_points;
};

int power_of_two_at_least(int size, int limit)
{
    int tile = 1;
    while (tile < size && tile < limit) {
        tile *= 2;
    }
    return tile;
}

Tiling choose_tiling(int n, int d, int k)
{
    const int lanes = power_of_two_at_least(d, WarpSize);
    const int points = std::min(MaxPointsPerWarp, WarpSize / lanes);
    // Large center sets can amortize a feature-major center layout. Do not
    // screen a point whose coordinates already fit in one short feature tile.
    int prefix = 0;
    if (k >= WarpSize / 2 && d <= 8 * WarpSize) {
        // Round half the feature count down to a complete tile.
        const int half_tiles = d / (2 * FeatureTile);
        prefix = d < 2 * FeatureTile ? d : std::min(4, half_tiles) * FeatureTile;
    }
    const std::size_t point_bytes = std::size_t{WarpsPerBlock} * points * d * sizeof(float);
    const std::size_t label_bytes = WarpsPerBlock * points * sizeof(int);
    const std::size_t partial_bytes = static_cast<std::size_t>(k) * (static_cast<std::size_t>(d) * sizeof(float) + sizeof(int));
    const bool global_points = point_bytes > SharedBudget - label_bytes;
    const std::size_t shared_points = global_points ? 0 : point_bytes;
    const std::size_t remaining = SharedBudget - label_bytes - shared_points;
    const bool shared_partials = partial_bytes <= remaining &&
        (partial_bytes <= SharedBudget / 4 || k < WarpSize / 2);
    const std::size_t center_bytes = static_cast<std::size_t>(k) * d * sizeof(float);
    const bool cache_centers = prefix == 0 && d < CachedFeatureChunks * WarpSize && shared_partials &&
        center_bytes <= std::min(remaining - partial_bytes, SharedBudget / 4);

    const int points_per_block = WarpsPerBlock * points;
    const int needed = 1 + (n - 1) / points_per_block;
    const int target_points = prefix ? 64 : 128;
    const int block_floor = prefix && prefix < d ? 768 : 256;
    int blocks = std::min({needed, MaxBlocks, std::max(block_floor, 1 + (n - 1) / target_points)});
    const auto points_budget = global_points ? point_bytes : 0;
    if (points_budget) {
        blocks = static_cast<int>(std::min<std::size_t>(blocks, std::max<std::size_t>(1, PartialBudget / points_budget)));
    }
    const std::size_t budget_slots = std::max<std::size_t>(1, PartialBudget / partial_bytes);
    if (shared_partials) {
        blocks = static_cast<int>(std::min<std::size_t>(blocks, budget_slots));
    }
    // Dense per-block sums have one writer. When they would put too much
    // pressure on shared or global memory, merge only sums from a point tile
    // into a bounded set of global buffers.
    const int desired_slots = shared_partials ? blocks : (n < 32768 ? 16 : 32);
    int slots = static_cast<int>(std::min<std::size_t>(std::min(blocks, desired_slots), budget_slots));
    if (!shared_partials) {
        // A power of two makes selecting a shard a mask in the hot loop.
        int power = 1;
        while (power * 2 <= slots) {
            power *= 2;
        }
        slots = power;
    }
    const std::size_t shared_bytes = label_bytes + shared_points + (shared_partials ? partial_bytes : 0) +
        (cache_centers ? center_bytes : 0);
    return {lanes, points, prefix, blocks, slots, shared_bytes, shared_partials, cache_centers, global_points};
}

__device__ __forceinline__ void keep_closer(float distance, int center, float& best, int& winner)
{
    if (distance < best || (distance == best && center < winner)) {
        best = distance;
        winner = center;
    }
}

__device__ __forceinline__ float warp_sum(float value)
{
    #pragma unroll
    for (int gap = WarpSize / 2; gap > 0; gap /= 2) {
        value += __shfl_down_sync(FullWarpMask, value, gap);
    }
    return value;
}

__device__ __forceinline__ void warp_argmin(float& best, int& winner, int lane)
{
    #pragma unroll
    for (int gap = WarpSize / 2; gap > 0; gap /= 2) {
        const float distance = __shfl_down_sync(FullWarpMask, best, gap);
        const int center = __shfl_down_sync(FullWarpMask, winner, gap);
        if (lane + gap < WarpSize) {
            keep_closer(distance, center, best, winner);
        }
    }
    best = __shfl_sync(FullWarpMask, best, 0);
    winner = __shfl_sync(FullWarpMask, winner, 0);
}

__device__ int stage_and_assign_wide(const float* point, float* staged, const float* centers,
                                     int d, int k, int lane)
{
    // Every lane keeps a fixed-size register tile while comparing the
    // centers. Save those same coordinates for the block's update.
    float coordinates[CachedFeatureChunks];
    #pragma unroll
    for (int chunk = 0; chunk < CachedFeatureChunks; ++chunk) {
        const int feature = chunk * WarpSize + lane;
        coordinates[chunk] = point[feature];
        staged[feature] = coordinates[chunk];
    }
    const int tail = CachedFeatureChunks * WarpSize + lane;
    float tail_value = 0.0f;
    if (tail < d) {
        tail_value = point[tail];
        staged[tail] = tail_value;
    }
    for (std::int64_t f = tail + WarpSize; f < d; f += WarpSize) {
        staged[f] = point[f];
    }

    float best = CUDART_INF_F;
    int winner = 0;
    for (int c = 0; c < k; ++c) {
        const float* center = centers + static_cast<std::size_t>(c) * d;
        float distances[4] = {};
        #pragma unroll
        for (int chunk = 0; chunk < CachedFeatureChunks; ++chunk) {
            const int feature = chunk * WarpSize + lane;
            const float diff = coordinates[chunk] - __ldg(center + feature);
            distances[chunk % 4] = fmaf(diff, diff, distances[chunk % 4]);
        }
        if (tail < d) {
            const float diff = tail_value - __ldg(center + tail);
            distances[0] = fmaf(diff, diff, distances[0]);
        }
        for (std::int64_t f = tail + WarpSize; f < d; f += WarpSize) {
            const float diff = staged[f] - __ldg(center + f);
            distances[0] = fmaf(diff, diff, distances[0]);
        }
        const float sum = (distances[0] + distances[1]) + (distances[2] + distances[3]);
        const float distance = warp_sum(sum);
        if (lane == 0) {
            keep_closer(distance, c, best, winner);
        }
    }
    return winner;
}

__device__ int assign_by_features(const float* point, float own_value, const float* centers,
                                  std::size_t d, int k, int width, int lane)
{
    const int feature = lane & (width - 1);
    const unsigned mask = (FullWarpMask >> (WarpSize - width)) << (lane - feature);
    float best = CUDART_INF_F;
    int winner = 0;
    // For a short point one lane holds each coordinate through the entire scan.
    if (d <= static_cast<std::size_t>(width)) {
        for (int center = 0; center < k; ++center) {
            float value = 0.0f;
            if (feature < d) {
                const float diff = own_value - centers[center * d + feature];
                value = diff * diff;
            }
            for (int gap = width / 2; gap > 0; gap /= 2) {
                value += __shfl_down_sync(mask, value, gap, width);
            }
            if (feature == 0) {
                keep_closer(value, center, best, winner);
            }
        }
        return winner;
    }

    // Keep independent distance sums and reuse every staged coordinate across
    // a group of centers. The final group can contain fewer than four centers.
    for (std::int64_t first = 0; first < k; first += CentersPerLane) {
        const float* center = centers + first * d;
        float distances[CentersPerLane] = {};
        const int valid = min(static_cast<std::int64_t>(CentersPerLane), k - first);
        for (std::size_t f = lane; f < d; f += WarpSize) {
            const float x = f < WarpSize ? own_value : point[f];
            #pragma unroll
            for (int c = 0; c < CentersPerLane; ++c) {
                if (c < valid) {
                    const float diff = x - center[c * d + f];
                    distances[c] = fmaf(diff, diff, distances[c]);
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < CentersPerLane; ++c) {
            const float distance = warp_sum(distances[c]);
            if (lane == 0 && c < valid) {
                keep_closer(distance, static_cast<int>(first + c), best, winner);
            }
        }
    }
    return winner;
}

// These microtiles are sized by the number of points in a warp, not by the
// input shape. Each center load is shared by the points in the warp.
template <int Points>
__device__ void assign_short_points(float own_value, const float* packed, int d, int k,
                                    int width, int lane, int valid_points, int* labels)
{
    constexpr int Features = WarpSize / Points;
    float coordinates[Points][Features];
    float best[Points];
    int winners[Points] = {};
    #pragma unroll
    for (int p = 0; p < Points; ++p) {
        best[p] = CUDART_INF_F;
        #pragma unroll
        for (int f = 0; f < Features; ++f) {
            coordinates[p][f] = f < d ? __shfl_sync(FullWarpMask, own_value, p * width + f) : 0.0f;
        }
    }
    for (std::int64_t first = 0; first < k; first += WarpSize) {
        const std::int64_t center = first + lane;
        if (center < k) {
            float distances[Points] = {};
            #pragma unroll
            for (int f = 0; f < Features; ++f) {
                if (f < d) {
                    const float c = packed[static_cast<std::size_t>(f) * k + center];
                    #pragma unroll
                    for (int p = 0; p < Points; ++p) {
                        const float diff = coordinates[p][f] - c;
                        distances[p] = fmaf(diff, diff, distances[p]);
                    }
                }
            }
            #pragma unroll
            for (int p = 0; p < Points; ++p) {
                keep_closer(distances[p], static_cast<int>(center), best[p], winners[p]);
            }
        }
    }
    #pragma unroll
    for (int p = 0; p < Points; ++p) {
        warp_argmin(best[p], winners[p], lane);
        if (lane == 0) {
            labels[p] = p < valid_points ? winners[p] : -1;
        }
    }
}

__device__ __forceinline__ float complete_distance(const float* point, const float* center,
                                                    int d, int lane)
{
    float sum = 0.0f;
    for (int f = lane; f < d; f += WarpSize) {
        const float diff = point[f] - center[f];
        sum = fmaf(diff, diff, sum);
    }
    return __shfl_sync(FullWarpMask, warp_sum(sum), 0);
}

__device__ int assign_with_bounds(const float* point, const float* centers, const float* packed,
                                  int d, int k, int prefix, int lane)
{
    float best = CUDART_INF_F;
    float second = CUDART_INF_F;
    int winner = 0;
    const int subgroup = lane / RefinementLanes;
    const int within = lane % RefinementLanes;

    const int waves = 1 + (k - 1) / CentersPerWave;
    for (int wave = 0; wave < waves; ++wave) {
        const int first = wave * CentersPerWave;
        const int first_center = first + lane;
        const int wave_centers = min(k - first, CentersPerWave);
        const int valid = 1 + (wave_centers - 1) / WarpSize;
        const float* wave_data = packed + static_cast<std::size_t>(first) * prefix;
        float bounds[CentersPerLane] = {};
        if (wave_centers == CentersPerWave) {
            // A lane loads its four centers together and shares each point
            // coordinate among four independent distance accumulators.
            const auto* vectors = reinterpret_cast<const float4*>(wave_data) + lane;
            for (int feature = 0; feature < prefix; feature += FeatureTile) {
                #pragma unroll
                for (int f = 0; f < FeatureTile; ++f) {
                    const int coordinate = feature + f;
                    const float x = point[coordinate];
                    const float4 c = vectors[coordinate * WarpSize];
                    const float dx = x - c.x;
                    const float dy = x - c.y;
                    const float dz = x - c.z;
                    const float dw = x - c.w;
                    bounds[0] = fmaf(dx, dx, bounds[0]);
                    bounds[1] = fmaf(dy, dy, bounds[1]);
                    bounds[2] = fmaf(dz, dz, bounds[2]);
                    bounds[3] = fmaf(dw, dw, bounds[3]);
                }
            }
        } else {
            #pragma unroll
            for (int group = 0; group < CentersPerLane; ++group) {
                const int offset = group * WarpSize + lane;
                if (offset < wave_centers) {
                    const float* row = wave_data + offset;
                    for (int feature = 0; feature < prefix; feature += FeatureTile) {
                        #pragma unroll
                        for (int f = 0; f < FeatureTile; ++f) {
                            const int coordinate = feature + f;
                            const float diff = point[coordinate] - row[coordinate * wave_centers];
                            bounds[group] = fmaf(diff, diff, bounds[group]);
                        }
                    }
                }
            }
        }

        // The minimum lower bound in the first wave supplies a good upper
        // bound after one full distance. Subsequent waves reuse the winner.
        int seed = -1;
        if (first == 0) {
            float lower = CUDART_INF_F;
            seed = k;
            #pragma unroll
            for (int group = 0; group < CentersPerLane; ++group) {
                const int center = first_center + group * WarpSize;
                if (group < valid && center < k) {
                    keep_closer(bounds[group], static_cast<int>(center), lower, seed);
                }
            }
            warp_argmin(lower, seed, lane);
            if (seed < k) {
                const float distance = complete_distance(point, centers + static_cast<std::size_t>(seed) * d, d, lane);
                best = fminf(CUDART_INF_F, distance);
                winner = isfinite(distance) ? seed : 0;
            }
        }
        #pragma unroll
        for (int group = 0; group < CentersPerLane; ++group) {
            if (group >= valid) {
                break;
            }
            const int candidate = first_center + group * WarpSize;
            const float bound = bounds[group];
            unsigned active = __ballot_sync(FullWarpMask,
                candidate < k && candidate != seed && bound <= best + 1e-5f * fmaxf(1.0f, best));
            while (active) {
                const int first_lane = __ffs(active) - 1;
                active &= active - 1;
                const int second_lane = __ffs(active) - 1;
                active &= active - 1;
                const int source = subgroup == 0 ? first_lane : second_lane;
                const float lower = __shfl_sync(FullWarpMask, bound, max(source, 0));
                const bool refine = source >= 0 && lower <= best + 1e-5f * fmaxf(1.0f, best);
                float remaining = 0.0f;
                if (refine) {
                    const auto center = first + group * WarpSize + source;
                    const float* row = centers + static_cast<std::size_t>(center) * d;
                    for (int f = prefix + within; f < d; f += RefinementLanes) {
                        const float diff = point[f] - row[f];
                        remaining = fmaf(diff, diff, remaining);
                    }
                }
                #pragma unroll
                for (int gap = RefinementLanes / 2; gap > 0; gap /= 2) {
                    remaining += __shfl_down_sync(FullWarpMask, remaining, gap, RefinementLanes);
                }
                const float value = refine ? lower + remaining : CUDART_INF_F;
                #pragma unroll
                for (int part = 0; part < WarpSize / RefinementLanes; ++part) {
                    const float distance = __shfl_sync(FullWarpMask, value, part * RefinementLanes);
                    const int id = __shfl_sync(FullWarpMask, source, part * RefinementLanes);
                    if (id >= 0) {
                        second = fminf(second, fmaxf(best, distance));
                        keep_closer(distance, static_cast<int>(first + group * WarpSize + id), best, winner);
                    }
                }
            }
        }
    }

    // Re-evaluate close decisions with one reduction order. The slack in the
    // bound comparison admits these candidates despite FP32 rounding.
    if (isfinite(best) && second - best <= 2e-5f * fmaxf(1.0f, best)) {
        best = CUDART_INF_F;
        winner = 0;
        for (int center = 0; center < k; ++center) {
            const float distance = complete_distance(point, centers + static_cast<std::size_t>(center) * d, d, lane);
            keep_closer(distance, center, best, winner);
        }
    }
    return winner;
}

__device__ void accumulate_tile(float* sum, int* counts, const float* points, const int* labels,
                                int tile_points, int group, int feature, int width,
                                std::size_t d, int slots, unsigned shard)
{
    const int label = labels[group];
    if (label < 0) {
        return;
    }
    unsigned members = 0;
    for (int p = 0; p < tile_points; ++p) {
        members |= static_cast<unsigned>(labels[p] == label) << p;
    }
    if (__ffs(members) - 1 != group) {
        return;
    }
    const std::size_t slot = static_cast<std::size_t>(label) * slots + shard;
    for (std::size_t f = feature; f < d; f += width) {
        float total = 0.0f;
        for (auto left = members; left; left &= left - 1) {
            total += points[(__ffs(left) - 1) * d + f];
        }
        atomicAdd(sum + slot * d + f, total);
    }
    if (feature == 0) {
        atomicAdd(counts + slot, __popc(members));
    }
}

__global__ __launch_bounds__(AssignThreads, 8)
void assign_accumulate(const float* __restrict__ x, const float* __restrict__ centers,
                       const float* __restrict__ packed, float* partials, int* counts,
                       float* point_workspace, int n, std::size_t d, int k, Tiling tiling)
{
    extern __shared__ float workspace[];
    const int thread = threadIdx.x;
    const int warp = thread / WarpSize;
    const int lane = thread % WarpSize;
    const int width = tiling.lanes_per_point;
    const int warp_points = tiling.points_per_warp;
    const int tile_points = WarpsPerBlock * warp_points;
    const int warp_base = warp * warp_points;
    const int point_in_warp = lane >> (__ffs(width) - 1);
    const int point_in_tile = warp_base + point_in_warp;
    const int feature = lane & (width - 1);
    const unsigned shard = blockIdx.x & (tiling.slots - 1);
    const std::size_t tile_coordinates = tile_points * d;
    const bool wide = !tiling.prefix && d >= CachedFeatureChunks * WarpSize;
    auto* labels = reinterpret_cast<int*>(workspace);
    float* points = point_workspace ? point_workspace + blockIdx.x * tile_coordinates
                                    : workspace + tile_points;
    float* block_sums = workspace + tile_points + (point_workspace ? 0 : tile_coordinates);
    const std::size_t coordinates = k * d;
    auto* block_counts = reinterpret_cast<int*>(block_sums + (tiling.shared_partials ? coordinates : 0));
    const float* direct_centers = centers;

    if (tiling.shared_partials) {
        for (std::size_t i = thread; i < coordinates; i += AssignThreads) {
            block_sums[i] = 0.0f;
        }
        for (std::int64_t i = thread; i < k; i += AssignThreads) {
            block_counts[i] = 0;
        }
        if (tiling.cache_centers) {
            auto* cached = reinterpret_cast<float*>(block_counts + k);
            for (std::size_t i = thread; i < coordinates; i += AssignThreads) {
                cached[i] = centers[i];
            }
            direct_centers = cached;
        }
        __syncthreads();
    }

    for (std::int64_t base = blockIdx.x * tile_points; base < n; base += gridDim.x * tile_points) {
        const std::int64_t point_id = base + point_in_tile;
        const bool valid = point_in_warp < warp_points && point_id < n;
        float own_value = 0.0f;
        if (!wide && valid && feature < d) {
            own_value = x[point_id * d + feature];
            points[point_in_tile * d + feature] = own_value;
            for (std::size_t f = feature + width; f < d; f += width) {
                points[point_in_tile * d + f] = x[point_id * d + f];
            }
        }

        if (tiling.prefix && tiling.prefix == d) {
            const int valid_points = max(0, static_cast<int>(min(static_cast<std::int64_t>(warp_points),
                                                  n - base - warp_base)));
            if (valid_points) {
                if (warp_points == MaxPointsPerWarp) {
                    assign_short_points<MaxPointsPerWarp>(own_value, packed, d, k, width, lane,
                                                          valid_points, labels + warp_base);
                } else if (warp_points == 2) {
                    assign_short_points<2>(own_value, packed, d, k, width, lane, valid_points, labels + warp_base);
                } else {
                    assign_short_points<1>(own_value, packed, d, k, width, lane, valid_points, labels + warp_base);
                }
            } else if (lane < warp_points) {
                labels[warp_base + lane] = -1;
            }
        } else {
            int label = -1;
            if (valid) {
                float* point = points + point_in_tile * d;
                if (wide) {
                    label = stage_and_assign_wide(x + point_id * d, point, centers, d, k, lane);
                } else {
                    if (d > width) {
                        __syncwarp();
                    }
                    label = tiling.prefix ? assign_with_bounds(point, centers, packed, d, k, tiling.prefix, lane)
                                          : assign_by_features(point, own_value, direct_centers, d, k, width, lane);
                }
            }
            if (point_in_warp < warp_points && feature == 0) {
                labels[point_in_tile] = label;
            }
        }
        __syncthreads();

        if (tiling.shared_partials) {
            // Each feature has one writer, even when multiple points picked
            // the same center. No shared atomics are needed.
            for (int p = 0; p < tile_points; ++p) {
                const int label = labels[p];
                if (label >= 0) {
                    for (std::size_t f = thread; f < d; f += AssignThreads) {
                        block_sums[label * d + f] += points[p * d + f];
                    }
                    if (thread == 0) {
                        ++block_counts[label];
                    }
                }
            }
        } else if (point_in_warp < warp_points) {
            accumulate_tile(partials, counts, points, labels, tile_points, point_in_tile,
                            feature, width, d, tiling.slots, shard);
        }
        __syncthreads();
    }

    if (tiling.shared_partials) {
        for (std::size_t i = thread; i < coordinates; i += AssignThreads) {
            const auto label = i / d;
            const auto slot = label * tiling.slots + blockIdx.x;
            partials[slot * d + i % d] = block_sums[i];
        }
        for (std::int64_t label = thread; label < k; label += AssignThreads) {
            counts[label * tiling.slots + blockIdx.x] = block_counts[label];
        }
    }
}

__device__ __forceinline__ std::size_t packed_index(std::size_t center, std::size_t feature,
                                                    std::size_t d, int k, int prefix)
{
    if (prefix == d) {
        return feature * k + center;
    }
    const auto start = center / CentersPerWave * CentersPerWave;
    const auto offset = center - start;
    const auto wave_centers = min(static_cast<std::size_t>(k) - start, static_cast<std::size_t>(CentersPerWave));
    const auto column = wave_centers == CentersPerWave
        ? (offset % WarpSize) * CentersPerLane + offset / WarpSize
        : offset;
    return start * prefix + feature * wave_centers + column;
}

__global__ void pack_centers(const float* centers, float* packed, std::size_t d, int k, int prefix)
{
    const std::size_t size = static_cast<std::size_t>(prefix) * k;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
        const auto center = i % k;
        const auto feature = i / k;
        packed[packed_index(center, feature, d, k, prefix)] = centers[center * d + feature];
    }
}

__global__ void finalize_centroids(float* partials, int* counts, const float* previous,
                                   float* centers, float* packed, std::size_t d, int k,
                                   int prefix, int slots, int width, std::size_t feature_tiles,
                                   std::size_t tiles, bool clear)
{
    __shared__ float sums[FinalizeThreads];
    __shared__ int sizes[FinalizeThreads];
    const int thread = threadIdx.x;
    const int group = thread / width;
    const int lane = thread % width;
    const int groups = FinalizeThreads / width;
    for (std::size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const std::size_t cluster = tile / feature_tiles;
        const std::size_t feature = (tile % feature_tiles) * width + lane;
        float sum = 0.0f;
        int count = 0;
        for (int slot = group; slot < slots; slot += groups) {
            const std::size_t partial = cluster * slots + slot;
            if (feature < d) {
                const std::size_t i = partial * d + feature;
                sum += partials[i];
                if (clear) {
                    partials[i] = 0.0f;
                }
            }
            if (lane == 0) {
                count += counts[partial];
                if (clear && feature_tiles == 1) {
                    counts[partial] = 0;
                }
            }
        }
        sums[thread] = sum;
        if (lane == 0) {
            sizes[group] = count;
        }
        __syncthreads();
        if (group == 0 && feature < d) {
            sum = 0.0f;
            count = 0;
            for (int g = 0; g < groups; ++g) {
                sum += sums[g * width + lane];
                count += sizes[g];
            }
            const std::size_t i = cluster * d + feature;
            const float value = count > 0 ? sum / count : previous[i];
            centers[i] = value;
            if (feature < prefix) {
                packed[packed_index(cluster, feature, d, k, prefix)] = value;
            }
        }
        __syncthreads();
    }
}

}  // namespace

extern "C" void fused_kmeans_workspace(int n, int d, int k, int* slots,
                                       std::size_t* staged_size, std::size_t* packed_size)
{
    const auto tiling = choose_tiling(n, d, k);
    *slots = tiling.slots;
    const std::size_t staged_per_block = static_cast<std::size_t>(WarpsPerBlock) * tiling.points_per_warp * d;
    *staged_size = tiling.global_points ? tiling.blocks * staged_per_block : 0;
    *packed_size = static_cast<std::size_t>(tiling.prefix) * k;
}

extern "C" int fused_kmeans_fit(const float* x, const float* initial, float* centers,
                                float* partials, int* counts, float* staged, float* packed,
                                int n, int d, int k, int iterations, cudaStream_t stream)
{
    const auto tiling = choose_tiling(n, d, k);
    const bool clear = !tiling.shared_partials;
    const auto total_slots = static_cast<std::size_t>(k) * tiling.slots;
    const auto count_bytes = total_slots * sizeof(int);
    const int width = power_of_two_at_least(d, clear ? FinalizeThreads / 2 : WarpSize);
    const std::size_t feature_tiles = 1 + (d - 1) / width;
    const std::size_t tiles = k * feature_tiles;
    const int finalize_blocks = static_cast<int>(std::min<std::size_t>(tiles, MaxFinalizeBlocks));
    if (packed) {
        const auto size = static_cast<std::size_t>(tiling.prefix) * k;
        const auto blocks = std::min<std::size_t>((size + AssignThreads - 1) / AssignThreads, MaxBlocks);
        pack_centers<<<blocks, AssignThreads, 0, stream>>>(initial, packed, d, k, tiling.prefix);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) {
            return status;
        }
    }
    if (clear) {
        const auto status = cudaMemsetAsync(partials, 0, total_slots * d * sizeof(float), stream);
        if (status != cudaSuccess) {
            return status;
        }
    }
    const float* previous = initial;
    for (int i = 0; i < iterations; ++i) {
        if (clear && (i == 0 || feature_tiles > 1)) {
            const auto status = cudaMemsetAsync(counts, 0, count_bytes, stream);
            if (status != cudaSuccess) {
                return status;
            }
        }
        assign_accumulate<<<tiling.blocks, AssignThreads, tiling.shared_bytes, stream>>>(
            x, previous, packed, partials, counts, staged, n, d, k, tiling);
        auto status = cudaGetLastError();
        if (status != cudaSuccess) {
            return status;
        }
        finalize_centroids<<<finalize_blocks, FinalizeThreads, 0, stream>>>(
            partials, counts, previous, centers, packed, d, k, tiling.prefix, tiling.slots,
            width, feature_tiles, tiles, clear);
        status = cudaGetLastError();
        if (status != cudaSuccess) {
            return status;
        }
        previous = centers;
    }
    return cudaSuccess;
}
