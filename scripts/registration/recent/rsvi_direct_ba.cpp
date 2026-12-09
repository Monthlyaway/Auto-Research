// Small C ABI for a direct call to the pinned release's nonminimal solver.
#include <algorithm>
#include <cstddef>
#include <vector>
#include "estimators/solver_rs_essential_matrix_bundle_adjustment.h"

extern "C" int rsvi_direct_ba(const double* ac, int count, const double* start,
                              double fy_over_height, double* output) {
    if (count < 6) return 0;
    try {
        const DataMatrix matches = Eigen::Map<const DataMatrix>(ac, count, 12);
        std::vector<superansac::models::Model> models(1);
        models.front().getMutableData() = Eigen::Map<const DataMatrix>(start, 8, 3);
        superansac::estimator::solver::RSEssentialMatrixBundleAdjustmentSolver solver(fy_over_height, 50, 1.);
        if (!solver.estimateModel(matches, nullptr, count, models)) return 0;
        const auto& result = models.front().getData();
        if (result.rows() != 8 || result.cols() != 3 || !result.allFinite()) return 0;
        Eigen::Map<DataMatrix> target(output, 8, 3);
        target = result;
        return 1;
    } catch (...) {
        return -1;
    }
}
