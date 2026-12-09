"""Add post-solve data export and resumable scene seeds to the pinned C++ benchmark."""
from hashlib import sha256
from pathlib import Path
import sys

src, dst = map(Path, sys.argv[1:])
assert sha256(src.read_bytes()).hexdigest() == "8b1039815cf399fafa16641dfd3cedef6ef4ab2fa918205b6299e21484a0d6f5"
s = src.read_text()


def replace(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


replace("#include <iostream>", """#include <iostream>
#include <fstream>
#include <iomanip>
#include <filesystem>
#include <cstdlib>""")
replace("Result run_superansac(", """Eigen::MatrixXd archived_model;
Result run_superansac(""")
replace("    auto [minSolver,", "    archived_model.resize(0,0);\n    auto [minSolver,")
replace("    double cos_r =", """    archived_model = ransac.getBestModel().getData();
    double cos_r =""")
replace("            std::mt19937 rng(base_seed + trial);", """            int offset = std::getenv("RSVI_TRIAL_OFFSET") ? std::stoi(std::getenv("RSVI_TRIAL_OFFSET")) : 0;
            int scene_trial = trial + offset;
            std::mt19937 rng(base_seed + scene_trial);""")
replace("            std::cout << method_out", """            if (method == "ac_rs_7direct" && std::getenv("RSVI_SCENE_DIR")) {
                auto dir = std::filesystem::path(std::getenv("RSVI_SCENE_DIR")) / exp_name;
                std::filesystem::create_directories(dir);
                auto path = dir / (std::to_string(param_val) + "-" + std::to_string(scene_trial) + ".txt");
                std::ofstream out(path.string() + ".partial");
                out.exceptions(std::ios::failbit | std::ios::badbit);
                out << std::setprecision(17) << scene.data.rows() << " " << archived_model.rows() << "\\n"
                    << scene.R_gt << "\\n" << scene.t_gt.transpose() << "\\n";
                if (archived_model.rows()) out << archived_model << "\\n";
                out << scene.data << "\\n";
                out.close();
                std::filesystem::rename(path.string() + ".partial", path);
            }
            std::cout << method_out""")
replace('<< param_val << "," << trial', '<< param_val << "," << scene_trial')
dst.write_text(s)
