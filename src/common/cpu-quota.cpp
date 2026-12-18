#include "cpu-quota.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

namespace {

/** A cgroup file system as /proc/self/mountinfo lists it: the group it shows at its top, and where it is mounted. */
struct Mount {
    std::string root;
    std::string point;
    bool unified;
};

std::optional<std::string> read_line(const std::string & path) {
    std::ifstream f(path);
    std::string line;
    if (!f || !std::getline(f, line)) return std::nullopt;
    return line;
}

bool has_option(const std::string & options, const std::string & option) {
    return ("," + options + ",").find("," + option + ",") != std::string::npos;
}

/**
 * The cgroup v2 file systems and the v1 ones of the cpu controller. A line of mountinfo is "ID PARENT MAJOR:MINOR ROOT
 * POINT OPTIONS [TAGS...] - TYPE SOURCE SUPER_OPTIONS"; a container without a cgroup namespace mounts its own group,
 * whose ROOT is the host's path of it, so a group's path must be read beneath ROOT.
 */
std::vector<Mount> cgroup_mounts(const std::string & root) {
    std::vector<Mount> out;
    std::ifstream f(root + "/proc/self/mountinfo");
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream in(line);
        std::vector<std::string> fields;
        for (std::string field; in >> field;) fields.push_back(field);
        const auto dash = std::find(fields.begin(), fields.end(), "-");
        if (fields.size() < 5 || dash == fields.end() || fields.end() - dash < 4) continue;
        const std::string & type = dash[1];
        if (type == "cgroup2") out.push_back({fields[3], fields[4], true});
        else if (type == "cgroup" && has_option(dash[3], "cpu")) out.push_back({fields[3], fields[4], false});
    }
    return out;
}

/** The CPUs a group's own files allow, or none where it sets no quota. */
std::optional<double> group_quota(const std::string & folder, bool unified) {
    if (unified) {
        const auto max = read_line(folder + "/cpu.max");
        if (!max) return std::nullopt;
        std::istringstream in(*max);
        std::string quota;
        double period = 0;
        if (!(in >> quota >> period) || quota == "max" || period <= 0) return std::nullopt;
        return std::atof(quota.c_str()) / period;
    }
    const auto quota = read_line(folder + "/cpu.cfs_quota_us"), period = read_line(folder + "/cpu.cfs_period_us");
    if (!quota || !period) return std::nullopt;
    const double q = std::atof(quota->c_str()), p = std::atof(period->c_str());
    if (q <= 0 || p <= 0) return std::nullopt;
    return q / p;
}

}  // namespace

std::optional<int> cpu_quota(const std::string & root) {
    const std::vector<Mount> mounts = cgroup_mounts(root);
    std::optional<double> least;
    std::ifstream groups(root + "/proc/self/cgroup");
    std::string line;
    while (std::getline(groups, line)) {
        const size_t first = line.find(':'), second = line.find(':', first + 1);
        if (first == std::string::npos || second == std::string::npos) continue;
        const std::string controllers = line.substr(first + 1, second - first - 1);
        const bool unified = controllers.empty();
        if (!unified && !has_option(controllers, "cpu")) continue;
        const std::string group = line.substr(second + 1);
        for (const Mount & mount : mounts) {
            if (mount.unified != unified) continue;
            const std::string top = mount.root == "/" ? "" : mount.root;
            if (!top.empty() && group != top && group.compare(0, top.size() + 1, top + "/") != 0) continue;
            // The group's path below the mount's top, walked up to the top: a group above it is not mounted here.
            for (std::string below = group.substr(top.size());; below = below.substr(0, below.rfind('/'))) {
                if (below == "/") below.clear();
                const auto cpus = group_quota(root + mount.point + below, unified);
                if (cpus && (!least || *cpus < *least)) least = cpus;
                if (below.empty()) break;
            }
        }
    }
    if (!least) return std::nullopt;
    return std::max(1, (int) *least);
}
