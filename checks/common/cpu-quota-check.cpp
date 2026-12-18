// Checks the CPU quota the library reads from a Linux process's control groups, on folders made to stand for / as a
// container shows it: cgroup v2 with and without a cgroup namespace, a subtree mounted without one, cgroup v1, and
// groups that set no quota. It reads no reference and runs on any system.
//
// usage: cpu-quota-check

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "cpu-quota.h"

namespace {

namespace fs = std::filesystem;

/** A layout: the files under / that it writes, and the CPUs the quota must come to. */
struct Case {
    const char * name;
    std::vector<std::pair<std::string, std::string>> files;
    std::optional<int> cpus;
};

const char * const V2_MOUNT = "30 25 0:26 / /sys/fs/cgroup rw,nosuid - cgroup2 cgroup2 rw\n";

const std::vector<Case> CASES = {
    {"cgroup v2 in a namespace, a quota of 17 CPUs",
     {{"proc/self/cgroup", "0::/\n"}, {"proc/self/mountinfo", V2_MOUNT}, {"sys/fs/cgroup/cpu.max", "1700000 100000\n"}},
     17},
    {"cgroup v2 in a namespace, no quota",
     {{"proc/self/cgroup", "0::/\n"}, {"proc/self/mountinfo", V2_MOUNT}, {"sys/fs/cgroup/cpu.max", "max 100000\n"}},
     std::nullopt},
    {"cgroup v2 in a namespace, a group of 2 CPUs in one of 8",
     {{"proc/self/cgroup", "0::/worker\n"},
      {"proc/self/mountinfo", V2_MOUNT},
      {"sys/fs/cgroup/cpu.max", "800000 100000\n"},
      {"sys/fs/cgroup/worker/cpu.max", "200000 100000\n"}},
     2},
    {"cgroup v2 without a namespace, the container's subtree mounted, a group of 2 CPUs in one of 8",
     {{"proc/self/cgroup", "0::/docker/container/worker\n"},
      {"proc/self/mountinfo", "30 25 0:26 /docker/container /sys/fs/cgroup rw,nosuid - cgroup2 cgroup2 rw\n"},
      {"sys/fs/cgroup/cpu.max", "800000 100000\n"},
      {"sys/fs/cgroup/worker/cpu.max", "200000 100000\n"}},
     2},
    {"cgroup v1 without a namespace, the container's group mounted, a quota of 13.6 CPUs",
     {{"proc/self/cgroup", "5:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n1:name=systemd:/docker/abc\n"},
      {"proc/self/mountinfo",
       "40 30 0:35 /docker/abc /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n"
       "41 30 0:36 /docker/abc /sys/fs/cgroup/cpu,cpuacct rw - cgroup cgroup rw,cpu,cpuacct\n"},
      {"sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", "1360000\n"},
      {"sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us", "100000\n"},
      {"sys/fs/cgroup/memory/cpu.cfs_quota_us", "100000\n"},
      {"sys/fs/cgroup/memory/cpu.cfs_period_us", "100000\n"}},
     13},
    {"cgroup v1, no quota",
     {{"proc/self/cgroup", "4:cpu,cpuacct:/\n"},
      {"proc/self/mountinfo", "41 30 0:36 / /sys/fs/cgroup/cpu,cpuacct rw - cgroup cgroup rw,cpu,cpuacct\n"},
      {"sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", "-1\n"},
      {"sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us", "100000\n"}},
     std::nullopt},
    {"cgroup v2, half a CPU",
     {{"proc/self/cgroup", "0::/\n"}, {"proc/self/mountinfo", V2_MOUNT}, {"sys/fs/cgroup/cpu.max", "50000 100000\n"}},
     1},
};

std::string shown(const std::optional<int> & cpus) {
    return cpus ? std::to_string(*cpus) : "none";
}

}  // namespace

int main() {
    const fs::path base = fs::temp_directory_path() / "speech-cpu-quota-check";
    int failed = 0;
    for (const Case & c : CASES) {
        fs::remove_all(base);
        for (const auto & [path, text] : c.files) {
            const fs::path file = base / path;
            fs::create_directories(file.parent_path());
            std::ofstream(file) << text;
        }
        const std::optional<int> cpus = cpu_quota(base.string());
        const bool ok = cpus == c.cpus;
        std::printf("%s  %s: %s CPUs, %s expected\n", ok ? "ok  " : "FAIL", c.name, shown(cpus).c_str(),
                    shown(c.cpus).c_str());
        failed += ok ? 0 : 1;
    }
    fs::remove_all(base);
    if (failed) {
        std::printf("%d of %zu layouts give another quota\n", failed, CASES.size());
        return 1;
    }
    std::printf("every layout gives its quota\n");
    return 0;
}
