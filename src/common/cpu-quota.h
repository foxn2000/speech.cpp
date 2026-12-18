#pragma once

#include <optional>
#include <string>

/**
 * The whole CPUs of time a Linux process's control groups allow it, at least 1, or none where none of the groups it
 * can see sets a quota: cgroup v2's cpu.max or v1's cpu.cfs_quota_us over cpu.cfs_period_us, the least of its group's
 * and its ancestors', read where /proc/self/mountinfo says each cgroup file system is mounted. `root` is the folder
 * that stands for /, empty for the running system.
 */
std::optional<int> cpu_quota(const std::string & root = "");
