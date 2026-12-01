#pragma once

namespace GTSim {
// Only capacity failures apply to every request sharing an admission group.
// Address conflicts and deadlines must not turn into head-of-line blocking.
enum class Admission {
    Accepted,
    IngressFull,
    InflightFull,
    AtomicSlotsFull,
    AddressConflict,
    IssueLimit,
    NotReady,
    Unavailable
};

inline bool capacity_blocked(Admission result) {
    return result == Admission::IngressFull || result == Admission::InflightFull ||
           result == Admission::AtomicSlotsFull;
}
} // namespace GTSim
