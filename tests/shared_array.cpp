#include "shared_array.h"
#include <stdexcept>

using namespace GTSim;
void require(bool condition) { if (!condition) throw std::runtime_error("shared array invariant failed"); }
int main() {
    SharedArray<int> a, b, c;
    {
        ArrayPool<int> pool;
        a = pool.get({1, 2, 3}); b = pool.get({1, 2, 3}); c = pool.get({1, 2, 4});
        require(&a[0] == &b[0] && &a[0] != &c[0]);
    }
    // Pool destruction, source destruction and builder mutation cannot affect peers.
    b.push_back(4);
    require(a.size() == 3 && b.size() == 4 && &a[0] != &b[0]);
    c = a; a.clear(); require(c.size() == 3 && c[2] == 3);
    ArrayPool<int> pool;
    a = pool.get({1, 2, 3}); c = pool.get({1, 2, 3});
    require(&a[0] == &c[0]);
    a = std::vector<int>{8}; require(c[0] == 1 && a[0] == 8);
    require(pool.get({}).empty());
}
