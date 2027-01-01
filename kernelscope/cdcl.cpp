// A small conflict-driven SAT solver (watched literals, first-UIP learning, activity order, Luby restarts).
// It runs on the CPU and has two jobs: checking the answers of examples/sat.comp and deciding the
// questions prove.py asks.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>

namespace {
typedef int Lit;  // 2 * variable + negated
struct Clause {
    std::vector<Lit> lits;
    float act = 0;
    bool learnt = false, dead = false;
};
struct Watch {
    int clause;
    Lit other;
};

struct Solver {
    std::vector<Clause> db;
    std::vector<std::vector<Watch>> watch;
    std::vector<int8_t> val, phase, seen;  // val by literal: 1 true, -1 false, 0 unset
    std::vector<int> level, reason, trail, limits, heap, place;
    std::vector<double> act;
    size_t head = 0;
    double bump = 1;
    float cbump = 1;
    int learnts = 0;
    bool ok = true;

    explicit Solver(int n) : watch(2 * n), val(2 * n, 0), phase(n, 0), seen(n, 0), level(n, 0), reason(n, -1), place(n, -1), act(n, 0) {
        for (int v = 0; v < n; v++) push(v);
    }
    // ---- heap of unassigned variables, most active first
    bool above(int a, int b) { return act[a] > act[b]; }
    void up(int i) {
        int v = heap[i];
        while (i && above(v, heap[(i - 1) / 2])) heap[i] = heap[(i - 1) / 2], place[heap[i]] = i, i = (i - 1) / 2;
        heap[i] = v, place[v] = i;
    }
    void down(int i) {
        int v = heap[i], n = (int)heap.size();
        for (int c; (c = 2 * i + 1) < n; i = c) {
            if (c + 1 < n && above(heap[c + 1], heap[c])) c++;
            if (!above(heap[c], v)) break;
            heap[i] = heap[c], place[heap[i]] = i;
        }
        heap[i] = v, place[v] = i;
    }
    void push(int v) {
        if (place[v] >= 0) return;
        place[v] = (int)heap.size(), heap.push_back(v), up(place[v]);
    }
    int pop() {
        int v = heap[0], last = heap.back();
        heap.pop_back(), place[v] = -1;
        if (!heap.empty()) heap[0] = last, place[last] = 0, down(0);
        return v;
    }
    void warm(int v) {
        if ((act[v] += bump) > 1e100) {
            for (double& a : act) a *= 1e-100;
            bump *= 1e-100;
        }
        if (place[v] >= 0) up(place[v]);
    }
    // ---- assignments
    void set(Lit l, int why) {
        val[l] = 1, val[l ^ 1] = -1, level[l >> 1] = (int)limits.size(), reason[l >> 1] = why, trail.push_back(l);
    }
    void undo(int to) {
        if ((int)limits.size() <= to) return;
        for (size_t i = trail.size(); i-- > (size_t)limits[to];) {
            Lit l = trail[i];
            val[l] = val[l ^ 1] = 0, phase[l >> 1] = l & 1, push(l >> 1);
        }
        trail.resize(limits[to]), limits.resize(to), head = trail.size();
    }
    void attach(int c) {
        auto& l = db[c].lits;
        watch[l[0]].push_back({c, l[1]}), watch[l[1]].push_back({c, l[0]});
    }
    void add(std::vector<Lit> l) {
        std::sort(l.begin(), l.end());
        l.erase(std::unique(l.begin(), l.end()), l.end());
        for (size_t i = 0; i + 1 < l.size(); i++)
            if (l[i] == (l[i + 1] ^ 1)) return;
        std::vector<Lit> k;
        for (Lit x : l) {
            if (val[x] == 1) return;
            if (!val[x]) k.push_back(x);
        }
        if (k.empty()) ok = false;
        else if (k.size() == 1) set(k[0], -1), ok = propagate() < 0;
        else db.push_back({k}), attach((int)db.size() - 1);
    }
    int propagate() {
        while (head < trail.size()) {
            Lit f = trail[head++] ^ 1;
            auto& ws = watch[f];
            size_t i = 0, j = 0;
            while (i < ws.size()) {
                Watch w = ws[i++];
                if (val[w.other] == 1) { ws[j++] = w; continue; }
                Clause& c = db[w.clause];
                if (c.dead) continue;
                auto& l = c.lits;
                if (l[0] == f) std::swap(l[0], l[1]);
                if (val[l[0]] == 1) { ws[j++] = {w.clause, l[0]}; continue; }
                bool moved = false;
                for (size_t k = 2; k < l.size(); k++)
                    if (val[l[k]] != -1) {
                        std::swap(l[1], l[k]), watch[l[1]].push_back({w.clause, l[0]}), moved = true;
                        break;
                    }
                if (moved) continue;
                ws[j++] = w;
                if (val[l[0]] == -1) {
                    while (i < ws.size()) ws[j++] = ws[i++];
                    ws.resize(j);
                    return w.clause;
                }
                set(l[0], w.clause);
            }
            ws.resize(j);
        }
        return -1;
    }
    int learn(int c, std::vector<Lit>& out) {
        out.assign(1, 0);
        int open = 0;
        size_t i = trail.size();
        Lit p = -1;
        std::vector<int> mark;
        do {
            if (db[c].learnt && (db[c].act += cbump) > 1e20f) {
                for (Clause& x : db) x.act *= 1e-20f;
                cbump *= 1e-20f;
            }
            for (Lit q : db[c].lits) {
                int v = q >> 1;
                if (q == p || seen[v] || !level[v]) continue;
                seen[v] = 1, mark.push_back(v), warm(v);
                if (level[v] == (int)limits.size()) open++;
                else out.push_back(q);
            }
            while (!seen[trail[--i] >> 1]) {}
            p = trail[i], c = reason[p >> 1], seen[p >> 1] = 0;
        } while (--open > 0);
        out[0] = p ^ 1;
        size_t n = 1;  // drop literals that the others already imply
        for (size_t k = 1; k < out.size(); k++) {
            int r = reason[out[k] >> 1];
            bool keep = r < 0;
            if (!keep)
                for (Lit q : db[r].lits)
                    if (q != (out[k] ^ 1) && !seen[q >> 1] && level[q >> 1]) { keep = true; break; }
            if (keep) out[n++] = out[k];
        }
        out.resize(n);
        for (int v : mark) seen[v] = 0;
        int back = 0;
        for (size_t k = 1; k < out.size(); k++)
            if (level[out[k] >> 1] > back) back = level[out[k] >> 1], std::swap(out[1], out[k]);
        return back;
    }
    void forget() {
        std::vector<float> a;
        for (Clause& c : db)
            if (c.learnt && !c.dead) a.push_back(c.act);
        std::nth_element(a.begin(), a.begin() + a.size() / 2, a.end());
        float mid = a[a.size() / 2];
        for (size_t k = 0; k < db.size(); k++) {
            Clause& c = db[k];
            if (!c.learnt || c.dead || c.lits.size() < 3 || c.act >= mid) continue;
            Lit l = c.lits[0];
            if (val[l] == 1 && reason[l >> 1] == (int)k) continue;
            c.dead = true, std::vector<Lit>().swap(c.lits), learnts--;
        }
        for (auto& ws : watch) ws.erase(std::remove_if(ws.begin(), ws.end(), [&](const Watch& w) { return db[w.clause].dead; }), ws.end());
    }
    static int luby(int i) {
        int k = 1;
        while ((1 << k) - 1 < i) k++;
        return (1 << k) - 1 == i ? 1 << (k - 1) : luby(i - (1 << (k - 1)) + 1);
    }
    int solve(const std::vector<Lit>& assume, int64_t budget, double seconds) {
        if (!ok) return 20;
        const auto start = std::chrono::steady_clock::now();
        unsigned steps = 0;
        int round = 1, left = 100, cap = 4000 + (int)db.size() / 3;
        std::vector<Lit> out;
        while (true) {
            if (++steps % 128 == 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > seconds) return 0;
            int c = propagate();
            if (c >= 0) {
                if (limits.empty()) return 20;
                if (budget-- <= 0) return 0;
                int back = learn(c, out);
                undo(back);
                if (out.size() == 1) set(out[0], -1);
                else {
                    db.push_back({out, cbump, true}), attach((int)db.size() - 1), learnts++;
                    set(out[0], (int)db.size() - 1);
                }
                bump /= 0.95, cbump /= 0.999f, left--;
                continue;
            }
            if (left <= 0) left = 100 * luby(++round), undo(0);
            if (learnts > cap) forget(), cap += cap / 10;
            Lit next = -1;
            while (limits.size() < assume.size()) {
                Lit a = assume[limits.size()];
                if (val[a] == -1) return 20;
                if (!val[a]) { next = a; break; }
                limits.push_back((int)trail.size());
            }
            while (next < 0) {
                if (heap.empty()) return 10;
                int v = pop();
                if (!val[2 * v]) next = 2 * v + phase[v];
            }
            limits.push_back((int)trail.size());
            set(next, -1);
        }
    }
};
}  // namespace

// Clauses are literals 2 * variable + negated, each clause ended by -1. Returns 10 (solution in `model`),
// 20 (no solution) or 0 (gave up after `budget` contradictions or `seconds`).
extern "C" int cdcl_solve(int vars, const int32_t* lits, int64_t n, const int32_t* assume, int assumed, int64_t budget, double seconds, uint8_t* model) {
    Solver s(vars);
    std::vector<Lit> c;
    for (int64_t i = 0; i < n && s.ok; i++) {
        if (lits[i] < 0) s.add(c), c.clear();
        else c.push_back(lits[i]);
    }
    int r = s.solve({assume, assume + assumed}, budget, seconds);
    if (r == 10)
        for (int v = 0; v < vars; v++) model[v] = s.val[2 * v] == 1;
    return r;
}
