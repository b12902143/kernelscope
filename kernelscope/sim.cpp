// Cycle-by-cycle model of the processor in arXiv:2403.00045.
//
// Threads share one pipeline by time multiplexing. In every cycle each resident thread runs exactly one
// instruction. Reads finish within the cycle. A word written to global memory can be read back only after
// `write_cycles`. Registers, stack and shared memory are volatile and readable in the next cycle.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

enum Op { ADD, SUB, AND, OR, XOR, SHL, SHR, SAR, MULLO, MULHI, SETEQ, SETNE, SETLTU, SETLEU, SETLTS, SETLES, MOV, SEL, POPC, CTZ, CLZ,
          ADC, SBB, GETB, SR, LD, ST, UDIV, UREM, ATOM, BAR, BR, BNZ, BZ, RET };
enum Atomic { IADD, ISUB, UMIN, UMAX, SMIN, SMAX, AAND, AOR, AXOR, XCHG, CAS };
enum Kind { STACK, BUFFER, SHARED };

struct Ins {
    int32_t op, sub, seg, imm, target, wide, dst[2], src[6], is_reg;
};
struct Config {
    uint32_t groups[3], local[3];
    int32_t threads, write_cycles, div_cycles, registers, barriers;
    uint64_t max_cycles;
};
struct Totals {
    uint64_t cycles, instructions, writes, rewrites, invocations, bucket_cycles;
};
struct Thread {
    int pc = -1;
    bool flag = false, at_barrier = false, dividing = false;
    uint64_t ready = 0;  // next cycle in which it may issue
    uint64_t begin = 0;
    uint32_t deepest = 0;  // most rounds of any loop
    int group = 0;
    uint32_t ids[10];
    std::vector<uint16_t> reg, stack;
    std::vector<uint32_t> rounds;
};
struct Group {
    uint64_t id = ~0ull;
    int left = 0, waiting = 0;
    std::vector<std::vector<uint16_t>> shared;
};

static const int BUCKETS = 240;

extern "C" int ks_run(const Ins* code, int ncode, int nseg, uint16_t** mem, const uint64_t* words, const int32_t* kind, const int32_t* written,
                      const Config* cfg, uint64_t* count, uint64_t* busy, uint64_t* wait, uint32_t* probe, double* timeline, uint32_t* cost, uint32_t* deepest, uint32_t** owner, Totals* out, char* err) {
    const uint64_t local = (uint64_t)cfg->local[0] * cfg->local[1] * cfg->local[2];
    const uint64_t ngroups = (uint64_t)cfg->groups[0] * cfg->groups[1] * cfg->groups[2], total = local * ngroups;
    std::vector<std::vector<uint64_t>> visible(nseg);
    std::vector<std::vector<uint8_t>> used(nseg);
    for (int s = 0; s < nseg; s++)
        if (kind[s] == BUFFER && written[s]) visible[s].assign(words[s], 0), used[s].assign(words[s], 0);
    std::vector<Thread> th(cfg->threads);
    std::vector<int> loop(ncode + 1, -1);  // loop number of every instruction that a later one jumps back to
    int loops = 0;
    for (int k = 0; k < ncode; k++)
        if (code[k].target >= 0 && code[k].target <= k && loop[code[k].target] < 0) loop[code[k].target] = loops++;
    std::vector<Group> gr(cfg->threads + 1);
    uint64_t next = 0, live = 0, cycle = 0, span = 1;
    int cur_group = -1;
    *out = Totals{};
    auto start = [&](Thread& t) {
        uint64_t g = next / local, l = next % local;
        if (l == 0) {
            cur_group = 0;
            while (gr[cur_group].left) cur_group++;
            Group& G = gr[cur_group];
            G.id = g, G.left = (int)local, G.waiting = 0;
            G.shared.resize(nseg);
            for (int s = 0; s < nseg; s++)
                if (kind[s] == SHARED) G.shared[s].assign(words[s], 0);
        }
        uint32_t w[3] = {uint32_t(g % cfg->groups[0]), uint32_t(g / cfg->groups[0] % cfg->groups[1]), uint32_t(g / cfg->groups[0] / cfg->groups[1])};
        uint32_t v[3] = {uint32_t(l % cfg->local[0]), uint32_t(l / cfg->local[0] % cfg->local[1]), uint32_t(l / cfg->local[0] / cfg->local[1])};
        for (int k = 0; k < 3; k++) t.ids[k] = w[k] * cfg->local[k] + v[k], t.ids[3 + k] = v[k], t.ids[6 + k] = w[k];
        t.ids[9] = (uint32_t)l;
        t.reg.assign(cfg->registers, 0);
        t.stack.assign(words[0], 0);
        t.pc = 0, t.flag = false, t.at_barrier = t.dividing = false, t.group = cur_group;
        t.begin = cycle, t.deepest = 0, t.rounds.assign(loops, 0), next++, live++;
    };
    for (Thread& t : th)
        if (next < total) start(t);

    while (live) {
        if (cycle >= cfg->max_cycles) return snprintf(err, 256, "stopped after %llu cycles", (unsigned long long)cycle), 1;
        uint64_t active = 0;
        for (Thread& t : th) {
            if (t.pc < 0) continue;
            active++;
            const int pc = t.pc;
            if (t.at_barrier || t.ready > cycle) { wait[pc] += !t.dividing; continue; }
            t.dividing = false;
            const Ins& i = code[pc];
            uint32_t a[6];
            for (int k = 0; k < 6; k++) a[k] = i.is_reg >> k & 1 ? t.reg[i.src[k]] : (uint32_t)i.src[k];
            uint32_t r = 0, r2 = 0;
            int to = pc + 1;
            uint16_t* cell = nullptr;
            uint64_t addr = 0;
            if (i.op == LD || i.op == ST || i.op == ATOM) {
                addr = (a[0] | (uint64_t)a[1] << 16) + (int64_t)i.imm;
                if (addr + (i.op == ATOM) >= words[i.seg])
                    return snprintf(err, 256, "out of bounds: word %llu of %llu in segment %d at instruction %d, invocation %u,%u,%u", (unsigned long long)addr,
                                    (unsigned long long)words[i.seg], i.seg, pc, t.ids[0], t.ids[1], t.ids[2]), 2;
                cell = (kind[i.seg] == STACK ? t.stack.data() : kind[i.seg] == SHARED ? gr[t.group].shared[i.seg].data() : mem[i.seg]) + addr;
                if (kind[i.seg] == BUFFER && written[i.seg]) {
                    uint64_t v = visible[i.seg][addr];
                    if (i.op == ATOM && visible[i.seg][addr + 1] > v) v = visible[i.seg][addr + 1];
                    if (v > cycle) { t.ready = v; wait[pc]++; continue; }
                }
            }
            auto put = [&](uint64_t at, uint16_t value) {
                mem[i.seg][at] = value;
                owner[i.seg][at] = t.ids[0] + cfg->groups[0] * cfg->local[0] * (t.ids[1] + cfg->groups[1] * cfg->local[1] * t.ids[2]) + 1;
                out->writes++, out->rewrites += used[i.seg][at], used[i.seg][at] = 1;
            };
            const int16_t sa = (int16_t)a[0], sb = (int16_t)a[1];
            switch (i.op) {
                case ADD: r = a[0] + a[1], t.flag = r >> 16; break;
                case ADC: r = a[0] + a[1] + t.flag, t.flag = r >> 16; break;
                case SUB: r = a[0] - a[1], t.flag = a[0] < a[1]; break;
                case SBB: r = a[0] - a[1] - t.flag, t.flag = a[0] < a[1] + t.flag; break;
                case GETB: r = t.flag; break;
                case AND: r = a[0] & a[1]; break;
                case OR: r = a[0] | a[1]; break;
                case XOR: r = a[0] ^ a[1]; break;
                case SHL: r = a[0] << (a[1] & 15); break;
                case SHR: r = a[0] >> (a[1] & 15); break;
                case SAR: r = sa >> (a[1] & 15); break;
                case MULLO: r = a[0] * a[1]; break;
                case MULHI: r = a[0] * a[1] >> 16; break;
                case SETEQ: r = a[0] == a[1]; break;
                case SETNE: r = a[0] != a[1]; break;
                case SETLTU: r = a[0] < a[1]; break;
                case SETLEU: r = a[0] <= a[1]; break;
                case SETLTS: r = sa < sb; break;
                case SETLES: r = sa <= sb; break;
                case MOV: r = a[0]; break;
                case SEL: r = a[0] ? a[1] : a[2]; break;
                case POPC: r = __builtin_popcount(a[0]); break;
                case CTZ: r = a[0] ? __builtin_ctz(a[0]) : 16; break;
                case CLZ: r = a[0] ? __builtin_clz(a[0]) - 16 : 16; break;
                case SR: r = t.ids[i.imm / 2] >> 16 * (i.imm & 1); break;
                case LD: r = *cell; break;
                case ST:
                    if (kind[i.seg] == BUFFER) put(addr, a[2]), visible[i.seg][addr] = cycle + cfg->write_cycles;
                    else *cell = a[2];
                    break;
                case UDIV:
                case UREM: {
                    uint32_t x = a[0] | a[1] << 16, y = a[2] | a[3] << 16, q = y ? (i.op == UDIV ? x / y : x % y) : 0;
                    r = q, r2 = q >> 16;
                    t.ready = cycle + cfg->div_cycles, t.dividing = true;
                    busy[pc] += cfg->div_cycles - 1;
                    break;
                }
                case ATOM: {
                    uint32_t old = cell[0] | (uint32_t)cell[1] << 16, v = a[2] | a[3] << 16, c = a[4] | a[5] << 16, x = old;
                    switch (i.sub) {
                        case IADD: x = old + v; break;
                        case ISUB: x = old - v; break;
                        case UMIN: x = v < old ? v : old; break;
                        case UMAX: x = v > old ? v : old; break;
                        case SMIN: x = (int32_t)v < (int32_t)old ? v : old; break;
                        case SMAX: x = (int32_t)v > (int32_t)old ? v : old; break;
                        case AAND: x = old & v; break;
                        case AOR: x = old | v; break;
                        case AXOR: x = old ^ v; break;
                        case XCHG: x = v; break;
                        case CAS: x = old == c ? v : old; break;
                    }
                    cell[0] = x, cell[1] = x >> 16;
                    r = old, r2 = old >> 16;
                    break;
                }
                case BR: to = i.target; break;
                case BNZ: if (a[0]) to = i.target; break;
                case BZ: if (!a[0]) to = i.target; break;
                case BAR: {
                    Group& G = gr[t.group];
                    t.at_barrier = true;
                    if (++G.waiting == (int)local) {
                        G.waiting = 0;
                        for (Thread& o : th)
                            if (o.pc >= 0 && o.group == t.group && o.at_barrier) {
                                o.at_barrier = false;
                                if (&o != &t) o.pc++, o.ready = cycle + 1;
                            }
                    } else to = pc;
                    break;
                }
                case RET: to = -1; break;
            }
            count[pc]++, busy[pc]++, out->instructions++;
            if (i.dst[0] >= 0) t.reg[i.dst[0]] = (uint16_t)r;
            if (i.dst[1] >= 0) t.reg[i.dst[1]] = (uint16_t)r2;
            if (i.wide == 1) probe[pc] |= r & 0xffff;
            else if (i.wide == 2) probe[pc] |= i.op == ST ? a[2] : i.src[1] == 0x8000 && !(i.is_reg & 2) ? a[0] : a[0] | a[1];
            if (t.ready <= cycle) t.ready = cycle + 1;
            t.pc = to;
            if (to >= 0 && to != pc && loop[to] >= 0) {
                uint32_t& n = t.rounds[loop[to]];
                n = to <= pc ? n + 1 : 0;
                if (n > t.deepest) t.deepest = n;
            }
            if (to < 0) {
                live--, gr[t.group].left--, out->invocations++;
                const uint64_t me = t.ids[0] + (uint64_t)cfg->groups[0] * cfg->local[0] * (t.ids[1] + (uint64_t)cfg->groups[1] * cfg->local[1] * t.ids[2]);
                cost[me] = uint32_t(cycle - t.begin + 1), deepest[me] = t.deepest;
                if (next < total) start(t), t.ready = t.begin = cycle + 1;
            }
        }
        while (cycle / span >= BUCKETS) {  // halve the resolution of the occupancy chart
            for (int k = 0; k < BUCKETS; k++) timeline[k] = k < BUCKETS / 2 ? timeline[2 * k] + timeline[2 * k + 1] : 0;
            span *= 2;
        }
        timeline[cycle / span] += active;
        cycle++;
    }
    out->cycles = cycle, out->bucket_cycles = span;
    return 0;
}
