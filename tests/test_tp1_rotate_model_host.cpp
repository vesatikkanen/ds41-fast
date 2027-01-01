// Model of rotating resident slots (rules R1 to R14 of the design): every order of drive, drive thread, two GPU streams and
// read-ahead, for many small random cases. Every half of a block carries the expert whose bytes it holds. A kernel or a copy that
// uses another one is an error. This checks the rules, not the engine: no engine code is in here.
// Without arguments: all rules must be clean, and without any single rule the walk must find what goes wrong.
//   test_tp1_rotate_model_host <cases> <seed> [rules to leave out, "lose" loses one copy in four]    prints one line
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

// Slots of a layer that the drive can write, the others, and read-ahead positions. The Makefile builds four sizes.
#ifndef MODEL_D
#define MODEL_D 1
#define MODEL_C 2
#define MODEL_A 1
#endif
constexpr int L = 2, E = 6, ND = MODEL_D, NC = MODEL_C, S = ND + NC, R = 2, Q = MODEL_A, K = L * ND + R + Q, MAXP = 6, MAXR = MAXP * L, MISS = R + Q;
constexpr int8_t kNone = -1, kJunk = -2;
using Tag = int8_t;                       // layer * E + expert
constexpr int kCAddr = K;                 // address: 0..K-1 a cell, then the C slots, -1 null
inline int8_t caddr(int l, int s) { return int8_t(kCAddr + l * NC + (s - ND)); }

struct Rules {
    bool guard = true;      // 5.1 a read-ahead position is written only when its last request is released
    bool step1 = true;      // 3.1 the drive thread starts a request only when all earlier ones are released
    bool ring  = true;      // 5.1 a ring position is written only when its last request is released
    bool join  = true;      // 3.a the kernel that reads the pointers of a request stands behind all copies of the one before
    bool anew  = true;      // 6   a prompt that goes on after other work takes all addresses again
    bool owner = true;      // 5.2 ... and no hot pointer names it
    bool whole = true;      // 5.3 a read-ahead with a failed chunk is not used, the miss is read into another cell
    bool layer = true;      // 5.4 a layer is asked again only when its copies are released
    bool xfree = true;      // 5.5 x is no victim and moves once
    bool lease = true;      // 5.1 a taken read-ahead is held although its position has swapped cells; so is a request without copies
    bool plan  = true;      // 6   the plan has a release of its own, the GPU waits for it
    bool book  = true;      // H1  landed chunks are booked behind the read, one that is still open stops the server; no way back to a copy
    bool release = true;    // H2  the request number becomes visible behind the records
    bool stamp = true;      // 3b  records are taken only under the number of their own request, a wait can also end without any
    bool proof = true;      // H3  later kernels skip an older block only if the early kernel says that it is copied
    bool drop  = true;      // M1  a failed read drops the victims once the records are out
    bool idle  = true;      // 5.5 x is not used in this step
    bool settled = true;    // 4   x is where its pointer says
    bool order = true;      // 6   the kernel that waits for the new plan starts behind the held copies
    bool flush = true;      // 4   held copies are done before a layer is asked again
    bool stream = true;     // 7   the prefill reads the ring through the table
    bool late  = true;      // 4   swap only after the read is complete
    bool rest  = true;      // 5.7 the audit at rest
};
struct Case {
    int     passes = 3;
    uint8_t ask[MAXR]{};        // a bit per expert
    Tag     guess[MAXR]{};      // read ahead behind request k, or kNone
    bool    lateFail[MAXR]{};   // the chunk of the read-ahead has failed just when the request takes it
    bool    giveUp[MAXR]{};     // the early copy kernel ends without copying
    int8_t  fail[MAXR]{};       // the drive read fails: 1 before W13 is out, 2 behind it
    bool    loan = false;       // the last slot is a lent one, a prompt takes it back
    int     cut = 0;            // the last launches of this request are missing: a pass that was given up
    bool    cleared = false;    // ... but its cold pointers are gone
    bool    parts[MAXP]{};      // the prompt behind pass p goes on behind pass p + 1
    bool    lose[MAXR]{};       // the last copy of this request gets lost
    int8_t  lay[MAXR]{};        // layer of request k; a prompt in small parts asks one layer twice
    bool    prefill[MAXP]{};    // a prompt behind pass p
    bool    held = false, beside = false, old = false; // PROMO_IN_WAIT, COLD_BESIDE, step 2: whole older blocks in front of the wait
};
enum Bad : uint32_t { kFault = 1, kStuck = 2, kWrong = 4, kAudit = 8, kUnowned = 16, kNoPtr = 32 };

enum Kind : int8_t { Compute, Copy, Swap, Move };
// How often the walks took a path, so that a clean result is not an empty one.
struct Seen { size_t copy, swap, move, aheadSwap, chunksOpen, badChunk, readFail, gaveUp, loanMove, loanToCell, seed, seedCell, second; } seenPaths{};
struct Plan { int8_t e, pos, ahead, kind, slot, d, x, cell, need; };          // need: halves that still have to land
struct Dma { int8_t cell, tag, half, ahead; bool demand, on; };
struct Rec { int8_t e, src, dst; bool whole; };
struct Asked { int8_t e, ptr; bool cold; };
struct Orders { int8_t n, seq, layer; bool older, ok; Rec r[MISS]; };

struct St {
    int8_t cell[K][2], c[L * NC][2];
    int8_t home[L][ND], ring[R], ahead[Q];
    int8_t owner[K];
    int8_t rguard[R], abusy[Q], atag[Q], asub[Q], ainfl[Q]; bool avalid[Q];
    int8_t dir[L][S], last[L][S];
    int8_t hot[L][E], cold[L][E];
    int8_t rung, taken, w13, done, ann, out, prom, lastrec, cursor, tick, lseq[L], guessed;
    int8_t phase, np; Plan plan[MISS];            // drive thread: 0 idle, 1 W13 open, 2 W2 open
    int8_t nrec, nnext; Rec rec[MISS], next[MISS];
    int8_t aland[Q];                              // chunks that have landed and are not booked
    Dma dma[2 * MISS + 2 * Q];
    int16_t main, side; int8_t na; Asked asked[E]; bool wait;
    Orders ord; bool heldNow, flush;
    int8_t keep[R], keepHot[E];                   // addresses that the first part of a prompt has seen
    bool fault, expected; uint8_t bad;
};
static_assert(std::is_trivially_copyable_v<St>);

enum Op : int8_t { Split, Hot0, Hot1, PlanW, Old, W13, Cold0, Early, W2, Cold1, Rest0, Rest1, Pub, Clear, Rel, Hold, FlIf, FlEnd, Fl0, Fl1, FlPub, FlRel, Quiet, Prompt, Join, Second };
struct Work { Op op; int8_t req, layer; int behind; };

struct Walk {
    const Case& c; Rules u;
    std::vector<Work> ms, ss;
    uint32_t found = 0; size_t states = 0;
    std::unordered_set<std::string> seen;

    Walk(const Case& cc, Rules r) : c(cc), u(r) {
        const auto m = [&](Op o, int k, int l) { ms.push_back({o, int8_t(k), int8_t(l), o == Split && !u.join ? 0 : int(ss.size())}); };
        const auto s = [&](Op o, int k, int l) { ss.push_back({o, int8_t(k), int8_t(l), int(ms.size())}); };
        for (int p = 0; p < c.passes; ++p) {
            for (int l = 0; l < L; ++l) {
                const int k = p * L + l + 1, y = c.lay[k - 1];
                if (c.held && u.flush && l > 0 && c.lay[k - 2] == y) { s(FlEnd, k - 1, 0); s(Fl0, k - 1, 0); s(Fl1, k - 1, 0); s(FlPub, k - 1, 0); s(FlRel, k - 1, 0); }
                m(Split, k, y);                                       // behind all copies launched before
                const size_t main_at_split = ms.size();
                m(Hot0, k, y); m(Hot1, k, y);
                const auto chain = [&](auto&& put) {
                    if (c.old && !u.order) put(PlanW, k, y);
                    if (c.held) { put(FlIf, k, y); put(Fl0, k, y); put(Fl1, k, y); put(FlPub, k, y); put(FlRel, k, y); }
                    if (c.old && u.order) put(PlanW, k, y);
                    if (c.old) put(Old, k, y);
                    put(W13, k, y); put(Cold0, k, y); put(Early, k, y); put(W2, k, y); put(Cold1, k, y);
                };
                if (c.beside) {
                    chain([&](Op o, int kk, int ll) { ss.push_back({o, int8_t(kk), int8_t(ll), int(main_at_split)}); });
                    m(Join, k, y);
                } else {
                    // the hot kernels, then the cold chain on the same stream; Split's `behind` does not hold these back
                    chain([&](Op o, int kk, int ll) { ms.push_back({o, int8_t(kk), int8_t(ll), int(c.held && o >= FlIf && o <= FlRel ? ss.size() : 0)}); });
                }
                if (!c.held && c.cut != k) { s(Rest0, k, y); s(Rest1, k, y); s(Pub, k, y); s(Clear, k, y); s(Rel, k, y); }
                if (c.cut == k && c.cleared) s(Clear, k, y);
                if (c.held) { s(Clear, k, y); s(Hold, k, y); }
            }
            if (c.held) { const int k = p * L + L; s(FlEnd, k, 0); s(Fl0, k, 0); s(Fl1, k, 0); s(FlPub, k, 0); s(FlRel, k, 0); }
            m(Join, 0, 0);
            const bool second = p > 0 && c.parts[p - 1];
            if (c.prefill[p] || second || p + 1 == c.passes) m(Quiet, 0, 0);
            if (second) m(Second, p - 1, 0);
            if (c.prefill[p]) m(Prompt, p, 0);
        }
    }

    static Tag tag(int l, int e) { return Tag(l * E + e); }
    static int8_t* bytes(St& s, int a) { return a < K ? s.cell[a] : s.c[a - K]; }
    int addr(const St& s, int l, int sl) const { return sl < ND ? s.home[l][sl] : caddr(l, sl); }
    static int slot_of(const St& s, int l, int e) { for (int i = 0; i < S; ++i) if (s.dir[l][i] == e) return i; return -1; }
    static void stop(St& s) { s.fault = true; }

    St start() const {
        St s; std::memset(&s, 0, sizeof(s));
        int n = 0;
        for (int l = 0; l < L; ++l) for (int d = 0; d < ND; ++d) s.home[l][d] = int8_t(n++);
        for (int i = 0; i < R; ++i) s.ring[i] = int8_t(n++);
        for (int i = 0; i < Q; ++i) { s.ahead[i] = int8_t(n++); s.atag[i] = kNone; }
        std::memset(s.cell, kJunk, sizeof(s.cell)); std::memset(s.owner, kNone, sizeof(s.owner));
        std::memset(s.hot, -1, sizeof(s.hot)); std::memset(s.cold, -1, sizeof(s.cold));
        for (int l = 0; l < L; ++l) for (int i = 0; i < S; ++i) {
            s.dir[l][i] = int8_t(i); s.last[l][i] = 0;
            const int a = addr(s, l, i);
            bytes(s, a)[0] = bytes(s, a)[1] = tag(l, i);
            s.hot[l][i] = int8_t(a);
        }
        return s;
    }

    bool cell_ok(St& s, int cell) const { // 5.2
        if (!u.owner) return true;
        const Tag o = s.owner[cell];
        if (o >= 0 && s.hot[o / E][o % E] == cell) { stop(s); return false; }
        return true;
    }
    void dma(St& s, int cell, Tag t, int h, int ahead, bool demand) const {
        for (Dma& d : s.dma) if (!d.on) { d = {int8_t(cell), t, int8_t(h), int8_t(ahead), demand, true}; return; }
        std::abort();
    }

    // The drive thread takes request s.taken + 1. False: it has to wait.
    bool take(St& s) const {
        const int k = s.taken + 1, l = c.lay[k - 1];
        const uint8_t A = c.ask[k - 1];
        std::vector<int> miss;
        for (int e = 0; e < E; ++e) if ((A >> e & 1) && slot_of(s, l, e) < 0) miss.push_back(e);
        const auto used = [&] { for (int i = 0; i < S; ++i) if (s.dir[l][i] >= 0 && (A >> s.dir[l][i] & 1)) s.last[l][i] = int8_t(k); };
        if (s.fault) { s.taken = int8_t(k); return true; }
        if (miss.empty()) { s.taken = int8_t(k); used(); s.w13 = s.done = int8_t(k); s.guessed = 0; return true; } // no records: `ann` stays
        if (!c.held && u.step1 && s.prom < s.lastrec) return false;       // the records of the last request
        // read-ahead that holds one of them, and ring positions
        Plan pl[MISS]; int n = 0, cur = s.cursor;
        for (int e : miss) {
            Plan p{int8_t(e), -1, -1, Compute, -1, -1, -1, -1, 3};
            for (int q = 0; q < Q; ++q) if (s.avalid[q] && s.atag[q] == tag(l, e) && !(u.whole && c.lateFail[k - 1])) p.ahead = int8_t(q);
            if (p.ahead >= 0) p.cell = s.ahead[p.ahead];
            else {
                if (u.ring && s.rguard[cur] > s.prom) return false;
                p.pos = int8_t(cur); p.cell = s.ring[cur]; cur = (cur + 1) % R;
            }
            pl[n++] = p;
        }
        s.taken = int8_t(k);
        if (u.layer && s.prom < s.lseq[l]) { stop(s); return true; }      // 5.4
        s.cursor = int8_t(cur); used();
        // Chunks of a failed read-ahead that are still on their way may write anything.
        if (c.lateFail[k - 1]) for (int q = 0; q < Q; ++q) for (int e : miss) if (s.avalid[q] && s.atag[q] == tag(l, e)) {
            for (Dma& d : s.dma) if (d.on && d.ahead == q) { d.tag = kJunk; ++seenPaths.badChunk; }
            if (u.whole) s.avalid[q] = false;
        }
        bool claimed[S]{};
        for (int i = 0; i < n; ++i) {
            Plan& p = pl[i];
            int best = -1;
            for (int sl = 0; sl < S && best < 0; ++sl) if (!claimed[sl] && s.dir[l][sl] < 0) best = sl;
            if (best < 0) for (int sl = 0; sl < S; ++sl) {
                if (claimed[sl] || (A >> s.dir[l][sl] & 1)) continue;
                if (best < 0 || s.last[l][sl] < s.last[l][best] || (s.last[l][sl] == s.last[l][best] && s.dir[l][sl] < s.dir[l][best])) best = sl;
            }
            p.slot = int8_t(best);
            if (best >= 0) claimed[best] = true;
        }
        bool moved[S]{};
        for (int i = 0; i < n; ++i) {
            Plan& p = pl[i];
            const bool again = p.ahead >= 0 && c.lateFail[k - 1] && s.asub[p.ahead] > 0; // read all of it once more
            if (p.slot >= 0) {
                p.kind = Copy;
                {
                    if (p.slot < ND) p.kind = Swap;
                    else for (int d = 0; d < ND; ++d) {
                        const int x = s.dir[l][d];
                        if (x < 0 || (u.settled && s.hot[l][x] != addr(s, l, d)) || (u.idle && (A >> x & 1)) || (u.xfree && (claimed[d] || moved[d]))) continue;
                        if (p.d < 0 || s.last[l][d] > s.last[l][p.d]) { p.d = int8_t(d); p.x = int8_t(x); }
                    }
                    if (p.d >= 0) { p.kind = Move; moved[p.d] = true; }
                }
            }
            seenPaths.copy += p.kind == Copy; seenPaths.swap += p.kind == Swap; seenPaths.move += p.kind == Move;
            seenPaths.aheadSwap += p.ahead >= 0 && (p.kind == Swap || p.kind == Move);
            seenPaths.chunksOpen += p.ahead >= 0 && s.ainfl[p.ahead] > 0;
            if (p.ahead < 0 && !cell_ok(s, p.cell)) return true;
            int have = 0;
            if (p.ahead >= 0) { have = again ? 0 : s.asub[p.ahead]; s.avalid[p.ahead] = false; if (u.lease || (p.kind != Swap && p.kind != Move)) s.abusy[p.ahead] = int8_t(k); }
            p.need = 0;
            if (have < 1) { dma(s, p.cell, tag(l, p.e), 0, -1, true); }
            if (have < 2) p.need = 1;                                      // W2 goes out behind W13
        }
        for (int i = 0; i < n; ++i) if (pl[i].slot >= 0 && s.dir[l][pl[i].slot] >= 0) s.hot[l][s.dir[l][pl[i].slot]] = -1;
        Rec out[MISS]{}; int no = 0;
        for (int i = 0; i < n; ++i) {
            const Plan& p = pl[i];
            if (p.kind == Move) out[no++] = {p.x, int8_t(addr(s, l, p.d)), int8_t(addr(s, l, p.slot)), true};
            if (p.kind == Copy) out[no++] = {p.e, p.cell, int8_t(addr(s, l, p.slot)), false};
        }
        if (u.release) { s.nrec = int8_t(no); std::copy(out, out + MISS, s.rec); }
        else { s.nnext = int8_t(no); std::copy(out, out + MISS, s.next); s.ann = int8_t(k); }
        s.np = int8_t(n); std::memset(s.plan, 0, sizeof(s.plan)); std::copy(pl, pl + n, s.plan);
        s.phase = 3; s.guessed = 0;
        if (!u.late) swap(s, l, k);
        return true;
    }
    void swap(St& s, int l, int k) const {
        for (int i = 0; i < s.np; ++i) {
            const Plan& p = s.plan[i];
            if (p.kind != Swap && p.kind != Move) continue;
            int d = p.slot;
            if (p.kind == Move) { d = p.d; std::swap(s.dir[l][p.slot], s.dir[l][d]); std::swap(s.last[l][p.slot], s.last[l][d]); }
            else if (!u.late) s.dir[l][d] = p.e;
            int8_t& pos = p.ahead >= 0 ? s.ahead[p.ahead] : s.ring[p.pos];
            s.owner[pos] = kNone;
            s.owner[s.home[l][d]] = p.kind == Move ? tag(l, p.x) : kNone; // who may still be read there; a victim has no pointer any more
            std::swap(s.home[l][d], pos);
            s.hot[l][p.e] = s.home[l][d];
        }
        (void)k;
    }
    bool open(const St& s, const Plan& p, int h) const {
        for (const Dma& d : s.dma) if (d.on && d.cell == p.cell && d.half == h) return true;
        return false;
    }
    bool thread_step(St& s) const {
        if (s.phase == 0) return s.taken < s.rung && take(s);
        const int k = s.taken, l = c.lay[k - 1];
        if (s.fault) { s.phase = 0; s.done = int8_t(k); return true; }
        if (s.phase == 3) {
            if (u.release) s.ann = int8_t(k);
            else { s.nrec = s.nnext; std::copy(s.next, s.next + MISS, s.rec); std::memset(s.next, 0, sizeof(s.next)); s.nnext = 0; }
            s.phase = 1;
            return true;
        }
        for (int i = 0; i < s.np; ++i) if (open(s, s.plan[i], s.phase - 1)) return false;
        if (c.fail[k - 1] == s.phase) {
            for (int i = 0; i < s.np; ++i) {
                const int sl = s.plan[i].slot;
                if (sl < 0) continue;
                const int v = s.dir[l][sl];
                if (v >= 0 && !u.drop && s.phase == 1) {
                    s.hot[l][v] = int8_t(addr(s, l, sl));
                    if (bytes(s, s.hot[l][v])[0] != tag(l, v) || bytes(s, s.hot[l][v])[1] != tag(l, v)) s.bad |= kWrong;
                } else s.dir[l][sl] = -1;
            }
            stop(s); s.expected = true; ++seenPaths.readFail;
            return true;
        }
        if (s.phase == 1) {
            for (int i = 0; i < s.np; ++i) {
                s.cold[l][s.plan[i].e] = s.plan[i].cell;
                if (s.plan[i].need) dma(s, s.plan[i].cell, tag(l, s.plan[i].e), 1, -1, true);
            }
            s.w13 = int8_t(k); s.phase = 2;
            return true;
        }
        if (u.book) book(s);
        for (int i = 0; i < s.np; ++i) {
            Plan& p = s.plan[i];
            if (p.ahead < 0 || s.ainfl[p.ahead] == 0) continue;
            if (u.book) { stop(s); return true; }
            if (p.kind == Swap || p.kind == Move) { p.kind = Compute; s.hot[l][p.e] = int8_t(addr(s, l, p.slot)); } // "copied as today": no record left
        }
        for (int i = 0; i < s.np; ++i) {
            const Plan& p = s.plan[i];
            if (p.slot >= 0) { s.dir[l][p.slot] = p.e; s.last[l][p.slot] = int8_t(k); }
            if (p.ahead < 0) s.rguard[p.pos] = int8_t(k);
        }
        if (u.late) swap(s, l, k);
        if (u.lease || s.nrec > 0) s.lastrec = int8_t(k);
        s.out = s.lseq[l] = int8_t(k); s.done = int8_t(k); s.phase = 0; s.np = 0; std::memset(s.plan, 0, sizeof(s.plan));
        return true;
    }
    static bool book(St& s) {
        bool any = false;
        for (int q = 0; q < Q; ++q) { any |= s.aland[q] != 0; s.ainfl[q] = int8_t(s.ainfl[q] - s.aland[q]); s.aland[q] = 0; }
        return any;
    }
    // Read ahead behind the request served last, or at the tail of its read, when all of W2 is on its way.
    bool guess_step(St& s) const {
        const int k = s.taken;
        if (s.fault || (s.phase != 0 && s.phase != 2) || k == 0 || k != s.rung || s.guessed >= 2 || c.guess[k - 1] == kNone) return false;
        const Tag t = c.guess[k - 1];
        for (int q = 0; q < Q; ++q) if (s.avalid[q] && s.atag[q] == t) {
            if (s.asub[q] > 1) return false;
            dma(s, s.ahead[q], t, s.asub[q], q, false); ++s.asub[q]; ++s.ainfl[q]; ++s.guessed;
            return true;
        }
        if (slot_of(s, t / E, t % E) >= 0) return false;
        for (int q = 0; q < Q; ++q) {
            if (s.ainfl[q] != 0 || (u.guard && s.abusy[q] > s.prom)) continue;
            if (!cell_ok(s, s.ahead[q])) return true;
            s.atag[q] = t; s.avalid[q] = true; s.asub[q] = 1; s.ainfl[q] = 1; ++s.guessed;
            dma(s, s.ahead[q], t, 0, q, false);
            return true;
        }
        return false;
    }

    // ---- GPU
    bool can(const St& s, const Work& w, int other) const {
        if (other < w.behind) return false;
        if (s.fault) return true;
        switch (w.op) {
            case Split: return s.done + 4 > s.rung;
            case PlanW: return !u.plan || !s.wait || s.ann >= w.req || s.done >= w.req;
            case W13:   return !s.wait || s.w13 >= w.req;
            case W2:    return !s.wait || s.done >= w.req;
            case Quiet: return s.done >= s.rung && s.prom >= s.out;
            default:    return true;
        }
    }
    void read(St& s, bool cold, int h, int l) const {
        if (s.fault) return;
        for (int i = 0; i < s.na; ++i) {
            const Asked& a = s.asked[i];
            if (a.cold != cold) continue;
            if (a.ptr < 0) { s.bad |= kNoPtr; stop(s); return; }
            if (bytes(s, a.ptr)[h] != tag(l, a.e)) s.bad |= kWrong;
        }
    }
    int lost(const Orders& o) const { return o.n > 0 && c.lose[o.seq - 1] ? 1 : 0; } // neither its bytes nor its pointer arrive
    void copy(St& s, const Orders& o, int h, int which) const { // which: 0 all, 1 only whole ones, 2 only the others
        for (int i = 0; i < o.n - lost(o); ++i) {
            if ((which == 1 && !o.r[i].whole) || (which == 2 && o.r[i].whole)) continue;
            if (o.r[i].src < 0 || o.r[i].dst < 0) { s.bad |= kNoPtr; continue; } // no block has this address
            bytes(s, o.r[i].dst)[h] = bytes(s, o.r[i].src)[h];
        }
    }
    void orders(St& s, int k, int l) const {
        std::memset(&s.ord, 0, sizeof(s.ord));
        s.ord.seq = int8_t(k); s.ord.layer = int8_t(l); s.ord.ok = true;
        if (u.stamp && s.ann != k) return;
        s.ord.n = s.nrec;
        std::copy(s.rec, s.rec + s.nrec, s.ord.r);
    }
    int skip(const St& s) const { return c.old && (s.ord.older || !u.proof) ? 2 : 0; }
    void publish(St& s) const {
        for (int i = 0; i < s.ord.n - lost(s.ord); ++i) s.hot[s.ord.layer][s.ord.r[i].e] = s.ord.r[i].dst;
    }
    void release(St& s) const { s.prom = std::max(s.prom, s.ord.seq); }
    void work(St& s, const Work& w) const {
        const int l = w.layer, k = w.req;
        const bool on = s.wait && !s.fault;
        switch (w.op) {
            case Split:
                s.na = 0; s.wait = false; std::memset(s.asked, 0, sizeof(s.asked));
                for (int e = 0; e < E; ++e) if (c.ask[k - 1] >> e & 1) {
                    const bool cold = s.hot[l][e] < 0;
                    s.asked[s.na++] = {int8_t(e), s.hot[l][e], cold}; s.wait |= cold;
                }
                if (!s.fault) s.rung = int8_t(k);
                break;
            case Hot0: read(s, false, 0, l); break;
            case Hot1: read(s, false, 1, l); break;
            case PlanW: break;
            case Old: if (on) { orders(s, k, l); if (!c.giveUp[k - 1]) { copy(s, s.ord, 0, 1); copy(s, s.ord, 1, 1); s.ord.older = true; } else ++seenPaths.gaveUp; } break;
            case W13: if (on) { const bool older = s.ord.older && s.ord.seq == k; orders(s, k, l); s.ord.older = older; for (int i = 0; i < s.na; ++i) if (s.asked[i].cold) s.asked[i].ptr = s.cold[l][s.asked[i].e]; } break;
            case Cold0: read(s, true, 0, l); break;
            case Early: if (on) copy(s, s.ord, 0, skip(s)); break;
            case W2: break;
            case Cold1: read(s, true, 1, l); break;
            case Rest0: break;
            case Rest1: if (on) copy(s, s.ord, 1, skip(s)); break;
            case Pub: if (on) publish(s); break;
            case Clear: if (on) for (int i = 0; i < s.na; ++i) if (s.asked[i].cold) s.cold[l][s.asked[i].e] = -1; break;
            case Rel: if (on) release(s); break;
            case Hold: if (on) s.heldNow = true; break;
            case FlIf: s.flush = on && s.heldNow; break;
            case FlEnd: s.flush = !s.fault && s.heldNow; break;
            case Fl0: break;
            case Fl1: if (s.flush && !s.fault) copy(s, s.ord, 1, skip(s)); break;
            case FlPub: if (s.flush && !s.fault) publish(s); break;
            case FlRel: if (s.flush && !s.fault) { release(s); s.heldNow = s.flush = false; } break;
            case Quiet: if (!s.fault) audit(s); break;
            case Prompt: if (!s.fault) prompt(s, k); break;
            case Join: break;
            case Second: if (!s.fault) second(s, k); break;
        }
    }
    void audit(St& s) const { // 5.7
        for (int l = 0; l < L; ++l) for (int i = 0; i < S; ++i) {
            const int e = s.dir[l][i];
            if (e < 0) continue;
            const int a = addr(s, l, i);
            if (s.hot[l][e] != a) { if (u.rest) { stop(s); return; } s.bad |= kAudit; }
            else if (bytes(s, a)[0] != tag(l, e) || bytes(s, a)[1] != tag(l, e)) s.bad |= kWrong;
        }
        bool seen_cell[K]{};
        const auto one = [&](int x) { if (seen_cell[x]) s.bad |= kUnowned; seen_cell[x] = true; };
        for (int l = 0; l < L; ++l) for (int d = 0; d < ND; ++d) one(s.home[l][d]);
        for (int i = 0; i < R; ++i) one(s.ring[i]);
        for (int i = 0; i < Q; ++i) one(s.ahead[i]);
    }
    // A prompt: the stream reads two missing experts into the ring, one of them stays for the one used least.
    void prompt(St& s, int p) const {
        const int l = p % L;
        if (c.parts[p]) { // what a careless second part would go on with
            std::copy(s.ring, s.ring + R, s.keep);
            std::copy(s.hot[(p + 1) % L], s.hot[(p + 1) % L] + E, s.keepHot);
        }
        part(s, l, false);
    }
    void second(St& s, int p) const { ++seenPaths.second; part(s, (p + 1) % L, !u.anew); }
    void part(St& s, int l, bool stale) const {
        for (int i = 0; i < S; ++i) if (const int e = s.dir[l][i]; e >= 0) { // the prompt reads the resident experts
            const int a = stale && s.keepHot[e] >= 0 ? s.keepHot[e] : s.hot[l][e];
            if (a < 0) { stop(s); return; }
            if (bytes(s, a)[0] != tag(l, e) || bytes(s, a)[1] != tag(l, e)) s.bad |= kWrong;
        }
        if (c.loan && s.dir[l][S - 1] >= 0) { // the block in the lent slot moves to the lowest empty slot, else to the one used least
            const int y = s.dir[l][S - 1], from = addr(s, l, S - 1);
            if (u.settled && s.hot[l][y] != from) { stop(s); return; }
            int t = -1;
            for (int i = 0; i < S - 1 && t < 0; ++i) if (s.dir[l][i] < 0) t = i;
            if (t < 0) { t = 0; for (int i = 1; i < S - 1; ++i) if (s.last[l][i] < s.last[l][t]) t = i; }
            if (const int z = s.dir[l][t]; z >= 0) {
                if (u.settled && s.hot[l][z] != addr(s, l, t)) { stop(s); return; }
                s.hot[l][z] = -1;
            }
            const int to = addr(s, l, t);
            ++seenPaths.loanMove; seenPaths.loanToCell += to < K;
            bytes(s, to)[0] = bytes(s, from)[0]; bytes(s, to)[1] = bytes(s, from)[1];
            s.dir[l][t] = int8_t(y); s.last[l][t] = s.last[l][S - 1]; s.hot[l][y] = int8_t(to);
            s.dir[l][S - 1] = -1; s.last[l][S - 1] = 0;
        }
        int got[R]{}, n = 0;
        for (int e = 0; e < E && n < R; ++e) if (slot_of(s, l, e) < 0) got[n++] = e;
        for (int i = 0; i < n; ++i) {
            const int cell = stale ? s.keep[i] : u.stream ? s.ring[i] : L * ND + i;            // the address from the start of the engine
            if (u.stream && !stale && !cell_ok(s, cell)) return;
            s.cell[cell][0] = s.cell[cell][1] = tag(l, got[i]);
        }
        if (n == 0) return;
        int v = 0;
        for (int i = 1; i < S; ++i) if (s.dir[l][v] >= 0 && (s.dir[l][i] < 0 || s.last[l][i] < s.last[l][v])) v = i;
        const int a = addr(s, l, v), src = stale ? s.keep[0] : u.stream ? s.ring[0] : L * ND;
        if (s.dir[l][v] >= 0) {
            if (u.settled && s.hot[l][s.dir[l][v]] != a) { stop(s); return; }
            s.hot[l][s.dir[l][v]] = -1;
        }
        bytes(s, a)[0] = bytes(s, src)[0]; bytes(s, a)[1] = bytes(s, src)[1];
        s.dir[l][v] = int8_t(got[0]); s.last[l][v] = s.rung; s.hot[l][got[0]] = int8_t(a);
        ++seenPaths.seed; seenPaths.seedCell += a < K;
    }

    static std::string name(const Work& w) {
        static const char* const n[] = {"Split", "Hot0", "Hot1", "PlanW", "Old", "W13", "Cold0", "Early", "W2", "Cold1", "Rest0", "Rest1", "Pub", "Clear", "Rel",
                                        "Hold", "FlIf", "FlEnd", "Fl0", "Fl1", "FlPub", "FlRel", "Quiet", "Prompt", "Join", "Second"};
        return std::string(n[w.op]) + " r" + std::to_string(w.req) + " l" + std::to_string(w.layer);
    }
    void show(const St& s, const std::string& how) const {
        std::printf("%-34s rung %d taken %d w13 %d done %d prom %d%s | ", how.c_str(), s.rung, s.taken, s.w13, s.done, s.prom, s.fault ? " FAULT" : "");
        for (int l = 0; l < L; ++l) {
            for (int i = 0; i < S; ++i) std::printf("%d ", s.dir[l][i]);
            std::printf("hot ");
            for (int e = 0; e < E; ++e) std::printf("%d ", s.hot[l][e]);
            std::printf("cold ");
            for (int e = 0; e < E; ++e) std::printf("%d ", s.cold[l][e]);
            std::printf("| ");
        }
        for (int a = 0; a < K + L * NC; ++a) std::printf("%d%s%d ", a < K ? s.cell[a][0] : s.c[a - K][0], "/", a < K ? s.cell[a][1] : s.c[a - K][1]);
        std::printf("bad %u\n", s.bad);
    }
    // `want`: prints the way to the first state with this finding.
    void go(uint32_t want = 0) {
        struct Node { St s; int from; std::string how; };
        std::vector<Node> path;
        std::vector<St> todo{start()};
        std::vector<int> at{0};
        if (want) path.push_back({todo[0], -1, "start"});
        std::string how;
        while (!todo.empty()) {
            const St s = todo.back(); todo.pop_back();
            const int me = at.back(); at.pop_back();
            if (want & s.bad) {
                std::vector<int> way;
                for (int i = me; i >= 0; i = path[size_t(i)].from) way.push_back(i);
                for (auto i = way.rbegin(); i != way.rend(); ++i) show(path[size_t(*i)].s, path[size_t(*i)].how);
                return;
            }
            if (!seen.insert(std::string(reinterpret_cast<const char*>(&s), sizeof(s))).second) continue;
            ++states; found |= s.bad;
            if (s.fault) { if (!s.expected) found |= kFault; continue; }                    // the server answers with errors from here on
            bool any = false;
            const auto next = [&](const St& t) {
                any = true; todo.push_back(t); at.push_back(int(path.size()));
                if (want) path.push_back({t, me, how});
            };
            if (s.main < int(ms.size()) && can(s, ms[s.main], s.side)) { St t = s; work(t, ms[s.main]); ++t.main; how = "main " + name(ms[s.main]); next(t); }
            if (s.side < int(ss.size()) && can(s, ss[s.side], s.main)) { St t = s; work(t, ss[s.side]); ++t.side; how = "side " + name(ss[s.side]); next(t); }
            { St t = s; how = "drive thread"; if (thread_step(t)) next(t); }
            { St t = s; how = "books"; if (!s.fault && (s.phase == 0 || s.phase == 2) && book(t)) next(t); }
            { St t = s; how = "read ahead starts"; if (guess_step(t)) next(t); }
            for (int i = 0; i < int(std::size(s.dma)); ++i) {
                if (!s.dma[i].on) continue;
                St t = s; const Dma d = t.dma[i];
                std::memset(&t.dma[i], 0, sizeof(Dma));
                t.cell[d.cell][d.half] = d.tag;
                if (d.ahead >= 0) ++t.aland[d.ahead];
                how = "lands: cell " + std::to_string(d.cell) + " expert " + std::to_string(d.tag) + " half " + std::to_string(d.half);
                next(t);
            }
            if (!any && (s.main < int(ms.size()) || s.side < int(ss.size()))) found |= kStuck;
        }
    }
};

struct Found { size_t fault, stuck, wrong, audit, owners, pointer; };
// `until`: stop at the first case with one of these findings.
Found run(int cases, unsigned seed, const std::string& off, uint32_t until = 0u) {
    std::mt19937 g(seed);
    Rules r;
    // Exact names: "release" also has "lease" in it.
    const auto has = [&](const char* name) { return ("," + off + ",").find("," + std::string(name) + ",") != std::string::npos; };
    const std::pair<const char*, bool Rules::*> names[] = {
        {"guard", &Rules::guard}, {"step1", &Rules::step1}, {"ring", &Rules::ring}, {"join", &Rules::join}, {"anew", &Rules::anew},
        {"owner", &Rules::owner}, {"whole", &Rules::whole}, {"layer", &Rules::layer}, {"xfree", &Rules::xfree}, {"lease", &Rules::lease},
        {"plan", &Rules::plan}, {"book", &Rules::book}, {"release", &Rules::release}, {"stamp", &Rules::stamp}, {"proof", &Rules::proof}, {"drop", &Rules::drop},
        {"idle", &Rules::idle}, {"settled", &Rules::settled}, {"order", &Rules::order}, {"flush", &Rules::flush}, {"stream", &Rules::stream},
        {"late", &Rules::late}, {"rest", &Rules::rest}};
    for (const auto& [name, rule] : names) r.*rule = !has(name);
    const bool lose = has("lose"), cutend = has("cutend"), cut = has("cut") || cutend;
    for (size_t a = 0, b; a < off.size(); a = b + 1) { // a name that means nothing would test nothing
        b = std::min(off.find(',', a), off.size());
        const std::string one = off.substr(a, b - a);
        bool known = one == "lose" || one == "cut" || one == "cutend" || one == "cleared";
        for (const auto& n : names) known |= one == n.first;
        if (!known) { std::fprintf(stderr, "unknown rule %s\n", one.c_str()); std::exit(2); }
    }
    size_t states = 0, kinds[64]{};
    int first[6] = {-1, -1, -1, -1, -1, -1};
    for (int i = 0; i < cases; ++i) {
        Case c;
        c.passes = 3 + int(g() % 2) + (std::getenv("LONG") ? 2 : 0);
        for (int p = 0; p < c.passes; ++p) {
            c.prefill[p] = g() % 4 == 0;
            c.parts[p] = c.prefill[p] && p + 1 < c.passes && g() % 2 == 0;
            const int8_t twice = g() % 4 == 0 ? int8_t(g() % L) : int8_t(-1);
            for (int l = 0; l < L; ++l) c.lay[p * L + l] = twice < 0 ? int8_t(l) : twice;
        }
        for (int k = 0; k < c.passes * L; ++k) {
            c.ask[k] = 0;
            const int want = 1 + int(g() % 2);
            while (__builtin_popcount(c.ask[k]) < want) c.ask[k] |= uint8_t(1u << g() % E);
        }
        for (int k = 0; k < c.passes * L; ++k) {
            c.guess[k] = kNone;
            if (k + 1 < c.passes * L && g() % 3 != 0) {
                const int l = c.lay[k + 1];
                int e = int(g() % E);
                if (g() % 2) for (e = 0; !(c.ask[k + 1] >> e & 1); ++e) {}
                c.guess[k] = Tag(l * E + e);
            }
            c.lateFail[k] = g() % 5 == 0;
            c.lose[k] = lose && g() % 4 == 0;
            c.giveUp[k] = g() % 5 == 0;
            c.fail[k] = g() % 24 == 0 ? int8_t(1 + g() % 2) : int8_t(0);
        }
        c.loan = g() % 2;
        if (cut) c.cut = 1 + int(g() % (c.passes * L - 1));
        if (cutend) c.cut = c.passes * L - 1; // only one more request, so that no later release covers this one
        c.cleared = has("cleared");
        c.held = g() % 2; if (std::getenv("ALONE")) { c.held = false; c.old = true; } c.beside = g() % 2; if (const bool o = g() % 2; !std::getenv("ALONE")) c.old = o;
        if (const char* t = std::getenv("TRACE"); t && std::atoi(t) == i) {
            std::printf("held %d beside %d old %d passes %d loan %d\n", c.held, c.beside, c.old, c.passes, c.loan);
            for (int k = 0; k < c.passes * L; ++k) {
                std::printf("r%d l%d asks", k + 1, c.lay[k]);
                for (int e = 0; e < E; ++e) if (c.ask[k] >> e & 1) std::printf(" %d", e);
                std::printf(" guess %d badchunk %d lose %d giveup %d readfails %d%s\n", c.guess[k], c.lateFail[k], c.lose[k], c.giveUp[k], c.fail[k], k % L == L - 1 && c.prefill[k / L] ? " prompt" : "");
            }
            Walk(c, r).go(uint32_t(std::atoi(std::getenv("WANT"))));
            return {};
        }
        Walk w(c, r);
        w.go();
        states += w.states;
        if (until != 0u) cases = (w.found & until) != 0u ? i + 1 : cases;
        for (int b = 0; b < 6; ++b) if (w.found >> b & 1) { ++kinds[b]; if (first[b] < 0) first[b] = i; }
    }
    std::printf("%-14s %d cases, %zu states | fault %zu, stuck %zu, WRONG BYTES %zu, pointer and slot differ %zu, two owners %zu, no pointer %zu | first %d %d %d %d %d %d\n",
                off.empty() ? "all rules" : ("without " + off).c_str(), cases, states, kinds[0], kinds[1], kinds[2], kinds[3], kinds[4], kinds[5],
                first[0], first[1], first[2], first[3], first[4], first[5]);
    if (std::getenv("PATHS")) {
        const Seen& n = seenPaths;
        std::printf("  steps taken: swap %zu, move %zu, copy %zu, of the first two from a read-ahead %zu, with chunks open %zu, bad chunk %zu, failed read %zu, early kernel gave up %zu, "
                    "back from a lent slot %zu (into a cell %zu), seed %zu (into a cell %zu), second part of a prompt %zu\n",
                    n.swap, n.move, n.copy, n.aheadSwap, n.chunksOpen, n.badChunk, n.readFail, n.gaveUp, n.loanMove, n.loanToCell, n.seed, n.seedCell, n.second);
    }
    return {kinds[0], kinds[1], kinds[2], kinds[3], kinds[4], kinds[5]};
}

int main(int argc, char** argv) {
    if (argc > 1) {
        const Found f = run(std::atoi(argv[1]), argc > 2 ? unsigned(std::atoi(argv[2])) : 1u, argc > 3 ? argv[3] : "",
                            argc > 4 ? uint32_t(std::atoi(argv[4])) : 0u);
        return f.wrong > 0 ? 3 : 0;
    }
    setenv("ALONE", "1", 1); // without deferred copies, as designed
    constexpr bool kSmall = ND == 1 && Q == 1; // the larger sizes have up to 20 times the states per case
    constexpr int  kCases = kSmall ? 200 : Q == 1 ? 60 : ND == 2 ? 16 : 6;
    int bad = 0;
    const auto want = [&](bool ok, const char* what) { if (!ok) { ++bad; std::printf("FAIL: %s\n", what); } };
    const Found all = run(kCases, 7u, "");
    want(all.fault + all.stuck + all.wrong + all.audit + all.owners + all.pointer == 0, "all rules on must be clean");
    const Found lost = run(kCases * 3 / 4, 9u, "lose");
    want(lost.wrong == 0 && lost.fault > 0, "a lost copy must stop the server and never give wrong bytes");
    // Every rule is needed: without it the walk finds wrong bytes. The larger sizes take those that show it within seconds.
    std::vector<const char*> rules = {"guard", "stream", "release"};
    if (ND == 2 || kSmall) rules.insert(rules.end(), {"whole", "lease"});
    if (Q == 1) rules.insert(rules.end(), {"join", "late"});
    if (kSmall) rules.insert(rules.end(), {"xfree", "anew", "book", "proof", "drop", "plan"});
    for (const char* rule : rules) want(run(400, 7u, rule, kWrong).wrong > 0, rule);
    if (kSmall) {
        // The nets behind a lost copy.
        want(run(600, 64u, "lose,owner", kWrong).wrong > 0, "lose,owner");
        want(run(600, 12u, "lose,stamp", kWrong).wrong > 0, "lose,stamp");
        want(run(600, 64u, "lose,rest,settled", kWrong).wrong > 0, "lose,rest,settled");
        want(run(300, 9u, "lose,rest", kAudit).audit > 0, "lose,rest");
        // The join keeps the drive thread from ever starting early, so step 1 and the guard of the ring only count when the last
        // launches of a request are missing, because a pass was given up. Step 1 alone holds then.
        want(run(150, 104u, "cut").wrong == 0, "a pass that was given up must not give wrong bytes");
        want(run(150, 104u, "cut,step1", kWrong).wrong > 0, "cut,step1");
        // The guard of the ring stands behind step 1: alone it holds up to the next release.
        want(run(150, 108u, "cutend,cleared,step1,owner,layer").wrong == 0, "the guard of the ring alone");
        want(run(150, 108u, "cutend,cleared,step1,owner,layer,ring", kWrong).wrong > 0, "ring");
    }
    std::printf("%s test_tp1_rotate_model_host, %d of %d slots drive-writable, %d read-ahead\n", bad == 0 ? "PASS" : "FAIL", ND, S, Q);
    return bad == 0 ? 0 : 1;
}
