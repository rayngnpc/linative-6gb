// The control-flow-only module (README "Next": every reducible program's structure through spirv-val and pipeline
// creation): the program's structured events with every block empty and each conditional branch on a bit of a push
// constant, in a compute shell of one invocation.
#include "emit.h"
#include "spirv.h"

#include <utility>
#include <vector>

namespace xlat {

using spv::Module;

bool emit_structure_only(const Cfg& g, const Structure& s, Output& out) {
    Module m;
    const uint32_t t_void = m.t_void();
    const uint32_t t_bool = m.t_bool();
    const uint32_t t_u32 = m.t_u32();
    const uint32_t t_fn = m.t_fn(t_void);
    auto c = [&](uint32_t v) { return m.c_u32(v); };

    m.capability(spv::CapShader);
    Module::put(m.model, spv::OpMemoryModel, {0u, spv::MemoryGLSL450});

    std::vector<uint32_t> interface;
    const uint32_t st = m.id();
    Module::put(m.globals, spv::OpTypeStruct, {st, t_u32});
    m.decorate(st, spv::DecBlock);
    m.member_decorate(st, 0, spv::DecOffset, {0});
    const uint32_t v_push = m.variable(m.t_ptr(spv::PushConstant, st), spv::PushConstant);
    const uint32_t v_ladder = m.variable(m.t_ptr(spv::Private, t_u32), spv::Private);
    const uint32_t v_gin = m.variable(m.t_ptr(spv::Private, t_u32), spv::Private);
    interface.push_back(v_push);
    interface.push_back(v_ladder);
    interface.push_back(v_gin);

    const std::vector<Event>& ev = s.events;
    const uint32_t nb = uint32_t(g.blocks.size());
    auto block_tid = [&](uint32_t b) { return b + 1u; };
    auto cont_tid = [&](uint32_t b) { return nb + b + 1u; };

    std::vector<size_t> if_else(ev.size(), 0), if_end(ev.size(), 0);
    {
        std::vector<size_t> st_if;
        for (size_t i = 0; i < ev.size(); i++) {
            if (ev[i].kind == Event::branch_if)
                st_if.push_back(i);
            else if (ev[i].kind == Event::branch_else)
                if_else[st_if.back()] = i;
            else if (ev[i].kind == Event::branch_end) {
                if_end[st_if.back()] = i;
                st_if.pop_back();
            }
        }
    }

    std::vector<uint8_t> skipped, targeted, cont_target;
    bool uses_target = false;
    {
        std::vector<uint32_t> stack;
        std::vector<std::pair<uint8_t, uint32_t>> info; // kind (0 if, 1 block, 2 loop), node
        for (const Event& e : ev) {
            switch (e.kind) {
            case Event::open_loop:
            case Event::open_block:
            case Event::branch_if:
                stack.push_back(uint32_t(info.size()));
                info.push_back({uint8_t(e.kind == Event::open_loop ? 2 : e.kind == Event::open_block ? 1 : 0), e.a});
                skipped.push_back(0);
                targeted.push_back(0);
                cont_target.push_back(0);
                break;
            case Event::close_loop:
            case Event::close_block:
            case Event::branch_end:
                stack.pop_back();
                break;
            case Event::go_break: {
                bool seen_loop = false;
                uint32_t outer_loops = 0;
                std::vector<uint32_t> crossed_blocks;
                for (size_t k = stack.size(); k-- > 0;) {
                    auto [kind, node] = info[stack[k]];
                    if (kind == 0)
                        continue;
                    if (kind == 1 && node == e.b) {
                        if (!crossed_blocks.empty() || outer_loops > 0) {
                            for (uint32_t o : crossed_blocks)
                                skipped[o] = 1;
                            targeted[stack[k]] = 1;
                            uses_target = true;
                        }
                        break;
                    }
                    if (kind == 2) {
                        if (!seen_loop) {
                            seen_loop = true;
                            crossed_blocks.clear();
                        } else {
                            outer_loops++;
                        }
                    } else if (kind == 1) {
                        crossed_blocks.push_back(stack[k]);
                    }
                }
                break;
            }
            case Event::go_continue: {
                bool seen_loop = false;
                std::vector<uint32_t> crossed_blocks;
                for (size_t k = stack.size(); k-- > 0;) {
                    auto [kind, node] = info[stack[k]];
                    if (kind == 0)
                        continue;
                    if (kind == 2 && node == e.b) {
                        if (seen_loop) {
                            for (uint32_t o : crossed_blocks)
                                skipped[o] = 1;
                            cont_target[stack[k]] = 1;
                            uses_target = true;
                        }
                        break;
                    }
                    if (kind == 2) {
                        if (!seen_loop) {
                            seen_loop = true;
                            crossed_blocks.clear();
                        }
                    } else if (kind == 1 && seen_loop) {
                        crossed_blocks.push_back(stack[k]);
                    }
                }
                break;
            }
            default:
                break;
            }
        }
    }

    struct Frame {
        uint8_t kind = 0; // 0 if, 1 block, 2 loop, 3 tree_guard
        uint32_t node = 0, land = 0, cont = 0, ifm = 0, fall = 0, ordinal = 0;
        bool used = false;
    };
    std::vector<Frame> frames;
    bool open = false;
    auto start = [&](uint32_t lbl) {
        m.label(lbl);
        open = true;
    };
    auto branch = [&](uint32_t tgt) {
        if (!open)
            return;
        m.op0(spv::OpBranch, {tgt});
        open = false;
    };
    auto close_tree_guards = [&]() {
        while (!frames.empty() && frames.back().kind == 3) {
            const uint32_t after = frames.back().land;
            if (open)
                branch(after);
            start(after);
            frames.pop_back();
        }
    };
    auto simple_break_tid = [&](size_t idx, uint32_t& out_tid) -> bool {
        if (idx >= ev.size() || ev[idx].kind != Event::go_break)
            return false;
        uint32_t crossed_blocks = 0;
        for (size_t f = frames.size(); f-- > 0;) {
            if (frames[f].kind == 0 || frames[f].kind == 3)
                continue;
            if (frames[f].kind == 2)
                return false;
            if (frames[f].kind == 1 && frames[f].node == ev[idx].b) {
                out_tid = crossed_blocks > 0 ? block_tid(ev[idx].b) : 0u;
                return true;
            }
            if (frames[f].kind == 1)
                crossed_blocks++;
        }
        return false;
    };

    const uint32_t body = m.id();
    m.op0(spv::OpFunction, {t_void, body, 0, t_fn});
    start(m.id());
    if (uses_target)
        m.op0(spv::OpStore, {v_ladder, c(0)});

    uint32_t ordinal = 0;
    std::vector<bool> skip_else_stack;
    for (size_t ei = 0; ei < ev.size(); ei++) {
        const Event& e = ev[ei];
        switch (e.kind) {
        case Event::open_loop: {
            Frame f{2, e.a, m.id(), m.id(), 0, 0, ordinal++, false};
            const uint32_t hdr = m.id(), lbody = m.id();
            if (open)
                branch(hdr);
            start(hdr);
            m.op0(spv::OpLoopMerge, {f.land, f.cont, 0});
            m.op0(spv::OpBranch, {lbody});
            start(lbody);
            f.ifm = hdr;
            frames.push_back(f);
            break;
        }
        case Event::close_loop: {
            close_tree_guards();
            Frame& fl = frames.back();
            if (open) {
                if (cont_target[fl.ordinal]) {
                    const uint32_t v = m.op(spv::OpLoad, t_u32, {v_ladder});
                    const uint32_t is_c = m.op(spv::OpIEqual, t_bool, {v, c(cont_tid(fl.node))});
                    const uint32_t do_c = m.id(), unr = m.id();
                    fl.used = true;
                    m.op0(spv::OpSelectionMerge, {unr, 0});
                    m.op0(spv::OpBranchConditional, {is_c, do_c, fl.land});
                    m.label(do_c);
                    m.op0(spv::OpStore, {v_ladder, c(0)});
                    m.op0(spv::OpBranch, {fl.cont});
                    m.label(unr);
                    m.op0(spv::OpUnreachable, {});
                    open = false;
                } else {
                    fl.used = true;
                    branch(fl.land);
                }
            }
            const Frame f = fl;
            start(f.cont);
            branch(f.ifm);
            start(f.land);
            if (f.used) {
                open = true;
            } else {
                m.op0(spv::OpUnreachable, {});
                open = false;
            }
            frames.pop_back();
            break;
        }
        case Event::open_block:
            frames.push_back(Frame{1, e.a, 0, 0, 0, 0, ordinal++, false});
            break;
        case Event::close_block: {
            close_tree_guards();
            const Frame f = frames.back();
            frames.pop_back();
            const bool is_skip = skipped[f.ordinal] != 0;
            const bool is_tgt = targeted[f.ordinal] != 0;
            if (!is_skip) {
                if (is_tgt && open)
                    m.op0(spv::OpStore, {v_ladder, c(0)});
            } else if (open) {
                const uint32_t v = m.op(spv::OpLoad, t_u32, {v_ladder});
                uint32_t run = m.op(spv::OpIEqual, t_bool, {v, c(0)});
                if (is_tgt)
                    run = m.op(spv::OpLogicalOr, t_bool, {run, m.op(spv::OpIEqual, t_bool, {v, c(block_tid(f.node))})});
                const uint32_t do_tree = m.id(), after = m.id();
                m.op0(spv::OpSelectionMerge, {after, 0});
                m.op0(spv::OpBranchConditional, {run, do_tree, after});
                start(do_tree);
                if (is_tgt)
                    m.op0(spv::OpStore, {v_ladder, c(0)});
                frames.push_back(Frame{3, f.node, after, 0, after, 0, 0, true});
            }
            break;
        }
        case Event::node:
            break;
        case Event::branch_if: {
            const uint32_t bits = m.op(spv::OpLoad, t_u32, {v_gin});
            const uint32_t masked = m.op(spv::OpBitwiseAnd, t_u32, {bits, c(1u << (e.a & 31))});
            const uint32_t cond = m.op(spv::OpINotEqual, t_bool, {masked, c(0)});
            const size_t el = if_else[ei], en = if_end[ei];
            uint32_t tid_t = 0, tid_f = 0;
            const bool empty_taken = el == ei + 2 && simple_break_tid(ei + 1, tid_t);
            const bool empty_else = en == el + 2 && simple_break_tid(el + 1, tid_f);
            if (empty_taken && empty_else) {
                if (tid_t != 0 || tid_f != 0)
                    m.op0(spv::OpStore, {v_ladder, m.op(spv::OpSelect, t_u32, {cond, c(tid_t), c(tid_f)})});
                ordinal++;
                ei = en;
                break;
            }
            if (empty_taken && tid_t != 0)
                m.op0(spv::OpStore, {v_ladder, m.op(spv::OpSelect, t_u32, {cond, c(tid_t), c(0)})});
            else if (empty_else && tid_f != 0)
                m.op0(spv::OpStore, {v_ladder, m.op(spv::OpSelect, t_u32, {cond, c(0), c(tid_f)})});
            Frame f{0, e.a, 0, 0, m.id(), empty_else ? 0u : m.id(), ordinal++, empty_taken || empty_else};
            const uint32_t taken = empty_taken ? f.ifm : m.id();
            const uint32_t fall = empty_else ? f.ifm : f.fall;
            m.op0(spv::OpSelectionMerge, {f.ifm, 0});
            m.op0(spv::OpBranchConditional, {cond, taken, fall});
            open = false;
            frames.push_back(f);
            skip_else_stack.push_back(empty_else);
            if (empty_taken)
                ei++;
            else
                start(taken);
            break;
        }
        case Event::branch_else: {
            close_tree_guards();
            Frame& f = frames.back();
            if (open) {
                f.used = true;
                branch(f.ifm);
            }
            if (skip_else_stack.back())
                ei++;
            else
                start(f.fall);
            break;
        }
        case Event::branch_end: {
            close_tree_guards();
            const Frame f = frames.back();
            if (open) {
                branch(f.ifm);
                const bool u = true;
                start(f.ifm);
                open = u;
            } else {
                start(f.ifm);
                if (f.used) {
                    open = true;
                } else {
                    m.op0(spv::OpUnreachable, {});
                    open = false;
                }
            }
            frames.pop_back();
            skip_else_stack.pop_back();
            break;
        }
        case Event::go_continue: {
            size_t loop_in = frames.size();
            for (size_t f = frames.size(); f-- > 0;) {
                if (frames[f].kind != 2)
                    continue;
                if (loop_in == frames.size())
                    loop_in = f;
                if (frames[f].node == e.b) {
                    if (loop_in == f) {
                        branch(frames[f].cont);
                    } else {
                        m.op0(spv::OpStore, {v_ladder, c(cont_tid(e.b))});
                        frames[loop_in].used = true;
                        branch(frames[loop_in].land);
                    }
                    break;
                }
            }
            break;
        }
        case Event::go_break: {
            size_t loop_in = frames.size();
            uint32_t outer_loops = 0, crossed_blocks = 0;
            for (size_t f = frames.size(); f-- > 0;) {
                if (frames[f].kind == 0 || frames[f].kind == 3)
                    continue;
                if (frames[f].kind == 1 && frames[f].node == e.b) {
                    if (loop_in != frames.size()) {
                        if (crossed_blocks > 0 || outer_loops > 0)
                            m.op0(spv::OpStore, {v_ladder, c(block_tid(e.b))});
                        frames[loop_in].used = true;
                        branch(frames[loop_in].land);
                    } else {
                        if (crossed_blocks > 0)
                            m.op0(spv::OpStore, {v_ladder, c(block_tid(e.b))});
                        for (size_t k = frames.size(); k-- > f + 1;) {
                            if (frames[k].kind == 0 || frames[k].kind == 3) {
                                frames[k].used = true;
                                branch(frames[k].ifm);
                                break;
                            }
                        }
                    }
                    break;
                }
                if (frames[f].kind == 2) {
                    if (loop_in == frames.size()) {
                        loop_in = f;
                        crossed_blocks = 0;
                    } else {
                        outer_loops++;
                    }
                } else if (frames[f].kind == 1) {
                    crossed_blocks++;
                }
            }
            break;
        }
        case Event::go_return:
            m.op0(spv::OpReturn, {});
            open = false;
            break;
        }
    }
    close_tree_guards();
    if (open)
        m.op0(spv::OpUnreachable, {});
    m.op0(spv::OpFunctionEnd, {});

    const uint32_t fn = m.id();
    m.op0(spv::OpFunction, {t_void, fn, 0, t_fn});
    m.label(m.id());
    m.op0(spv::OpStore, {v_gin, m.op(spv::OpLoad, t_u32,
                                     {m.op(spv::OpAccessChain, m.t_ptr(spv::PushConstant, t_u32), {v_push, c(0)})})});
    m.op(spv::OpFunctionCall, t_void, {body});
    m.op0(spv::OpReturn, {});
    m.op0(spv::OpFunctionEnd, {});

    std::vector<uint32_t> ep = {spv::ModelGLCompute, fn};
    Module::put_string(ep, "main");
    ep.insert(ep.end(), interface.begin(), interface.end());
    Module::put(m.entries, spv::OpEntryPoint, ep.data(), ep.size());
    Module::put(m.modes, spv::OpExecutionMode, {fn, spv::ModeLocalSize, 1, 1, 1});
    out.spirv = m.finish();
    return true;
}

} // namespace xlat
