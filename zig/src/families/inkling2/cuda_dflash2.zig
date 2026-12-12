//! CUDA DFlash2: validated load, target-tap absorption and held blocks (block_size <= 16, layers <= 8).
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const lanes = @import("lanes");
const engine = @import("loop_engine.zig");
const target_ops = @import("ops.zig");
const cfg = @import("cuda_dflash2_config.zig");
const weights = @import("cuda_dflash2_weights.zig");
const ops = @import("cuda_dflash2_ops.zig");
const sys = @import("sys");
const round_costs = @import("cuda_round_costs.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
/// Inkling 2 Mini's served acceptance by depth (c2/c3 price logs); first 7 match block=8, tail extends to block=16.
const draft_prior = [_]f64{ 0.60, 0.65, 0.62, 0.60, 0.57, 0.54, 0.50, 0.47, 0.44, 0.41, 0.39, 0.37, 0.35, 0.33, 0.31 };
fn nowMs() f64 {
    var ts: sys.c.timespec = undefined;
    _ = sys.c.clock_gettime(sys.c.CLOCK.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
}
const absorb_rows = 256;
const hold_counts = [_]usize{ 1, 2, 4, 8 }; // streams a hold pass is timed at (capped at those reserved)
pub const max_chunks = (cfg.window_size + cfg.max_block_size + 127) / 128;

const scratch_fields = [_][]const u8{
    "ids",  "resid", "x",  "xc",   "dyn", "q_raw", "k_raw",  "v_raw", "q",    "kb",  "vb",  "part",
    "attn", "y",     "yc", "gate", "up",  "act",   "logits", "hid",   "tval", "tid", "seq", "fcx",
    "hctx", "ck",    "cv",
};

pub fn scratchSizesFor(block: usize) [scratch_fields.len]usize {
    const n = cfg.hold_batch * block; // a pass's blocks back to back
    const d = n; // the vocab and selector rows of a whole pass (each block's first row too: one dense pass)
    const a = absorb_rows;
    const bf = 2;
    return .{
        n * 4,
        n * cfg.hidden * 4,
        n * cfg.hidden * bf,
        n * cfg.hidden * bf,
        n * cfg.dyn_width * bf,
        n * cfg.query_width * bf,
        n * cfg.kv_width * bf,
        n * cfg.kv_width * bf,
        n * cfg.query_width * bf,
        n * cfg.kv_width * bf,
        n * cfg.kv_width * bf,
        n * cfg.q_heads * max_chunks * 132 * 4,
        n * cfg.query_width * bf,
        n * cfg.hidden * bf,
        n * cfg.hidden * bf,
        n * cfg.intermediate * bf,
        n * cfg.intermediate * bf,
        n * cfg.intermediate * bf,
        d * cfg.padded_vocab * bf,
        d * cfg.rank * bf,
        cfg.hold_batch * (block - 1) * cfg.top_k * 4,
        cfg.hold_batch * (block - 1) * cfg.top_k * 4,
        n * 4,
        a * cfg.hidden * bf,
        a * cfg.hidden * bf,
        a * cfg.kv_width * bf,
        a * cfg.kv_width * bf,
    };
}

pub fn scratchSizes() [scratch_fields.len]usize {
    return scratchSizesFor(cfg.block_size);
}

pub fn scratchBytesFor(block: usize) u64 {
    var total: u64 = 0;
    for (scratchSizesFor(block)) |size| total += size;
    return total;
}

pub fn scratchBytes() u64 {
    return scratchBytesFor(cfg.block_size);
}

pub fn streamBytesFor(n_layers: usize) u64 {
    return @as(u64, n_layers) * 2 * cfg.ring_size * cfg.kv_width * 2;
}

pub fn streamBytes() u64 {
    return streamBytesFor(cfg.layers_n);
}

const Scratch = struct {
    ids: cuda.DeviceBuffer,
    resid: cuda.DeviceBuffer,
    x: cuda.DeviceBuffer,
    xc: cuda.DeviceBuffer,
    dyn: cuda.DeviceBuffer,
    q_raw: cuda.DeviceBuffer,
    k_raw: cuda.DeviceBuffer,
    v_raw: cuda.DeviceBuffer,
    q: cuda.DeviceBuffer,
    kb: cuda.DeviceBuffer,
    vb: cuda.DeviceBuffer,
    part: cuda.DeviceBuffer,
    attn: cuda.DeviceBuffer,
    y: cuda.DeviceBuffer,
    yc: cuda.DeviceBuffer,
    gate: cuda.DeviceBuffer,
    up: cuda.DeviceBuffer,
    act: cuda.DeviceBuffer,
    logits: cuda.DeviceBuffer,
    hid: cuda.DeviceBuffer,
    tval: cuda.DeviceBuffer,
    tid: cuda.DeviceBuffer,
    seq: cuda.DeviceBuffer,
    fcx: cuda.DeviceBuffer,
    hctx: cuda.DeviceBuffer,
    ck: cuda.DeviceBuffer,
    cv: cuda.DeviceBuffer,

    fn init(d: *const cuda.Driver, block: usize) !Scratch {
        @setEvalBranchQuota(10_000);
        const sizes = scratchSizesFor(block);
        var s: Scratch = undefined;
        var made: usize = 0;
        errdefer inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| if (i < made) @field(s, name).free();
        inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| {
            @field(s, name) = try cuda.DeviceBuffer.alloc(d, sizes[i]);
            made += 1;
        }
        return s;
    }

    fn deinit(s: *Scratch) void {
        inline for (@typeInfo(Scratch).@"struct".field_names) |name| @field(s, name).free();
        s.* = undefined;
    }
};

pub const Lane = struct {
    k: [cfg.max_layers]cuda.DeviceBuffer = undefined,
    v: [cfg.max_layers]cuda.DeviceBuffer = undefined,
    n_layers: usize = cfg.layers_n,
    from: u64 = 0,
    end: u64 = 0,
    held: [cfg.max_block_size - 1]u32 = @splat(0),
    held_len: u32 = 0,

    pub fn init(d: *const cuda.Driver, stream: cuda.Stream, n_layers: usize) !Lane {
        var l: Lane = .{ .n_layers = n_layers };
        var made: usize = 0;
        errdefer for (0..made) |i| {
            l.k[i].free();
            l.v[i].free();
        };
        for (0..n_layers) |i| {
            l.k[i] = try cuda.DeviceBuffer.alloc(d, cfg.ring_size * cfg.kv_width * 2);
            errdefer l.k[i].free();
            l.v[i] = try cuda.DeviceBuffer.alloc(d, cfg.ring_size * cfg.kv_width * 2);
            errdefer l.v[i].free();
            made += 1;
        }
        errdefer cuda.completion.drain(d, stream, "DFlash2 context initialization did not drain");
        for (l.k[0..n_layers], l.v[0..n_layers]) |key, value| {
            try key.fill8(0, stream.handle);
            try value.fill8(0, stream.handle);
        }
        return l;
    }

    pub fn deinit(l: *Lane) void {
        for (0..l.n_layers) |i| {
            l.k[i].free();
            l.v[i].free();
        }
        l.* = undefined;
    }

    fn reset(l: *Lane) void {
        l.from = 0;
        l.end = 0;
        l.held_len = 0;
    }
};

pub const Opened = struct {
    drafter: dr.Drafter,
    ctx: *anyopaque,
    close: *const fn (*anyopaque) void,
    reserve: *const fn (*anyopaque, u32) anyerror!void,
    prepare: ?struct { ctx: *anyopaque, run: *const fn (*anyopaque) anyerror!dr.Facts, bytes: usize } = null,
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    target: *const engine.Model,
    target_kernels: *const engine.Kernels,
    s: cuda.Stream,
    config: cfg.Config,
    loaded: weights.Weights,
    kernels: ops.Kernels,
    scratch: Scratch,
    contexts: std.AutoHashMapUnmanaged(*Stream, usize) = .empty,
    lanes: [engine.max_slots]?Lane = @splat(null),
    used: [engine.max_slots]bool = @splat(false),
    reserved: usize = 0,
    step_ms: f64 = 0,
    io: std.Io,
    shared: [round_costs.widths.len]lanes.config.Cost = undefined, // the target's verify forwards by total rows
    n_shared: usize = 0, // none timed: shared rounds decode plain
    hold: [hold_counts.len]lanes.hold_price.HoldCost = undefined, // one batched hold pass by streams (to reserved)

    pub fn init(gpa: std.mem.Allocator, io: std.Io, target: *const engine.Model, target_kernels: *const engine.Kernels, s: cuda.Stream, dir: []const u8) !*Drafter {
        const c = try cfg.readConfig(gpa, io, dir, &target.w.c);
        var ck = try core.Checkpoint.openModel(gpa, io, dir);
        defer ck.close();
        defer ck.release();
        var loaded = try weights.Weights.load(target.d, &ck, c.layers);
        errdefer loaded.deinit();
        var kernels = try ops.Kernels.load(target.d);
        errdefer kernels.unload();
        var scratch = try Scratch.init(target.d, c.block);
        errdefer scratch.deinit();
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        d.* = .{ .gpa = gpa, .target = target, .target_kernels = target_kernels, .s = s, .config = c, .loaded = loaded, .kernels = kernels, .scratch = scratch, .io = io };
        errdefer d.contexts.deinit(gpa);
        try d.reserve(1);
        errdefer for (&d.lanes) |*lane| if (lane.*) |*l| l.deinit();
        try d.warm();
        std.log.info("inkling2 CUDA DFlash2: loaded {s} (layers={d}, block={d}, top_k={d}, block_ms={d:.2})", .{ dir, c.layers, c.block, c.top_k, d.step_ms * @as(f64, @floatFromInt(c.block - 1)) });
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        d.s.synchronize() catch {};
        for (&d.lanes) |*lane| if (lane.*) |*l| l.deinit();
        d.contexts.deinit(d.gpa);
        d.scratch.deinit();
        d.kernels.unload();
        d.loaded.deinit();
        d.gpa.destroy(d);
    }

    pub fn reserve(d: *Drafter, streams: u32) !void {
        if (streams > engine.max_slots) return error.DraftStreamCapacity;
        while (d.reserved < streams) {
            const i = d.reserved;
            d.lanes[i] = try Lane.init(d.target.d, d.s, d.config.layers);
            d.reserved += 1;
        }
        if (streams >= 2 and d.n_shared == 0) try d.price(streams);
    }

    /// Shared rounds' prices once the target holds `streams` slots: its verify forwards and one held block.
    fn price(d: *Drafter, streams: u32) !void {
        const n = try round_costs.time(@constCast(d.target), d.target_kernels, d.s, d.io, streams, d.config.block, &d.shared);
        const near = try d.holdMs(1, 0);
        for (&d.hold, hold_counts) |*h, k| {
            const at = @min(k, streams); // past the reserved count: the widest again, a duplicate the price reads alike
            h.* = .{ .streams = @intCast(at), .depth = d.config.block - 1, .ms = try d.holdMs(at, cfg.window_size - 1) };
        }
        d.n_shared = n;
        std.log.info("inkling2 CUDA DFlash2: a held block {d:.2} ms at position 0, {d:.2} at a full window; {d} batched {d:.2}", .{ near, d.hold[0].ms, d.hold[3].streams, d.hold[3].ms });
    }

    /// `k` held blocks at `anchor` as `holdFn` runs them (hold_batch a pass, one sync and download each), fastest of 3.
    fn holdMs(d: *Drafter, k: usize, anchor: u64) !f64 {
        defer for (d.lanes[0..k]) |*l| l.*.?.reset();
        var blocks: [engine.max_slots]Block = undefined;
        for (blocks[0..k], d.lanes[0..k]) |*b, *l| b.* = .{ .lane = &l.*.?, .pending = 2, .anchor = anchor };
        var best = std.math.inf(f64);
        for (0..4) |run| {
            const started = nowMs();
            var seq: [cfg.hold_batch * cfg.max_block_size]u32 = undefined;
            var at: usize = 0;
            while (at < k) : (at += cfg.hold_batch) try d.pass(blocks[at..@min(k, at + cfg.hold_batch)], &seq);
            if (run > 0) best = @min(best, nowMs() - started);
        }
        return best;
    }

    /// One pass of at most hold_batch `blocks`: encoded together, one sync, every walk downloaded at once into `seq`.
    fn pass(d: *Drafter, blocks: []const Block, seq: *[cfg.hold_batch * cfg.max_block_size]u32) !void {
        try d.encodeBlocks(blocks);
        try d.s.synchronize();
        try d.scratch.seq.download(0, std.mem.sliceAsBytes(seq[0 .. blocks.len * d.config.block]));
    }

    pub fn opened(d: *Drafter) Opened {
        return .{ .drafter = d.drafter(), .ctx = d, .close = closeOpened, .reserve = reserveOpened };
    }

    fn closeOpened(ptr: *anyopaque) void {
        const d: *Drafter = @ptrCast(@alignCast(ptr));
        const target = @constCast(d.target);
        d.deinit();
        target.clearDFlashTaps();
    }

    fn reserveOpened(ptr: *anyopaque, streams: u32) !void {
        const d: *Drafter = @ptrCast(@alignCast(ptr));
        try d.reserve(streams);
    }

    pub fn drafter(d: *Drafter) dr.Drafter {
        return .{ .kind = "DFlash2", .ptr = d, .vtable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn } };
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(_: *anyopaque) []const u32 {
        return &engine.tap_layers;
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const d = cast(ptr);
        // shared rounds draft only where the target's timed rows and one serial block a held stream pay; untimed: plain
        const timed = d.n_shared > 0;
        const depth = d.config.block - 1;
        return .{ .fixed_block = true, .limit_shared_drafts = true, .depth = depth, .step_ms = d.step_ms, .prior = draft_prior[0..depth], .plain_guard = false, .shared_heads = timed, .copy_first = true, .stream_bytes = @intCast(streamBytesFor(d.config.layers)), .shared_costs = d.shared[0..d.n_shared], .hold_costs = if (timed) &d.hold else &.{} };
    }

    fn openFn(ptr: *anyopaque, stream: *Stream) anyerror!void {
        const d = cast(ptr);
        if (d.contexts.contains(stream)) return error.DraftStreamOpen;
        for (d.used[0..d.reserved], 0..) |used, i| if (!used) {
            d.lanes[i].?.reset();
            d.used[i] = true;
            d.contexts.put(d.gpa, stream, i) catch |err| {
                d.used[i] = false;
                return err;
            };
            return;
        };
        return error.DraftStreamCapacity;
    }

    fn laneFor(d: *Drafter, stream: *Stream) !*Lane {
        const i = d.contexts.get(stream) orelse return error.DraftStreamUnknown;
        if (i >= d.reserved or !d.used[i]) return error.DraftStreamUnknown;
        return &d.lanes[i].?;
    }

    fn releaseFn(ptr: *anyopaque, stream: *Stream) void {
        const d = cast(ptr);
        d.s.synchronize() catch {};
        if (d.contexts.fetchRemove(stream)) |entry| {
            d.lanes[entry.value].?.reset();
            d.used[entry.value] = false;
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = cast(ptr);
        for (streams, out) |stream, tokens| {
            const lane = try d.laneFor(stream);
            if (tokens.len > lane.held_len) return error.DraftHeldFewer;
            @memcpy(tokens, lane.held[0..tokens.len]);
        }
    }

    fn linear(d: *Drafter, weight: u64, x: u64, out: u64, rows: usize, j: usize, width: usize) !void {
        try target_ops.rowdot(&d.target_kernels.glue, d.s, x, weight, out, rows, j, width, true, false);
    }

    fn absorbRows(d: *Drafter, lane: *Lane, taps: u64, start: u64, rows: usize) !void {
        const s = &d.scratch;
        try d.linear(d.loaded.fc, taps, s.fcx.ptr, rows, cfg.hidden, 4 * cfg.hidden);
        try ops.norm16(&d.kernels, d.s, s.fcx.ptr, d.loaded.hidden_norm, s.hctx.ptr, rows, &d.config);
        for (d.loaded.activeLayers(), 0..) |layer, i| {
            try d.linear(layer.k_proj, s.hctx.ptr, s.ck.ptr, rows, cfg.kv_width, cfg.hidden);
            try d.linear(layer.v_proj, s.hctx.ptr, s.cv.ptr, rows, cfg.kv_width, cfg.hidden);
            try ops.ctxKv(&d.kernels, d.s, s.ck.ptr, s.cv.ptr, layer.k_norm, lane.k[i].ptr, lane.v[i].ptr, rows, start, &d.config);
        }
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const d = cast(ptr);
        if (items.len == 0) return;
        const row_bytes = cfg.taps_n * cfg.hidden * 2;
        const keep_window: u64 = cfg.window_size + d.config.block;
        for (items) |item| {
            const lane = try d.laneFor(item.stream);
            const f = item.features;
            if (f.space != .device or f.dtype != .bf16 or f.row_bytes != row_bytes) return error.DraftFeaturesUnsupported;
            if (item.rows != null) return error.TreesNotBuilt;
            if (f.rows == 0 or f.rows > 1048576) return error.DraftFeaturesUnsupported;
            if (item.start < lane.end) return error.DraftContextGap;
            if (item.start > lane.end) lane.from = item.start;
            const end = std.math.add(u64, item.start, f.rows) catch return error.DraftFeaturesUnsupported;
            const keep_from = if (item.prompt) @max(item.start, item.stream.prompt_len -| keep_window) else item.start;
            if (keep_from > lane.from and keep_from > lane.end) lane.from = keep_from;
            var position = keep_from;
            while (position < end) {
                const rows: usize = @intCast(@min(absorb_rows, end - position));
                const offset = f.offset + @as(usize, @intCast(position - item.start)) * row_bytes;
                if (offset > std.math.maxInt(u64) - f.buffer) return error.DraftFeaturesUnsupported;
                try d.absorbRows(lane, f.buffer + offset, position, rows);
                position += rows;
            }
            lane.end = end;
            lane.held_len = 0;
        }
    }

    /// A stream's block: its lane, the pending token and the anchor its drafts follow.
    const Block = struct { lane: *Lane, pending: u32, anchor: u64 };

    fn encodeBlock(d: *Drafter, lane: *Lane, pending: u32, anchor: u64) !void {
        return d.encodeBlocks(&.{.{ .lane = lane, .pending = pending, .anchor = anchor }});
    }

    /// Blocks back to back: dense and vocab projections once over every row; positions, attention and walks a block.
    fn encodeBlocks(d: *Drafter, blocks: []const Block) !void {
        const block = d.config.block;
        if (blocks.len == 0 or blocks.len > cfg.hold_batch) return error.DFlash2Shape;
        const rows = blocks.len * block;
        const s = &d.scratch;
        var ids: [cfg.hold_batch * cfg.max_block_size]u32 = @splat(d.config.mask);
        var args: [cfg.hold_batch]ops.AttendArgs = undefined;
        for (blocks, 0..) |b, i| {
            if (b.anchor > std.math.maxInt(u32) - block or b.lane.from > b.anchor) return error.DraftContextGap;
            ids[i * block] = b.pending;
            const lo = @max(b.lane.from, (b.anchor + 1) -| cfg.window_size);
            const retained: u32 = @intCast(b.anchor - lo);
            const keys = retained + block;
            args[i] = .{
                .rows = block,
                .anchor = @intCast(b.anchor),
                .from = @intCast(b.lane.from),
                .lo = @intCast(lo),
                .retained = retained,
                .keys = keys,
                .window = cfg.window_size,
                .ring = cfg.ring_size,
                .chunks = try ops.chunks(keys),
                .scale = 1.0 / @sqrt(128.0),
            };
        }
        try s.ids.uploadAsync(0, std.mem.sliceAsBytes(ids[0..rows]), d.s.handle);
        try s.seq.uploadAsync(0, std.mem.sliceAsBytes(ids[0..rows]), d.s.handle); // each walk reads its pending first
        try ops.embed(&d.kernels, d.s, s.ids.ptr, d.target.w.embed, d.target.w.embed_norm, s.resid.ptr, rows, true, &d.config);
        const q_row = cfg.query_width * 2;
        const kv_row = cfg.kv_width * 2;
        const part_row = cfg.q_heads * max_chunks * 132 * 4;
        for (d.loaded.activeLayers(), 0..) |layer, li| {
            try ops.norm(&d.kernels, d.s, s.resid.ptr, s.yc.ptr, layer.in_norm, s.x.ptr, rows, li > 0, &d.config);
            try d.linear(layer.attn_conv.proj, s.x.ptr, s.dyn.ptr, rows, cfg.dyn_width, cfg.hidden);
            try ops.conv(&d.kernels, d.s, s.x.ptr, s.dyn.ptr, layer.attn_conv.base, s.xc.ptr, rows, 0, block);
            try d.linear(layer.q_proj, s.xc.ptr, s.q_raw.ptr, rows, cfg.query_width, cfg.hidden);
            try d.linear(layer.k_proj, s.xc.ptr, s.k_raw.ptr, rows, cfg.kv_width, cfg.hidden);
            try d.linear(layer.v_proj, s.xc.ptr, s.v_raw.ptr, rows, cfg.kv_width, cfg.hidden);
            for (blocks, args[0..blocks.len], 0..) |b, a, i| {
                const r = i * block;
                try ops.blockQkv(&d.kernels, d.s, s.q_raw.ptr + r * q_row, s.k_raw.ptr + r * kv_row, s.v_raw.ptr + r * kv_row, layer.q_norm, layer.k_norm, s.q.ptr + r * q_row, s.kb.ptr + r * kv_row, s.vb.ptr + r * kv_row, b.anchor, &d.config);
                try ops.attend(&d.kernels, d.s, s.q.ptr + r * q_row, s.kb.ptr + r * kv_row, s.vb.ptr + r * kv_row, b.lane.k[li].ptr, b.lane.v[li].ptr, s.part.ptr + r * part_row, s.attn.ptr + r * q_row, a, block);
            }
            try d.linear(layer.o_proj, s.attn.ptr, s.y.ptr, rows, cfg.hidden, cfg.query_width);
            try ops.conv(&d.kernels, d.s, s.y.ptr, s.dyn.ptr, layer.attn_conv.base, s.yc.ptr, rows, 1, block);
            try ops.norm(&d.kernels, d.s, s.resid.ptr, s.yc.ptr, layer.post_norm, s.x.ptr, rows, true, &d.config);
            try d.linear(layer.mlp_conv.proj, s.x.ptr, s.dyn.ptr, rows, cfg.dyn_width, cfg.hidden);
            try ops.conv(&d.kernels, d.s, s.x.ptr, s.dyn.ptr, layer.mlp_conv.base, s.xc.ptr, rows, 0, block);
            try d.linear(layer.gate_proj, s.xc.ptr, s.gate.ptr, rows, cfg.intermediate, cfg.hidden);
            try d.linear(layer.up_proj, s.xc.ptr, s.up.ptr, rows, cfg.intermediate, cfg.hidden);
            try ops.silu(&d.kernels, d.s, s.gate.ptr, s.up.ptr, s.act.ptr, rows * cfg.intermediate, block);
            try d.linear(layer.down_proj, s.act.ptr, s.y.ptr, rows, cfg.hidden, cfg.intermediate);
            try ops.conv(&d.kernels, d.s, s.y.ptr, s.dyn.ptr, layer.mlp_conv.base, s.yc.ptr, rows, 1, block);
        }
        try ops.norm(&d.kernels, d.s, s.resid.ptr, s.yc.ptr, d.loaded.norm, s.x.ptr, rows, true, &d.config);
        if (blocks.len == 1) { // one block: its draft rows alone, as before
            const x_draft = s.x.ptr + cfg.hidden * 2;
            try d.linear(d.target.w.unembed, x_draft, s.logits.ptr, block - 1, cfg.padded_vocab, cfg.hidden);
            try d.linear(d.loaded.hidden_proj, x_draft, s.hid.ptr, block - 1, cfg.rank, cfg.hidden);
            try ops.topk(&d.kernels, d.s, s.logits.ptr, s.tval.ptr, s.tid.ptr, block - 1, block);
            return ops.walk(&d.kernels, d.s, s.tval.ptr, s.tid.ptr, s.hid.ptr, d.loaded.pred_cb, d.loaded.succ_cb, s.seq.ptr, &d.config);
        }
        try d.linear(d.target.w.unembed, s.x.ptr, s.logits.ptr, rows, cfg.padded_vocab, cfg.hidden);
        try d.linear(d.loaded.hidden_proj, s.x.ptr, s.hid.ptr, rows, cfg.rank, cfg.hidden);
        const cand = (block - 1) * cfg.top_k * 4;
        for (0..blocks.len) |i| {
            const r = i * block + 1; // the block's first draft row
            try ops.topk(&d.kernels, d.s, s.logits.ptr + r * cfg.padded_vocab * 2, s.tval.ptr + i * cand, s.tid.ptr + i * cand, block - 1, block);
            try ops.walk(&d.kernels, d.s, s.tval.ptr + i * cand, s.tid.ptr + i * cand, s.hid.ptr + r * cfg.rank * 2, d.loaded.pred_cb, d.loaded.succ_cb, s.seq.ptr + i * block * 4, &d.config);
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = cast(ptr);
        const block = d.config.block;
        var at: usize = 0;
        while (at < items.len) : (at += cfg.hold_batch) {
            const batch = items[at..@min(items.len, at + cfg.hold_batch)];
            var blocks: [cfg.hold_batch]Block = undefined;
            for (batch, blocks[0..batch.len]) |item, *b| { // every refusal before any launch
                const lane = try d.laneFor(item.stream);
                if (item.depth == 0 or item.position == 0) return error.DraftDepth;
                const anchor = item.position - 1;
                if (lane.end != anchor) return error.DraftContextGap;
                if (item.pending >= cfg.valid_vocab) return error.DraftToken;
                b.* = .{ .lane = lane, .pending = item.pending, .anchor = anchor };
            }
            var seq: [cfg.hold_batch * cfg.max_block_size]u32 = undefined;
            try d.pass(blocks[0..batch.len], &seq);
            for (batch, blocks[0..batch.len], 0..) |item, b, i| {
                const depth: usize = @min(item.depth, block - 1);
                const walk = seq[i * block + 1 ..][0..depth];
                for (walk) |token| if (token >= cfg.valid_vocab) return error.DraftNonfinite;
                @memcpy(b.lane.held[0..depth], walk);
                b.lane.held_len = @intCast(depth);
            }
        }
    }

    fn warm(d: *Drafter) !void {
        const lane = &d.lanes[0].?;
        var elapsed: f64 = 0;
        for (0..3) |run| {
            const started = nowMs();
            try d.encodeBlock(lane, 2, 0);
            try d.s.synchronize();
            if (run == 2) elapsed = nowMs() - started;
        }
        d.step_ms = elapsed / @as(f64, @floatFromInt(d.config.block - 1));
    }
};

/// Entry point used by cuda_native.openDrafter after the real target model and stream exist.
pub fn open(gpa: std.mem.Allocator, io: std.Io, target: *const engine.Model, target_kernels: *const engine.Kernels, s: cuda.Stream, dir: []const u8) !Opened {
    const d = try Drafter.init(gpa, io, target, target_kernels, s, dir);
    return d.opened();
}

test {
    _ = @import("cuda_dflash2_test.zig");
}
