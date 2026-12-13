//! --drafter on the dense engine: a published DFlash2 over a recipe's taps, the shared graph and drafter on its ops.
const std = @import("std");
const lanes = @import("lanes");
const st = @import("core").safetensors;
const df = @import("dflash");
const backend = @import("backend.zig");
const pass = @import("pass.zig");
const Chain = pass.Chain;
const draft_ops = @import("dflash2_ops.zig");
const pricing = @import("dflash2_prices.zig");
const Prices = pricing.Prices;

const op = df.operators;
const dw = df.weights;
const dcfg = df.config;

/// The drafter's own cost a draft, for the lane rule's pricing before the first measured rounds.
const step_ms: f64 = 1.0;
pub const shared_blocks: lanes.config.SharedBlocks = .{ .rows = 64, .context = 4096 };

/// Recipe `R`'s drafter: `R.layer` copies each tapped step's post-block residual (Pass.tapLayer).
pub fn Drafter(comptime R: type) type {
    const Dense = backend.Dense(R);
    const Inner = df.drafter.Drafter(lanes);
    return struct {
        const Self = @This();
        gpa: std.mem.Allocator,
        io: std.Io,
        b: *Dense,
        file: st.File,
        graph: dw.Graph,
        ops: *draft_ops.Ops,
        inner: Inner,
        prices: Prices = .{},
        price_identity: ?pricing.Identity = null,

        /// The draft at `dir`, bound to the open target `b` and refused by name before any stream runs.
        pub fn init(gpa: std.mem.Allocator, io: std.Io, b: *Dense, dir: []const u8) !*Self {
            const g = b.m.g;
            const c = try readConfig(gpa, io, dir, g.hidden, g.vocab, g.layers, b.m.context);
            const path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors" });
            defer gpa.free(path);
            var file = st.File.open(gpa, io, path) catch return error.DFlash2Weights;
            errdefer file.close(io);
            const expected = try dw.names(gpa, c);
            defer dw.freeNames(gpa, expected);
            if (file.names.count() != expected.len) return error.DFlash2Tensors;
            for (expected) |n| if (!file.names.contains(n)) return error.DFlash2Tensors;
            const x = try gpa.create(Self);
            errdefer gpa.destroy(x);
            x.* = .{ .gpa = gpa, .io = io, .b = b, .file = file, .graph = undefined, .ops = undefined, .inner = undefined };
            x.graph = try dw.loadOwn(gpa, .{ .source = .{ .ptr = &x.file, .getFn = tensor }, .names = x.file.names.keys() }, c);
            errdefer x.graph.deinit();
            const e = b.e;
            x.ops = try draft_ops.Ops.init(gpa, .{ .d = b.d, .s = e.s, .k = e.k, .embed = e.w.embed, .head = R.head(e.w), .hidden = g.hidden, .vocab = g.vocab }, &x.graph, backend.round_rows);
            errdefer x.ops.deinit();
            const inner = try Inner.init(gpa, x.ops.ops(), &x.graph, .{ .ptr = x, .taps = taps, .cache = cache }, c.depth(), step_ms, backend.round_rows);
            x.inner = priced(inner, c);
            return x;
        }

        pub fn deinit(x: *Self) void {
            x.inner.deinit();
            x.ops.deinit();
            x.graph.deinit();
            x.file.close(x.io);
            x.gpa.destroy(x);
        }

        pub fn drafter(x: *Self) lanes.drafter.Drafter {
            return x.inner.drafter();
        }

        /// The host has attached the target pool and prepared the taps. No request owns any pages yet.
        pub fn reserve(x: *Self, streams: u32) !void {
            x.inner.lone_only = streams < 2;
            if (x.inner.lone_only) return;
            const pool = if (x.b.pool) |*p| p else return error.NoPages;
            const m = x.b.m;
            if (streams > m.slots or streams > m.pages or !pool.idle() or pool.census().kept != 0)
                return error.DFlash2TimingSlots;
            const key = if (x.price_identity) |id| id.key(x.gpa, x.io, x.b, streams, &x.inner, R.head(x.b.e.w).mode) catch null else null;
            const source = try x.prices.resolve(&x.inner, x.io, key, null, streams, pass.graphOn(), x);
            const costs = x.inner.shared_costs;
            const last = costs[costs.len - 1];
            std.log.info("dense CUDA DFlash2 over {d} slots: 1 row {d:.2} ms, {d} rows {d:.2} ms, serial hold {d:.2} ms, price_cache={s}", .{ streams, costs[0].ms, last.width, last.ms, x.inner.hold_costs[0].ms, @tagName(source) });
        }

        pub fn warm(x: *Self, streams: u32, sample: pricing.Sample) !void {
            const timer = Timer.init(x, streams);
            defer timer.unmap();
            try timer.map();
            try sample.warm(&timer);
        }

        pub fn calibrate(x: *Self, streams: u32) !pricing.Sample {
            const timer = Timer.init(x, streams);
            const block_ms = try x.holdMs(&timer.ids);
            defer timer.unmap();
            try timer.map();
            return pricing.Sample.measure(&timer, streams, x.inner.depth, block_ms);
        }

        const Timer = struct {
            x: *Self,
            streams: usize,
            ids: [backend.round_rows]u32 = undefined,

            fn init(x: *Self, streams: u32) Timer {
                var timer = Timer{ .x = x, .streams = streams };
                for (&timer.ids, 0..) |*id, i| id.* = @intCast((i * 7919 + 13) % x.b.m.g.vocab);
                return timer;
            }

            // Each chain fits one fresh page. The next lease rewrites its table before a forward can use it.
            fn map(t: *const Timer) !void {
                for (0..t.streams) |slot| try t.x.b.m.mapPages(t.x.b.e.s, slot, &.{@intCast(slot)}, 0);
                try t.x.b.e.s.synchronize();
            }

            fn unmap(t: *const Timer) void {
                for (0..t.streams) |slot| t.x.b.m.unmapPages(slot);
            }

            pub fn forward(t: *const Timer, rows: u32) !void {
                var chains: [backend.round_rows]Chain = undefined;
                try t.submit(spread(&chains, t.streams, t.ids[0..rows]), rows);
            }

            pub fn time(t: *const Timer, rows: u32) !f64 {
                var chains: [backend.round_rows]Chain = undefined;
                const batch = spread(&chains, t.streams, t.ids[0..rows]);
                const start = std.Io.Clock.awake.now(t.x.io);
                try t.submit(batch, rows);
                return elapsed(t.x.io, start);
            }

            fn submit(t: *const Timer, batch: []const Chain, rows: u32) !void {
                try t.x.b.runForward(batch, false, 0, rows);
                try t.x.b.e.s.synchronize();
            }
        };

        /// Holds run serially. Time the real block, lattice readback and selection over a committed prefix.
        fn holdMs(x: *Self, ids: []const u32) !f64 {
            const n = @min(ids.len - 1, x.b.m.context -| 1);
            if (n == 0) return error.PastContext;
            var stream = try lanes.Stream.init(x.gpa, .{ .id = "hold", .prompt = ids[0..n], .max_new = 1 });
            defer stream.deinit(x.gpa);
            const target = x.b.backend();
            defer x.b.tap_chunk_stream = null;
            try target.prefill(&stream);
            defer target.release(&stream);
            const dr = x.drafter();
            try dr.open(&stream);
            defer dr.release(&stream);
            const features = try target.features(&stream, dr.taps(), 0, @intCast(n));
            try dr.absorb(&.{.{ .stream = &stream, .features = features, .start = 0, .follow = ids[1..][0..n] }});
            try x.b.e.s.synchronize();
            const item: lanes.drafter.Hold = .{ .stream = &stream, .pending = ids[n], .position = n + 1, .depth = x.inner.depth };
            var best = std.math.inf(f64);
            for (0..4) |run| {
                const start = std.Io.Clock.awake.now(x.io);
                try dr.hold(&.{item});
                if (run != 0) best = @min(best, elapsed(x.io, start));
            }
            return best;
        }

        fn tensor(p: *anyopaque, name: []const u8) anyerror!@import("core").dflash_checkpoint.Tensor {
            const f: *const st.File = @ptrCast(@alignCast(p));
            return f.get(name) orelse error.MissingTensor;
        }

        fn of(p: *anyopaque) *Self {
            return @ptrCast(@alignCast(p));
        }

        /// The target's tapped rows [start, start + count), as the engine keeps them (no copy).
        fn taps(p: *anyopaque, s: *lanes.Stream, start: u64, count: u32) anyerror!op.View {
            const x = of(p);
            const f = try x.b.backend().features(s, x.graph.config.tapIds(), start, count);
            if (f.space != .device or f.dtype != .bf16 or f.rows != count or f.row_bytes != x.graph.config.tapWidth() * 2) return error.DFlash2TapWidth;
            return x.ops.tapView(f.buffer + f.offset, count);
        }

        /// The stream's draft caches: the drafter's entry for it (or the first free one) names them.
        fn cache(p: *anyopaque, s: *lanes.Stream) anyerror!u64 {
            const x = of(p);
            for (x.inner.entries, 0..) |e, i| if (e.stream == s) return x.ops.reset(i);
            for (x.inner.entries, 0..) |e, i| if (e.stream == null) return x.ops.reset(i);
            return error.DFlash2TooManyStreams;
        }

        pub fn explain(err: anyerror) ?[]const u8 {
            return words(err);
        }
    };
}

fn elapsed(io: std.Io, start: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6;
}

const widths = pricing.widths;

fn spread(chains: []Chain, streams: usize, ids: []const u32) []const Chain {
    const n = @min(streams, ids.len);
    var at: usize = 0;
    for (chains[0..n], 0..) |*ch, i| {
        const rows = ids.len / n + @intFromBool(i < ids.len % n);
        ch.* = .{ .slot = i, .p0 = 0, .tokens = ids[at..][0..rows] };
        at += rows;
    }
    return chains[0..n];
}

/// The draft's config at `dir`, bound to a target of `hidden`, `vocab` and `layers` steps served at `context`.
pub fn readConfig(a: std.mem.Allocator, io: std.Io, dir: []const u8, hidden: usize, vocab: usize, layers: usize, context: usize) !dcfg.Config {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch return error.DFlash2Config;
    defer a.free(text);
    var c = try dcfg.parseWith(a, text, .{ .layers = std.math.cast(u32, layers) orelse return error.DraftForAnotherTarget });
    try c.bind(hidden, vocab, layers);
    if (c.variant != .dflash2) return error.NotStockDFlash2;
    // a full-attention draft keeps the served context and a block past it; a sliding one its own window
    if (c.allFull()) c.history = std.math.cast(u32, context + c.block) orelse return error.DFlash2Config;
    try c.requireStock();
    return c;
}

/// `d` with each slot's draft caches declared, so lanes admission counts them before a stream opens.
pub fn priced(d: df.drafter.Drafter(lanes), c: dcfg.Config) df.drafter.Drafter(lanes) {
    var p = d;
    p.stream_bytes = draft_ops.Ops.slotBytes(c);
    return p;
}

/// The refusals a --drafter on the dense engine words; null: not one of these.
pub fn words(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.DraftForAnotherTarget, error.DraftTargetLayersMissing => "--drafter: this DFlash2 checkpoint was made for another target (its width, vocabulary or tapped step count differ)",
        error.NotStockDFlash2, error.UnsupportedDraftTaps => "--drafter: this DFlash2 checkpoint is not a published shape the CUDA dense engine admits (its taps, layers, norms or rope differ)",
        error.BadDraftConfig, error.DFlash2Config => "--drafter: the drafter's config.json is not a DFlash2 config this server reads",
        error.DraftLayerTypes => "--drafter: the drafter's layer_types does not name one attention type for each of its layers",
        error.DFlash2Weights, error.DFlash2Tensors, error.DraftTensorCoverage, error.DraftNativeDType, error.ProjectionShape => "--drafter: the drafter's model.safetensors does not hold the DFlash2 tensors its config names (BF16, by name and shape)",
        else => null,
    };
}

test "a dense --drafter binds only a DFlash2 for its own target, refused by name from config.json before any weight" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const nanbeige = dcfg.nanbeige_fixture;
    const Case = struct { text: []const u8, hidden: usize = 3072, vocab: usize = 166144, layers: usize = 44, err: ?anyerror };
    const cases = [_]Case{
        .{ .text = nanbeige, .err = null },
        // one pass's 22 steps is not the unrolled 44, and the 27B's draft binds its own target only
        .{ .text = nanbeige, .layers = 22, .err = error.DraftForAnotherTarget },
        .{ .text = nanbeige, .hidden = 4096, .err = error.DraftForAnotherTarget },
        .{ .text = nanbeige, .vocab = 151936, .err = error.DraftForAnotherTarget },
        .{ .text = dcfg.fixture, .layers = 64, .hidden = 5120, .vocab = 248320, .err = null },
        .{ .text = dcfg.fixture, .err = error.DraftForAnotherTarget },
    };
    for (cases) |k| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = k.text });
        const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir);
        // the directory holds config.json alone: a refusal here comes before any tensor or device buffer
        if (k.err) |e| {
            try std.testing.expectError(e, readConfig(a, io, dir, k.hidden, k.vocab, k.layers, 8192));
            try std.testing.expect(words(e) != null);
        } else _ = try readConfig(a, io, dir, k.hidden, k.vocab, k.layers, 8192);
    }
}

test "the published Nanbeige draft spans the served context and a block" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = dcfg.nanbeige_fixture });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    const c = try readConfig(a, io, dir, 3072, 166144, 44, 8192);
    try std.testing.expectEqual(@as(u32, 8200), c.span());
    try std.testing.expectEqualSlices(u32, &.{ 1, 10, 22, 32, 40 }, c.tapIds());
}

test "lanes admission counts a slot's draft caches: keys and values, 5 layers, 8327 rows of 1024 at context 8192" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = dcfg.nanbeige_fixture });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    const c = try readConfig(a, io, dir, 3072, 166144, 44, 8192);
    const slot: usize = 2 * 5 * (8200 - 1 + 128) * 1024 * 2;
    try std.testing.expectEqual(slot, draft_ops.Ops.slotBytes(c));
    var bare: df.drafter.Drafter(lanes) = .{ .gpa = a, .ops = undefined, .graph = undefined, .source = undefined, .depth = 7, .step_ms = step_ms, .entries = &.{} };
    var inner = priced(bare, c);
    const plain: lanes.drafted.Drafted = .{ .gpa = a, .target = undefined, .drafter = bare.drafter() };
    const wrapped: lanes.drafted.Drafted = .{ .gpa = a, .target = undefined, .drafter = inner.drafter() };
    try std.testing.expectEqual(@as(usize, 4096), try plain.streamBytes(4096));
    try std.testing.expectEqual(@as(usize, 4096) + slot, try wrapped.streamBytes(4096));
}

test "Nanbeige shared DFlash2 needs priced forward rows and pays serial holds at c4 and c8" {
    for ([_]usize{ 4, 8 }) |n| {
        const short = try grantCounts(n, .{});
        try std.testing.expectEqual(n * 7, short[0]);
        try std.testing.expectEqual(n * 7, short[1]);
        const long = try grantCounts(n, .{ .length = 6144 });
        try std.testing.expect(long[0] > 0 and long[0] < n * 7);
        try std.testing.expectEqual(long, try grantCounts(n, .{ .length = 6144, .blocks = null }));
        try std.testing.expect((try grantCounts(n, .{ .blocks = null }))[0] < n * 7);
        try std.testing.expect((try grantCounts(n, .{ .row_ms = 20 }))[0] < n * 7);
        try std.testing.expect((try grantCounts(n, .{ .limit = 2 }))[0] <= n * 2);
        try std.testing.expectEqual(0, (try grantCounts(n, .{ .hold_ms = 1000 }))[0]);
    }
}

test "a shared copy keeps its rows and leaves the other Nanbeige holds at full depth when they pay" {
    for ([_]usize{ 4, 8 }) |n| {
        for ([_]usize{ 2, 7, 15 }) |width| {
            const full = (n - 1) * 7;
            const mixed = try grantCounts(n, .{ .copy = width, .hold_ms = 5 });
            try std.testing.expectEqual([2]usize{ full, full + width }, mixed);
        }
        try std.testing.expectEqual(0, (try grantCounts(n, .{ .copy = 15, .hold_ms = 1000 }))[0]);
        const long = GrantCase{ .copy = 15, .length = 6144 };
        try std.testing.expectEqual(try grantCounts(n, .{ .copy = 15, .length = 6144, .blocks = null }), try grantCounts(n, long));
    }
    // The fixture allows 54.68 ms for holds. Seven cost 52.5 ms, eight cost 60 ms.
    const edge = GrantCase{ .copy = 15, .hold_ms = 7.5 };
    try std.testing.expectEqual([2]usize{ 49, 64 }, try grantCounts(8, edge));
    try std.testing.expectEqual([2]usize{ 42, 72 }, try grantCounts(8, .{ .copy = 15, .copies = 2, .hold_ms = 5 }));
    try std.testing.expect((try grantCounts(8, .{ .copy = 15, .batch_rows = 64 }))[0] < 49);
}

const GrantCase = struct {
    copy: usize = 0,
    copies: usize = 1,
    batch_rows: u32 = backend.round_rows,
    length: usize = 2,
    hold_ms: f64 = 3,
    row_ms: f64 = 0.2,
    blocks: ?lanes.config.SharedBlocks = shared_blocks,
    limit: u32 = 0,

    // The first shared verify runs normally. A copy then competes with the next neural proposals.
    const ids: [15]u32 = @splat(1);
    fn propose(ptr: *anyopaque, context: []const u32, most: i64) anyerror![]const u32 {
        const c: *GrantCase = @ptrCast(@alignCast(ptr));
        if (context.len <= c.length + 1 or most < c.copy) return &.{};
        return ids[0..c.copy];
    }
    fn match(_: *anyopaque) i64 {
        return 100;
    }
};

fn grantCounts(n: usize, opts: GrantCase) ![2]usize {
    const block_ms = opts.hold_ms;
    const t = std.testing;
    const a = t.allocator;
    const c = try dcfg.parse(a, dcfg.nanbeige_fixture);
    var inner = priced(.{ .gpa = a, .ops = undefined, .graph = undefined, .source = undefined, .depth = c.depth(), .step_ms = step_ms, .entries = &.{} }, c);
    var fake: lanes.fake.Fake = .{ .gpa = a };
    defer fake.deinit();
    const wrapped: lanes.drafted.Drafted = .{ .gpa = a, .target = fake.backend(), .drafter = inner.drafter() };
    const target: lanes.Model = .{ .exact_width = backend.max_window, .hidden_rows = true, .batch_rows = opts.batch_rows, .shared_blocks = opts.blocks, .shared_mtp_cap = opts.limit };
    const Windows = struct {
        row_ms: f64,
        pub fn time(w: @This(), rows: u32) !f64 {
            return 20 + @as(f64, @floatFromInt(rows)) * w.row_ms;
        }
    };
    var prices: Prices = .{};
    prices.publish(&inner, try pricing.Sample.measure(Windows{ .row_ms = opts.row_ms }, n, inner.depth, block_ms));
    const model = wrapped.facts(target);
    var cfg = try lanes.Config.init(a, model, model.exact_width, model.drafts);
    defer cfg.deinit(a);
    try t.expect(cfg.shared_heads);
    try t.expect(!cfg.shared_costs.empty());
    const widest = model.shared_costs[model.shared_costs.len - 1];
    try t.expectEqual(n * 8, widest.width);
    try t.expectEqual(widest.ms, cfg.shared_costs.get(widest.width).?);
    try t.expect(cfg.limit_shared_drafts and model.fixed_draft_block and !model.draft_streams);
    try t.expectEqual(1, model.hold_costs.len);
    try t.expectEqual(block_ms, model.hold_costs[0].ms);
    try t.expectEqual(block_ms / 7, model.mtp_step_ms);
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(a, &cfg, fake.backend(), clock.clock());
    defer e.deinit();
    var streams: [8]lanes.Stream = undefined;
    const prompt: [6144]u32 = @splat(1);
    var copier = opts;
    var opened: usize = 0;
    defer for (streams[0..opened]) |*s| s.deinit(a);
    for (streams[0..n], 0..) |*s, j| {
        s.* = try lanes.Stream.init(a, .{ .id = "abcdefgh"[j..][0..1], .prompt = prompt[0..opts.length], .max_new = 64 });
        if (j < opts.copies and opts.copy > 0) s.proposer = .{ .ptr = &copier, .vtable = &.{ .propose = GrantCase.propose, .last_match = GrantCase.match } };
        opened += 1;
        try e.addStream(s);
    }
    try e.step();
    try t.expectEqual(1, e.shared_rounds);
    var grants: usize = 0;
    for (streams[0..n]) |s| grants += if (s.next) |held| held.count else 0;
    if (opts.copy > 0) for (streams[0..opts.copies]) |s| try t.expect(s.next == null or s.next.?.count == 0);
    if (grants == 0) return .{ 0, 0 };
    const before = e.drafted;
    try e.step();
    return .{ grants, @intCast(e.drafted - before) };
}

test "the timing sweep prices whole rows across available slots and never crosses a block" {
    const t = std.testing;
    var ids: [backend.round_rows]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i);
    var chains: [backend.round_rows]Chain = undefined;
    for ([_]usize{ 2, 3, 4, 8, 16, 128 }) |streams| for (widths) |w| {
        if (w > streams * 8) break;
        const batch = spread(&chains, streams, ids[0..w]);
        try t.expectEqual(@min(w, streams), batch.len);
        var at: usize = 0;
        for (batch, 0..) |ch, slot| {
            try t.expectEqual(slot, ch.slot);
            try t.expect(ch.p0 == 0 and ch.tokens.len > 0 and ch.tokens.len <= 8);
            try t.expectEqualSlices(u32, ids[at..][0..ch.tokens.len], ch.tokens);
            at += ch.tokens.len;
        }
        try t.expectEqual(w, at);
    };
}

test "a missing hold or verify price fails before the drafter publishes either table" {
    const t = std.testing;
    const Broken = struct {
        hold: f64,
        pub fn warm(_: @This(), _: u32, _: pricing.Sample) !void {
            unreachable;
        }
        pub fn calibrate(b: @This(), streams: u32) !pricing.Sample {
            return pricing.Sample.measure(b, streams, 7, b.hold);
        }
        pub fn time(_: @This(), rows: u32) !f64 {
            return if (rows == 32) 0 else 10;
        }
    };
    var inner: df.drafter.Drafter(lanes) = .{ .gpa = t.allocator, .ops = undefined, .graph = undefined, .source = undefined, .depth = 7, .step_ms = step_ms, .entries = &.{} };
    var prices = Prices{};
    try t.expectError(error.InvalidHoldCost, prices.resolve(&inner, t.io, null, null, 4, false, Broken{ .hold = std.math.nan(f64) }));
    try t.expectError(error.InvalidWindowCost, prices.resolve(&inner, t.io, null, null, 4, false, Broken{ .hold = 1 }));
    const facts = inner.drafter().facts();
    try t.expect(facts.shared_costs.len == 0 and facts.hold_costs.len == 0);
    try t.expectEqual(step_ms, facts.step_ms);
}

test "shared timing skips eager and capture, samples the last admitted width and bounds startup work" {
    const t = std.testing;
    const Timer = struct {
        calls: usize = 0,
        pub fn time(self: *@This(), rows: u32) !f64 {
            self.calls += 1;
            const cost: f64 = @floatFromInt(rows);
            return if (self.calls % 3 == 0) cost else 0.1;
        }
    };
    for ([_]usize{ 2, 3, 4, 5, 8, 9, 16, 128 }) |n| {
        var inner: df.drafter.Drafter(lanes) = .{ .gpa = t.allocator, .ops = undefined, .graph = undefined, .source = undefined, .depth = 7, .step_ms = step_ms, .entries = &.{} };
        var prices: Prices = .{};
        var timer: Timer = .{};
        prices.publish(&inner, try pricing.Sample.measure(&timer, n, inner.depth, 3));
        const table = inner.shared_costs;
        const last = @min(n * 8, backend.round_rows);
        const expected = [_]usize{ 1, @min(32, last), @min(64, last), last };
        const count: usize = if (last <= 32) 2 else if (last <= 64) 3 else 4;
        try t.expectEqual(count * 3, timer.calls);
        try t.expectEqual(count, table.len);
        for (table, expected[0..count]) |cost, width| {
            try t.expectEqual(width, cost.width);
            try t.expectEqual(@as(f64, @floatFromInt(width)), cost.ms);
        }
    }
}
