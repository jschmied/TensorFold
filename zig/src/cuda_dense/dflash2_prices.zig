//! Dense DFlash2 startup prices, shared across opens of the same executable, checkpoints and device.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const cache = lanes.cost_cache;
const mdl = @import("model.zig");
const Inner = @import("dflash").drafter.Drafter(lanes);
const Digest = [32]u8;

pub fn draftCheckpoint(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Digest {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    // DFlash2 opens model.safetensors directly, even if an index selects other shards.
    try @import("core").disk_checkpoint_identity.checkpoint(&h, a, io, dir);
    return h.finalResult();
}

pub const Target = struct {
    model: Digest,
    gpu: [16]u8,
    sm: u32,
    driver: i32,

    pub fn init(a: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8) !Target {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        try @import("core").disk_checkpoint_identity.forLoader(&h, a, io, dir);
        return .{ .model = h.finalResult(), .gpu = try ctx.uuid(), .sm = try ctx.capability(), .driver = try ctx.d.version() };
    }
};

pub const Identity = struct {
    target: Target,
    draft: Digest,

    pub fn key(id: Identity, a: std.mem.Allocator, io: std.Io, b: anytype, streams: u32, inner: *const Inner, head: cuda.qmmf.Mode) !Digest {
        const lane = &b.e.k.lane;
        const settings = [_]u64{
            streams,
            b.m.context,
            inner.depth,
            b.m.chunkBlocks(),
            @intFromBool(@import("pass.zig").graphOn()),
            lane.half_below,
            lane.quarter_below,
            lane.fuse_split_n,
            lane.prompt_sms,
            @intFromBool(lane.prompt != null),
            @intFromBool(lane.prompt_k32 != null),
            @intFromBool(lane.half_n != null),
            @intFromBool(lane.fp4_wide != null),
            @intFromBool(lane.clusters),
            @intFromBool(lane.pdl),
        };
        return id.derive(try cache.keySeed(a, io, false), @tagName(head), @tagName(inner.preparation.mode), &settings);
    }

    fn derive(id: Identity, seed: cache.KeySeed, format: []const u8, draft_format: []const u8, settings: []const u64) Digest {
        const t = id.target;
        return seed.key(&.{ "dense-dflash2-v1", &t.model, format, &id.draft, draft_format, &t.gpu, std.mem.asBytes(&t.sm), std.mem.asBytes(&t.driver), std.mem.sliceAsBytes(settings) });
    }
};

pub const widths = [_]u32{ 1, 32, 64, mdl.round_rows };
const Grid = [widths.len]u32;

fn grid(streams: usize, depth: u32) Grid {
    const limit: u32 = @intCast(@min(streams * (depth + 1), mdl.round_rows));
    var rows: Grid = @splat(0);
    for (widths, 0..) |w, i| {
        rows[i] = @min(w, limit);
        if (w >= limit) break;
    }
    return rows;
}

fn positive(ms: f64) bool {
    return ms > 0 and std.math.isFinite(ms);
}

/// Only fixed-size numeric data crosses the cache boundary. Unused slots are zero.
pub const Sample = extern struct {
    rows: Grid,
    ms: [widths.len]f64 = @splat(0),
    hold: f64,

    fn valid(s: Sample, expected: Grid) bool {
        if (s.rows[0] != 1 or !positive(s.hold) or !std.mem.eql(u32, &expected, &s.rows)) return false;
        for (s.rows, s.ms) |rows, ms| {
            if (rows == 0) {
                if (ms != 0) return false;
            } else if (!positive(ms)) return false;
        }
        return true;
    }

    /// A fresh decode key runs eagerly on first sight and captures on the second.
    pub fn warm(s: Sample, timer: anytype) !void {
        for (s.rows) |rows| {
            if (rows == 0 or rows > @import("pass.zig").graph_max_rows) break;
            try timer.forward(rows);
            try timer.forward(rows);
        }
    }

    pub fn measure(timer: anytype, streams: usize, depth: u32, hold: f64) !Sample {
        if (!positive(hold)) return error.InvalidHoldCost;
        var sample = Sample{ .rows = grid(streams, depth), .hold = hold };
        for (sample.rows, &sample.ms) |rows, *ms| {
            if (rows == 0) break;
            // Eager and graph capture precede the timed replay.
            _ = try timer.time(rows);
            _ = try timer.time(rows);
            ms.* = try timer.time(rows);
            if (!positive(ms.*)) return error.InvalidWindowCost;
        }
        return sample;
    }
};

pub const Source = enum { hit, miss, disabled };

/// The drafter owns both tables for the lifetime of the lane rule.
pub const Prices = struct {
    shared: [widths.len]lanes.config.Cost = undefined,
    hold: [1]lanes.hold_price.HoldCost = undefined,

    pub fn resolve(p: *Prices, inner: *Inner, io: std.Io, key: ?Digest, root: ?[]const u8, streams: u32, graphs: bool, device: anytype) !Source {
        if (key) |k| {
            if (cache.loadAt(Sample, inner.gpa, io, k, root)) |s| {
                if (s.valid(grid(streams, inner.depth))) {
                    if (graphs) try device.warm(streams, s);
                    p.publish(inner, s);
                    return .hit;
                }
            }
        }
        const sample = try device.calibrate(streams);
        if (!sample.valid(grid(streams, inner.depth))) return error.InvalidWindowCost;
        p.publish(inner, sample);
        if (key) |k| cache.saveAt(Sample, inner.gpa, io, k, sample, root);
        return if (key == null) .disabled else .miss;
    }

    pub fn publish(p: *Prices, inner: *Inner, sample: Sample) void {
        var n: usize = 0;
        for (sample.rows, sample.ms) |rows, ms| {
            if (rows == 0) break;
            p.shared[n] = .{ .width = rows, .ms = ms };
            n += 1;
        }
        p.hold = .{.{ .streams = 1, .depth = inner.depth, .ms = sample.hold }};
        inner.step_ms = sample.hold / @as(f64, @floatFromInt(inner.depth));
        inner.shared_costs = p.shared[0..n];
        inner.hold_costs = &p.hold;
    }
};

test "cold calibration publishes both prices and a hit restores them before the lane config is built" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const key: Digest = @splat(21);
    const Device = struct {
        calls: usize = 0,
        warmups: usize = 0,
        fn warm(d: *@This(), streams: u32, sample: Sample) !void {
            try t.expectEqual(8, streams);
            try t.expectEqual([4]u32{ 1, 32, 64, 0 }, sample.rows);
            d.warmups += 1;
        }
        fn calibrate(d: *@This(), streams: u32) !Sample {
            d.calls += 1;
            try t.expectEqual(8, streams);
            return .{ .rows = .{ 1, 32, 64, 0 }, .ms = .{ 56, 59, 64, 0 }, .hold = 11.8 };
        }
    };
    var device = Device{};
    const bare = Inner{ .gpa = a, .ops = undefined, .graph = undefined, .source = undefined, .depth = 7, .step_ms = 1, .entries = &.{} };
    for ([_]Source{ .miss, .hit }) |source| {
        var p = Prices{};
        var inner = bare;
        try t.expectEqual(source, try p.resolve(&inner, io, key, dir, 8, true, &device));
        try t.expectEqual(1, device.calls);
        try t.expectEqual(@as(usize, @intFromBool(source == .hit)), device.warmups);
        const facts = inner.drafter().facts();
        try t.expectEqual(3, facts.shared_costs.len);
        try t.expectEqual(64, facts.shared_costs[2].width);
        try t.expectEqual(64.0, facts.shared_costs[2].ms);
        try t.expectEqual(11.8, facts.hold_costs[0].ms);
        try t.expectEqual(@as(f64, 11.8) / 7, facts.step_ms);
        var fake = lanes.fake.Fake{ .gpa = a };
        defer fake.deinit();
        const wrapped = lanes.drafted.Drafted{ .gpa = a, .target = fake.backend(), .drafter = inner.drafter() };
        const model = wrapped.facts(.{ .exact_width = 16, .hidden_rows = true, .batch_rows = mdl.round_rows, .shared_blocks = .{ .rows = 64, .context = 4096 } });
        var cfg = try lanes.Config.init(a, model, model.exact_width, model.drafts);
        defer cfg.deinit(a);
        try t.expect(cfg.shared_heads and cfg.shared_blocks != null);
        try t.expectEqual(64.0, cfg.shared_costs.get(64).?);
        try t.expect(cfg.shared_costs.get(8).? > 56);
    }
    const good = cache.loadAt(Sample, a, io, key, dir) orelse return error.MissingPriceCache;
    var p = Prices{};
    var inner = bare;
    try t.expectEqual(Source.hit, try p.resolve(&inner, io, key, dir, 8, false, &device));
    try t.expectEqual(1, device.warmups);
    try t.expectEqual(1, device.calls);
    for (0..7) |i| {
        var bad = good;
        switch (i) {
            0 => bad.rows[0] = 4,
            1 => bad.rows[2] = 63,
            2 => bad.ms[1] = std.math.inf(f64),
            3 => bad.ms[2] = 0,
            4 => bad.hold = std.math.nan(f64),
            5 => bad.hold = -1,
            else => bad.rows[3] = 128,
        }
        cache.saveAt(Sample, a, io, key, bad, dir);
        try t.expectEqual(Source.miss, try p.resolve(&inner, io, key, dir, 8, true, &device));
        try t.expectEqual(i + 2, device.calls);
        try t.expectEqualDeep(good, cache.loadAt(Sample, a, io, key, dir).?);
    }
    cache.saveAt(u64, a, io, key, 0, dir);
    try t.expectEqual(Source.miss, try p.resolve(&inner, io, key, dir, 8, true, &device));
    try t.expectEqual(Source.disabled, try p.resolve(&inner, io, null, dir, 8, true, &device));
    try t.expectEqual(10, device.calls);
    try t.expectEqual(1, device.warmups);
}

test "hit warmup runs only untimed forwards for the cached graph widths" {
    const t = std.testing;
    const Recorder = struct {
        rows: [8]u32 = undefined,
        calls: usize = 0,
        fn forward(r: *@This(), rows: u32) !void {
            r.rows[r.calls] = rows;
            r.calls += 1;
        }
    };
    for ([_]usize{ 3, 5, 8, 9, 16 }) |streams| {
        var r = Recorder{};
        const sample = Sample{ .rows = grid(streams, 7), .hold = 11.8 };
        try sample.warm(&r);
        const expected: []const u32 = switch (streams) {
            3 => &.{ 1, 1, 24, 24 },
            5 => &.{ 1, 1, 32, 32, 40, 40 },
            else => &.{ 1, 1, 32, 32, 64, 64 },
        };
        try t.expectEqualSlices(u32, expected, r.rows[0..r.calls]);
    }
}

test "dense price identity separates builds, checkpoints, formats, devices and launch settings" {
    const t = std.testing;
    const id = Identity{ .target = .{ .model = @splat(1), .gpu = @splat(2), .sm = 121, .driver = 13000 }, .draft = @splat(3) };
    const seed = cache.KeySeed{ .prefix = std.crypto.hash.sha2.Sha256.init(.{}), .executable_sha256 = null };
    const settings = [_]u64{ 8, 8192, 7, 64, 1, 96 };
    const original = id.derive(seed, "bf16", "bf16_reference", &settings);
    var other = seed;
    other.prefix.update("other build");
    try t.expect(!std.mem.eql(u8, &original, &id.derive(other, "bf16", "bf16_reference", &settings)));
    try t.expect(!std.mem.eql(u8, &original, &id.derive(seed, "fp8", "bf16_reference", &settings)));
    try t.expect(!std.mem.eql(u8, &original, &id.derive(seed, "bf16", "other", &settings)));
    for (0..5) |i| {
        var changed = id;
        switch (i) {
            0 => changed.target.model[0] += 1,
            1 => changed.draft[0] += 1,
            2 => changed.target.gpu[0] += 1,
            3 => changed.target.sm += 1,
            else => changed.target.driver += 1,
        }
        try t.expect(!std.mem.eql(u8, &original, &changed.derive(seed, "bf16", "bf16_reference", &settings)));
    }
    for (0..settings.len) |i| {
        var changed = settings;
        changed[i] += 1;
        try t.expect(!std.mem.eql(u8, &original, &id.derive(seed, "bf16", "bf16_reference", &changed)));
    }
}

test "draft identity tracks the directly opened weights even beside an unrelated index" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "draft" });
    try tmp.dir.writeFile(io, .{ .sub_path = "other.safetensors", .data = "other" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"x":"other.safetensors"}}
    });
    const first = try draftCheckpoint(a, io, dir);
    try t.expectEqual(first, try draftCheckpoint(a, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "changed draft" });
    const changed = try draftCheckpoint(a, io, dir);
    try t.expect(!std.mem.eql(u8, &first, &changed));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{ }" });
    try t.expect(!std.mem.eql(u8, &changed, &try draftCheckpoint(a, io, dir)));
}
