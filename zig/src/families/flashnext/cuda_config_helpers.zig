//! Config.json value helpers shared by the Flash Next admission checks.
const std = @import("std");
const flashnext_geom = @import("cuda_shape.zig");

/// Settings the kernels fix, absent meaning the value they assume: a whole number, a float, a word or a flag.
pub const Fixed = struct { name: []const u8, value: union(enum) { int: i64, float: f64, word: []const u8, flag: bool } };

pub fn int(o: std.json.ObjectMap, name: []const u8) ?i64 {
    const v = o.get(name) orelse return null;
    return if (v == .integer) v.integer else null;
}

pub fn float(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

pub fn object(o: std.json.ObjectMap, name: []const u8) ?std.json.ObjectMap {
    const v = o.get(name) orelse return null;
    return if (v == .object) v.object else null;
}

/// A value present and not null.
pub fn given(o: std.json.ObjectMap, name: []const u8) ?std.json.Value {
    const v = o.get(name) orelse return null;
    return if (v == .null) null else v;
}

pub fn holds(v: std.json.Value, want: @FieldType(Fixed, "value")) bool {
    return switch (want) {
        .int => |i| v == .integer and v.integer == i,
        .float => |f| float(v) == f,
        .word => |w| v == .string and std.mem.eql(u8, v.string, w),
        .flag => |b| v == .bool and v.bool == b,
    };
}

pub fn parse(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !std.json.Parsed(std.json.Value) {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 24));
    defer gpa.free(bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{ .allocate = .alloc_always });
    if (parsed.value != .object) {
        parsed.deinit();
        return error.UnsupportedCheckpoint;
    }
    return parsed;
}

pub fn textOf(root: std.json.ObjectMap) std.json.ObjectMap {
    return if (root.get("text_config")) |v| (if (v == .object) v.object else root) else root;
}

/// Identify the compiled shape before native CUDA opens the device.
pub fn shapeIn(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !flashnext_geom.Shape {
    const parsed = try parse(gpa, io, dir);
    defer parsed.deinit();
    const text = textOf(parsed.value.object);
    return flashnext_geom.select(int(text, "hidden_size"), int(text, "num_hidden_layers"), int(text, "num_experts")) orelse
        error.UnsupportedFlashNextShape;
}

test "the published NVFP4 checkpoint selects and passes the 35B CUDA loader" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const name = "config.json";
    try tmp.dir.writeFile(io, .{ .sub_path = name, .data = @embedFile("fixtures/qwen4_35b_modelopt_config.json") });
    try std.testing.expectEqual(flashnext_geom.qwen4_moe, try shapeIn(a, io, dir));
    const config = @import("cuda_config.zig").NS(flashnext_geom.qwen4_moe);
    const checked = try config.read(a, io, dir);
    try std.testing.expectEqual(config.Mode.modelopt, checked.mode);
    try tmp.dir.writeFile(io, .{ .sub_path = name, .data = "{\"hidden_size\":2560,\"num_hidden_layers\":48,\"num_experts\":512}" });
    try std.testing.expectEqual(flashnext_geom.flashnext, try shapeIn(a, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = name, .data = "{\"hidden_size\":2048,\"num_hidden_layers\":48,\"num_experts\":256}" });
    try std.testing.expectError(error.UnsupportedFlashNextShape, shapeIn(a, io, dir));
}

test "Qwen4 FP8: the published FP8 config selects the 35B shape and fp8 mode; other modes stay refused by name" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("qwen4_fp8_config") });
    try std.testing.expectEqual(flashnext_geom.qwen4_moe, try shapeIn(a, io, dir));
    const q4 = @import("cuda_config.zig").NS(flashnext_geom.qwen4_moe);
    try std.testing.expectEqual(q4.Mode.fp8, (try q4.read(a, io, dir)).mode);
    for ([_]q4.Mode{ .affine, .modelopt, .tfq3, .fp8 }) |m| try std.testing.expectEqual(m == .modelopt or m == .fp8, q4.serves(m));
    // Flash Next's shape: this gate passes every mode, and its read never selects FP8 (no export of that shape)
    const fx = @import("cuda_config.zig").NS(flashnext_geom.flashnext);
    for ([_]fx.Mode{ .affine, .modelopt, .tfq3, .fp8 }) |m| try std.testing.expect(fx.serves(m));
    try std.testing.expect(!fx.fp8Admitted());
}
